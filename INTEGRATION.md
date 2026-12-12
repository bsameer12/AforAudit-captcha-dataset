# Integrating the trained model into the Rust app

The app currently uses `src-tauri/src/captcha/ocr.rs` with PP-OCRv4. The trained
model is a drop-in alternative with a much smaller charset and a simpler
preprocessing path.

## Artifact

| | |
|---|---|
| File | `models/captcha_ird_crnn.onnx` (copy next to the existing models) |
| Charset | `models/charset.txt` → `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ` |
| Input | `input`: `float32[batch, 1, 32, 128]` |
| Output | `logits`: `float32[batch, 32, 37]` |
| Blank | index `0`; characters are `1..=36` |
| Normalisation | `pixel / 127.5 - 1.0` |

## Preprocessing

```rust
use image::imageops::FilterType;

let img = image::load_from_memory(raw_bytes)?.to_luma8();
let resized = image::imageops::resize(&img, 128, 32, FilterType::Triangle);

let mut data = Vec::with_capacity(32 * 128);
for p in resized.pixels() {
    data.push(p[0] as f32 / 127.5 - 1.0);
}
// tensor shape: (1, 1, 32, 128)
```

## Decoding

```rust
const CHARSET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

fn decode(logits: &[f32], timesteps: usize, classes: usize) -> (String, f32) {
    let mut text = String::new();
    let mut min_conf = 1.0f32;
    let mut prev = 0usize;
    for t in 0..timesteps {
        let row = &logits[t * classes..(t + 1) * classes];
        // softmax
        let max = row.iter().cloned().fold(f32::MIN, f32::max);
        let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let (idx, prob) = exps
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e / sum))
            .fold((0usize, 0.0f32), |a, b| if b.1 > a.1 { b } else { a });

        if idx != 0 && idx != prev {
            text.push(CHARSET[idx - 1] as char);
            min_conf = min_conf.min(prob);
        }
        prev = idx;
    }
    (text, min_conf)
}
```

`min_conf` is a useful gate: below ~0.55 the portal's glyphs are genuinely
ambiguous (O/Q, I/1, 5/6, S/5), so refresh the captcha or ask the operator rather
than submitting a guess.

## Asset selection

`find_ocr_assets()` in `ocr.rs` currently requires
`en_PP-OCRv4_rec_infer.onnx` + `en_dict.txt`. Add a branch that prefers
`captcha_ird_crnn.onnx` + `charset.txt` when present, and keep PP-OCR as the
fallback. The model is 4.6 MB, so bundling both is cheap.

## Shortcut worth knowing

Because the portal generates and stores the code client-side, the exact answer is
already in the DOM. For an authorized RPA flow this is more reliable than OCR:

```js
// On the taxpayer login view, find the hidden field that holds the code
[...document.querySelectorAll('input.x-form-hidden')]
  .map(i => i.value)
  .find(v => /^[0-9A-Z]{4}$/.test(v));
```

Or intercept `window.drawCaptcha(text)` and read `text`. Use OCR only when the
portal changes to a server-generated captcha or when the DOM is unavailable.
