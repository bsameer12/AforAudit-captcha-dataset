# IRD captcha model training report

- Date: 2026-12-12 11:28:21
- Device: `cpu`
- Real split: {'train': 1600, 'val': 200, 'test': 200}
- Synthetic pretrain samples: 30000
- Parameters: 1.183 M
- Best real-val exact: 1.0000 (stage `pretrain`, epoch 7)
- Real test exact: 0.9950
- Real test char accuracy: 0.9988
- External sample `J1JM`: predicted `J1JM` (correct)

## Label distribution

Counter({'9': 34, 'E': 30, 'R': 29, 'Q': 29, 'X': 28, 'O': 27, 'V': 26, 'W': 26, 'S': 26, 'D': 24, '1': 24, 'C': 24, '3': 24, '7': 24, 'Y': 24, 'G': 23, '6': 22, 'J': 22, 'U': 22, 'A': 22, 'B': 21, 'H': 20, 'M': 20, '2': 20, 'L': 20, '4': 20, 'P': 19, 'N': 19, 'Z': 19, 'K': 18, 'F': 17, '5': 16, '8': 16, 'T': 15, 'I': 15, '0': 15})
