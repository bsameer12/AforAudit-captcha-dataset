#!/usr/bin/env node
/**
 * IRD taxpayer-portal captcha harvester.
 *
 * The portal generates its captcha entirely client-side:
 *   getRandomForCaptcha() -> Math.random().toString(36).substring(2,6).toUpperCase()
 *   drawCaptcha(text)      -> paints #captchaCanvas and mirrors text into a hidden field
 *
 * We therefore load the login view once, wrap drawCaptcha so we capture the exact
 * text that produced each canvas, then drive the reload button in-page. Reload is
 * synchronous and local, so the portal receives no request per sample.
 *
 * Usage:
 *   node bin/collect.js --count 2000
 *   node bin/collect.js --count 2000 --out images --csv labels.csv --resume
 */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const puppeteer = require('puppeteer-core');

const CHROME = process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const PORTAL = 'https://taxpayerportal.ird.gov.np/taxpayer/app.html';

function arg(name, def) {
  const i = process.argv.indexOf(`--${name}`);
  if (i === -1) return def;
  const v = process.argv[i + 1];
  return v && !v.startsWith('--') ? v : true;
}

const TARGET = Number(arg('count', 2000));
const OUT_DIR = path.resolve(arg('out', 'images'));
const CSV = path.resolve(arg('csv', 'labels.csv'));
const RESUME = Boolean(arg('resume', false));
const BATCH = Number(arg('batch', 100));
const MAX_DUPES = Number(arg('max-dupes', 2000));

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function sha256(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function loadExisting() {
  if (!fs.existsSync(CSV)) return { rows: [], seen: new Set(), next: 0 };
  const lines = fs.readFileSync(CSV, 'utf8').trim().split('\n');
  const rows = [];
  const seen = new Set();
  for (const line of lines.slice(1)) {
    if (!line.trim()) continue;
    const [filename, text, hash] = line.split(',');
    rows.push({ filename, text, hash });
    if (hash) seen.add(hash);
  }
  return { rows, seen };
}

(async () => {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  let { rows, seen } = RESUME ? loadExisting() : { rows: [], seen: new Set() };
  if (!RESUME && fs.existsSync(CSV)) fs.unlinkSync(CSV);
  if (!fs.existsSync(CSV)) fs.writeFileSync(CSV, 'filename,text,sha256\n');

  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: true,
    args: ['--no-sandbox', '--disable-blink-features=AutomationControlled'],
    defaultViewport: { width: 1400, height: 1200 },
  });
  const page = await browser.newPage();
  await page.setUserAgent(
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36'
  );

  let serverRequests = 0;
  page.on('request', (r) => {
    const u = r.url();
    if (/ird\.gov\.np/.test(u) && !/\.(gif|png|jpg|css|woff2?)$/i.test(u)) serverRequests++;
  });

  console.log(`[load] ${PORTAL}`);
  await page.goto(PORTAL, { waitUntil: 'networkidle2', timeout: 90000 });
  await page.waitForSelector('#treeCol', { timeout: 45000 });
  await sleep(2500);

  const expanded = await page.evaluate(() => {
    const row = [...document.querySelectorAll('#treeCol .x-grid-row')].find(
      (r) => r.innerText.trim() === 'General'
    );
    if (!row) return false;
    const exp = row.querySelector('.x-tree-expander');
    if (exp) exp.click();
    return true;
  });
  if (!expanded) throw new Error('Could not find "General" menu row');
  await sleep(2000);

  const opened = await page.evaluate(() => {
    const row = [...document.querySelectorAll('#treeCol .x-grid-row')].find(
      (r) => r.innerText.trim() === 'Taxpayer Login'
    );
    if (!row) return false;
    row.click();
    return true;
  });
  if (!opened) throw new Error('Could not click "Taxpayer Login"');
  await page.waitForSelector('#captchaCanvas', { timeout: 30000 });
  await sleep(800);

  // Hook the generator so every canvas is paired with the exact text used to draw it.
  await page.evaluate(() => {
    if (window.__harvestHooked) return;
    const orig = window.drawCaptcha;
    window.__lastCaptchaText = null;
    window.drawCaptcha = function (text) {
      window.__lastCaptchaText = String(text);
      return orig.apply(this, arguments);
    };
    window.__harvestHooked = true;
  });

  const hooked = await page.evaluate(() => window.__harvestHooked === true && typeof window.drawCaptcha === 'function');
  if (!hooked) throw new Error('Failed to hook drawCaptcha');

  const startCount = rows.length;
  console.log(`[harvest] target=${TARGET}, existing=${startCount}, batch=${BATCH}`);

  let dupes = 0;
  let mismatches = 0;

  while (rows.length < TARGET) {
    const need = Math.min(BATCH, TARGET - rows.length);
    const batch = await page.evaluate((n) => {
      const canvas = document.getElementById('captchaCanvas');
      const reload = [...document.querySelectorAll('button')].find((b) => b.querySelector('.icon-reload'));
      const hiddenValue = () => {
        const inputs = [...document.querySelectorAll('input.x-form-hidden')];
        const hit = inputs.find((i) => i.value && /^[0-9A-Z]{4}$/.test(i.value));
        return hit ? hit.value : null;
      };
      const out = [];
      for (let i = 0; i < n; i++) {
        reload.click();
        out.push({
          hook: window.__lastCaptchaText,
          hidden: hiddenValue(),
          url: canvas.toDataURL('image/png'),
        });
      }
      return out;
    }, need);

    const lines = [];
    for (const s of batch) {
      const text = s.hook || s.hidden;
      if (!text) continue;
      if (s.hook && s.hidden && s.hook !== s.hidden) mismatches++;
      if (!/^[0-9A-Z]{4}$/.test(text)) continue;

      const buf = Buffer.from(s.url.split(',')[1], 'base64');
      const hash = sha256(buf);
      if (seen.has(hash)) {
        dupes++;
        if (dupes > MAX_DUPES) throw new Error('Too many duplicate canvases; aborting');
        continue;
      }
      seen.add(hash);

      const filename = `${String(rows.length + 1).padStart(5, '0')}.png`;
      fs.writeFileSync(path.join(OUT_DIR, filename), buf);
      rows.push({ filename, text, hash });
      lines.push(`${filename},${text},${hash}`);
      if (rows.length >= TARGET) break;
    }
    if (lines.length) fs.appendFileSync(CSV, lines.join('\n') + '\n');

    process.stdout.write(
      `\r[harvest] ${rows.length}/${TARGET}  dupes=${dupes} mismatches=${mismatches}`
    );
    if (batch.every((s) => !s.hook && !s.hidden)) {
      console.log('\n[harvest] no labels returned; aborting');
      break;
    }
  }

  console.log(
    `\n[done] ${rows.length} samples, ${dupes} dupes skipped, ${mismatches} hook/hidden mismatches, ${serverRequests} portal requests`
  );

  fs.writeFileSync(
    path.join(path.dirname(CSV), 'collection.json'),
    JSON.stringify(
      {
        portal: PORTAL,
        collectedAt: new Date().toISOString(),
        total: rows.length,
        chrome: CHROME,
        generator: "Math.random().toString(36).substring(2,6).toUpperCase()",
        labelSource: 'drawCaptcha(text) hook, cross-checked against hidden field',
        charset: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ',
      },
      null,
      2
    )
  );

  await browser.close();
})().catch((e) => {
  console.error('\nFATAL', e);
  process.exit(1);
});
