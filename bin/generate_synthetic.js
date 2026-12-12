#!/usr/bin/env node
/**
 * Generate exact-distribution synthetic captchas using the portal's own renderer.
 *
 * We load the portal once and call getRandomForCaptcha() + drawCaptcha(text)
 * directly. This uses the same canvas code, font, shear and strike-lines as the
 * real login captcha, so synthetic samples are pixel-distribution identical to
 * harvested ones while carrying exact labels.
 *
 * Usage: node bin/generate_synthetic.js --count 30000
 */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const puppeteer = require('puppeteer-core');

const CHROME = process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const PORTAL = 'https://taxpayerportal.ird.gov.np/taxpayer/app.html';
const arg = (n, d) => {
  const i = process.argv.indexOf(`--${n}`);
  return i === -1 ? d : process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[i + 1] : true;
};
const COUNT = Number(arg('count', 30000));
const OUT = path.resolve(arg('out', 'synthetic'));
const BATCH = Number(arg('batch', 200));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  fs.mkdirSync(path.join(OUT, 'images'), { recursive: true });
  const csv = path.join(OUT, 'labels.csv');
  if (fs.existsSync(csv)) fs.unlinkSync(csv);
  fs.writeFileSync(csv, 'filename,text,sha256\n');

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
  console.log('[load]', PORTAL);
  await page.goto(PORTAL, { waitUntil: 'networkidle2', timeout: 90000 });
  await page.waitForSelector('#treeCol', { timeout: 45000 });
  await sleep(2000);
  await page.evaluate(() => {
    const row = [...document.querySelectorAll('#treeCol .x-grid-row')].find((r) => r.innerText.trim() === 'General');
    row?.querySelector('.x-tree-expander')?.click();
  });
  await sleep(1800);
  await page.evaluate(() => {
    const row = [...document.querySelectorAll('#treeCol .x-grid-row')].find((r) => r.innerText.trim() === 'Taxpayer Login');
    row?.click();
  });
  await page.waitForSelector('#captchaCanvas', { timeout: 30000 });
  await sleep(600);

  const ready = await page.evaluate(
    () => typeof window.drawCaptcha === 'function' && typeof window.getRandomForCaptcha === 'function'
  );
  if (!ready) throw new Error('captcha renderer not available');

  let written = 0;
  const seen = new Set();
  while (written < COUNT) {
    const n = Math.min(BATCH, COUNT - written);
    const batch = await page.evaluate((k) => {
      const canvas = document.getElementById('captchaCanvas');
      const out = [];
      for (let i = 0; i < k; i++) {
        const text = window.getRandomForCaptcha();
        window.drawCaptcha(text);
        out.push({ text, url: canvas.toDataURL('image/png') });
      }
      return out;
    }, n);

    const lines = [];
    for (const s of batch) {
      const buf = Buffer.from(s.url.split(',')[1], 'base64');
      const hash = crypto.createHash('sha256').update(buf).digest('hex');
      if (seen.has(hash)) continue;
      seen.add(hash);
      const filename = `${String(written + 1).padStart(6, '0')}.png`;
      fs.writeFileSync(path.join(OUT, 'images', filename), buf);
      lines.push(`${filename},${s.text},${hash}`);
      written++;
      if (written >= COUNT) break;
    }
    if (lines.length) fs.appendFileSync(csv, lines.join('\n') + '\n');
    process.stdout.write(`\r[synthetic] ${written}/${COUNT}`);
  }
  console.log('\n[done]', written, 'synthetic samples ->', OUT);
  fs.writeFileSync(
    path.join(OUT, 'generation.json'),
    JSON.stringify(
      {
        portal: PORTAL,
        generatedAt: new Date().toISOString(),
        total: written,
        method: 'getRandomForCaptcha() + drawCaptcha(text) from the live portal (exact renderer)',
        charset: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ',
      },
      null,
      2
    )
  );
  await browser.close();
})().catch((e) => {
  console.error('FATAL', e);
  process.exit(1);
});
