import puppeteer from 'puppeteer';
import { existsSync, rmSync, statSync } from 'fs';
import { resolve, dirname } from 'path';
import { fileURLToPath } from 'url';
import { execSync } from 'child_process';

const __dirname = dirname(fileURLToPath(import.meta.url));
const HTML_PATH = resolve(__dirname, 'showcase.html');
const OUTPUT_GIF = resolve(__dirname, 'showcase.gif');
const TEMP_WEBM = resolve(__dirname, '_recording.webm');

(async () => {
  const browser = await puppeteer.launch({
    headless: true,
    args: ['--no-sandbox', '--disable-setuid-sandbox', '--disable-gpu'],
  });

  const page = await browser.newPage();
  await page.setViewport({ width: 580, height: 780, deviceScaleFactor: 1 });
  await page.goto(`file://${HTML_PATH}`, { waitUntil: 'networkidle0' });
  await page.waitForSelector('.card');

  console.log('Waiting for first boot cycle to finish...');
  await page.waitForFunction(
    () => document.getElementById('out-action').textContent === 'boot complete',
    { timeout: 30000, polling: 200 }
  );

  console.log('Waiting for reset and second cycle start...');
  await page.waitForFunction(
    () => document.getElementById('s-tick').textContent === '0',
    { timeout: 10000, polling: 100 }
  );

  console.log('Recording second cycle...');
  const recorder = await page.screencast({ path: TEMP_WEBM });

  await page.waitForFunction(
    () => document.getElementById('out-action').textContent === 'boot complete',
    { timeout: 30000, polling: 200 }
  );
  await new Promise(r => setTimeout(r, 1500));

  await recorder.stop();
  await browser.close();
  console.log('Recording done.');

  const box = await (async () => {
    const b2 = await puppeteer.launch({
      headless: true,
      args: ['--no-sandbox', '--disable-setuid-sandbox'],
    });
    const p2 = await b2.newPage();
    await p2.setViewport({ width: 580, height: 780, deviceScaleFactor: 1 });
    await p2.goto(`file://${HTML_PATH}`, { waitUntil: 'networkidle0' });
    const r = await p2.evaluate(() => {
      const el = document.querySelector('.card');
      const b = el.getBoundingClientRect();
      return { x: Math.round(b.x), y: Math.round(b.y), w: Math.round(b.width), h: Math.round(b.height) };
    });
    await b2.close();
    return r;
  })();

  const cropW = box.w % 2 === 0 ? box.w : box.w - 1;
  const cropH = box.h % 2 === 0 ? box.h : box.h - 1;
  console.log(`Card: ${cropW}x${cropH} at (${box.x},${box.y}). Converting...`);

  execSync(
    `ffmpeg -y -i "${TEMP_WEBM}" ` +
    `-vf "crop=${cropW}:${cropH}:${box.x}:${box.y},fps=10,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=full[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3" ` +
    `"${OUTPUT_GIF}"`,
    { stdio: 'inherit' }
  );

  if (existsSync(TEMP_WEBM)) rmSync(TEMP_WEBM);

  const size = (statSync(OUTPUT_GIF).size / 1024 / 1024).toFixed(1);
  console.log(`Done: ${OUTPUT_GIF} (${size} MB)`);
})();
