// Run with Node, Chromium Playwright, FFmpeg and OpenSSL available.
// The HTTPS endpoint serves only this generated fixture on loopback.
const { createReadStream, mkdtempSync, readFileSync, rmSync, statSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
const { pathToFileURL } = require('node:url');
const { execFileSync } = require('node:child_process');
const { createServer } = require('node:https');
const { once } = require('node:events');
const { launch, movies, samples, writeReport } = require('./video_report_fixture.cjs');

function localServer(dir, file) {
  const key = join(dir, 'loopback.key'), cert = join(dir, 'loopback.pem');
  execFileSync(process.env.OPENSSL || 'openssl', [
    'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-subj', '/CN=localhost',
    '-keyout', key, '-out', cert, '-days', '1',
  ], { stdio: 'ignore' });
  return createServer({ key: readFileSync(key), cert: readFileSync(cert) }, (req, res) => {
    if (req.url !== '/') return res.writeHead(404).end();
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
    createReadStream(file).pipe(res);
  });
}

const mib = n => Math.round(n / 104857.6) / 10;
async function measure(browser, url, count) {
  const page = await browser.newPage({ ignoreHTTPSErrors: true });
  page.setDefaultTimeout(90000);
  const cdp = await page.context().newCDPSession(page);
  let peak = 0, sampling = false;
  async function sample() {
    if (sampling) return;
    sampling = true;
    try {
      const { usedSize } = await cdp.send('Runtime.getHeapUsage');
      peak = Math.max(peak, usedSize);
    } catch { /* Context can be replaced during navigation. */ }
    finally { sampling = false; }
  }
  const timer = setInterval(sample, 75);
  try {
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    const result = await page.evaluate(async count => {
      const $ = id => document.getElementById(id);
      const paint = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const first = () => $('rows').querySelector('.preview');
      await first().querySelector('img').decode();
      await paint();
      const ready = performance.now();
      $('order').value = 'size';
      $('order').dispatchEvent(new Event('change'));
      $('direction').click();
      await paint();
      const sorted = performance.now();
      if (Number($('rows').firstChild.dataset.id) !== count - 1) throw Error('Wrong order');
      $('search').value = 'Model 9';
      $('search').dispatchEvent(new Event('input'));
      await paint();
      const searched = performance.now();
      if (!$('count').textContent.includes((count / 10).toLocaleString())) throw Error('Wrong count');
      first().focus();
      const images = [...$('peek').querySelectorAll('img')];
      if (images.length !== 3) throw Error('Missing frames');
      await Promise.all(images.map(img => img.decode()));
      await paint();
      const previewed = performance.now();
      first().click();
      $('forward').click();
      if (!$('position').textContent.startsWith('2 of ')) throw Error('Navigation failed');
      return {
        readyMs: Math.round(ready), sortBothWaysMs: Math.round(sorted - ready),
        searchMs: Math.round(searched - sorted), previewMs: Math.round(previewed - searched),
      };
    }, count);
    await sample();
    return { ...result, sampledPeakJsHeapMiB: mib(peak) };
  } finally {
    clearInterval(timer);
    await page.close();
  }
}

async function benchmark() {
  const images = samples();
  const browser = await launch();
  const dir = mkdtempSync(join(tmpdir(), 'viewer-benchmark-'));
  const file = join(dir, 'report.html');
  let server;
  try {
    server = localServer(dir, file);
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    const served = 'https://127.0.0.1:' + server.address().port + '/';
    console.log('Browser', browser.version(), 'with three JPEG previews per row');
    for (const count of [100, 1000, 10000]) {
      writeReport(file, movies(count, images));
      const htmlMiB = mib(statSync(file).size);
      for (const url of [pathToFileURL(file).href, served]) {
        const mode = new URL(url).protocol;
        console.log({ count, htmlMiB, mode, ...await measure(browser, url, count) });
      }
    }
  } finally {
    server?.close();
    await browser.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

benchmark().catch(error => { console.error(error); process.exitCode = 1; });
