// Run with node --test tests/video_report_theme.cjs. Needs only Playwright.
const { before, after, test } = require('node:test');
const assert = require('node:assert/strict');
const { mkdtempSync, readFileSync, rmSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
const { pathToFileURL } = require('node:url');
const { launch, writeReport } = require('./video_report_fixture.cjs');

let browser, dir, file;
before(async () => {
  browser = await launch();
  dir = mkdtempSync(join(tmpdir(), 'report-theme-'));
  file = join(dir, 'view.html');
  writeReport(file, [{
    name: 'Example.mp4', id: 'example', source: '/Videos', status: 'local',
    size: 1024, format: 'MP4', duration: 12, notes: ['Sample warning'],
  }], { serverUrl: 'https://viewer.example.test', issues: ['Sample issue'] });
});
after(async () => {
  await browser?.close();
  if (dir) rmSync(dir, { recursive: true, force: true });
});

async function viewer(t, options = {}) {
  const page = await browser.newPage({ colorScheme: 'light', ...options });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, []);
  });
  return page;
}

// Check actual foreground and backing surface for controls and text.
async function contrast(page, selectors) {
  const results = await page.evaluate(selectors => {
    function luminance(rgb) {
      const [r, g, b] = rgb.match(/\d+/g).map(n => n / 255)
        .map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    return selectors.map(selector => {
      const el = document.querySelector(selector);
      let surface = el;
      while (getComputedStyle(surface).backgroundColor === 'rgba(0, 0, 0, 0)') {
        surface = surface.parentElement;
      }
      const fg = luminance(getComputedStyle(el).color);
      const bg = luminance(getComputedStyle(surface).backgroundColor);
      return [selector, (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05)];
    });
  }, selectors);
  for (const [selector, ratio] of results) assert.ok(ratio >= 4.5, selector + ' ' + ratio);
}

test('hosted theme follows System live and remembers explicit choices under CSP', async t => {
  const page = await viewer(t);
  const body = readFileSync(file, 'utf8').replaceAll('<script>', '<script nonce="dGhlbWU=">');
  await page.route('**/*', route => route.fulfill({
    body, contentType: 'text/html',
    headers: { 'Content-Security-Policy':
      "default-src 'none'; script-src 'nonce-dGhlbWU='; style-src 'unsafe-inline'; img-src data:" },
  }));
  await page.goto('https://viewer.example.test/reports/collection/');
  const select = page.getByRole('combobox', { name: 'Theme', exact: true });
  const actual = () => page.locator('html').getAttribute('data-theme');
  const fields = ['#theme', '#generated', '#search', '#order', '#source',
    '.filename', '.badge', '.status', '#count'];
  assert.equal(await select.inputValue(), 'system');
  assert.equal(await actual(), 'light');
  await contrast(page, fields);
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.waitForSelector('html[data-theme=dark]');
  await page.click('#filters summary');
  await contrast(page, fields);
  await page.click('#filters summary');
  await page.click('.open');
  await contrast(page, ['#fileTitle', '#metadata dt', '.notice']);
  await page.click('#close');
  await select.selectOption('light');
  await page.reload();
  assert.equal(await actual(), 'light');
  assert.equal(await select.inputValue(), 'light');
  await select.selectOption('dark');
  await page.emulateMedia({ colorScheme: 'light' });
  await page.reload();
  assert.equal(await actual(), 'dark');
  await select.selectOption('system');
  await page.reload();
  assert.equal(await select.inputValue(), 'system');
  assert.equal(await actual(), 'light');
});

test('standalone mobile report works with blocked storage and a long Sources label', async t => {
  const page = await viewer(t, { viewport: { width: 320, height: 700 } });
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {
      get() { throw new DOMException('Blocked', 'SecurityError'); },
    });
  });
  await page.goto(pathToFileURL(file).href);
  await page.selectOption('#theme', 'dark');
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
  await contrast(page, ['#theme', '#sources', '.filename', '.status', '#count']);
  assert.ok(await page.locator('.mast').evaluate(el => el.scrollWidth <= el.clientWidth));
  await page.reload();
  assert.equal(await page.inputValue('#theme'), 'system');
});
