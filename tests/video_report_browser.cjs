// Run with node --test tests/video_report_browser.cjs. Needs Playwright and FFmpeg.
const { before, after, test } = require('node:test');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const { mkdtempSync, rmSync, writeFileSync } = require('node:fs');
const { join } = require('node:path');
const { tmpdir } = require('node:os');
const { pathToFileURL } = require('node:url');
const { launch, samples, movies, writeReport } = require('./video_report_fixture.cjs');

const site = 'https://viewer.example.test';
let browser, dir, images;
before(async () => {
  images = samples();
  browser = await launch();
  dir = mkdtempSync(join(tmpdir(), 'viewer-test-'));
});
after(async () => {
  await browser?.close();
  if (dir) rmSync(dir, { recursive: true, force: true });
});

function rows(n) { return [...movies(n, images)]; }
async function viewer(t, data, options = {}) {
  const file = join(dir, 'report.html');
  writeReport(file, data, options.header);
  const page = await browser.newPage(options.context || {});
  page.setDefaultTimeout(6000);
  const errors = [], requests = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', r => {
    // WebKit reports in-memory blob URLs for inline resources. Keep all
    // media loads and all file or network requests in this assertion.
    if (r.resourceType() === 'document') return;
    if (r.resourceType() !== 'media' && /^(data|blob):/.test(r.url())) return;
    requests.push(r.url());
  });
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, []);
  });
  if (options.hosted) {
    await page.route('**/*', route => {
      if (route.request().resourceType() === 'document') {
        return route.fulfill({ path: file, contentType: 'text/html' });
      }
      if (route.request().method() === 'HEAD' && options.headStatus) {
        return route.fulfill({ status: options.headStatus(route.request().url()) });
      }
      return route.fulfill({ status: 415, body: 'Unsupported media' });
    });
    await page.goto(site + '/reports/collection/');
  } else await page.goto(pathToFileURL(file).href);
  return { page, requests };
}

test('all columns sort in both directions, with numeric, date, tag and tie cases', async t => {
  const data = rows(3);
  Object.assign(data[0], {
    width: 800, height: 1200, size: 900000000, created: '2024-05-21T13:00:00+05:00',
  });
  Object.assign(data[1], {
    width: 1200, height: 800, size: 2000000000, created: '2024-05-21T09:00:00Z',
  });
  Object.assign(data[2], { width: null, height: null, size: null, created: null });
  const { page, requests } = await viewer(t, data);
  const order = page.locator('#order');
  const visible = () => page.locator('#rows tr').evaluateAll(items => items.map(i => i.dataset.id));
  const keys = await order.locator('option').evaluateAll(items => items.map(i => i.value));
  for (const field of ['width', 'height', 'size', 'created', 'modified', 'fileCreated',
    'md5', 'tracks', 'audio', 'fps', 'bitrate', 'format', 'codec', 'duration', 'preview']) {
    assert.ok(keys.includes(field), field);
  }
  // Activate each real header, including discovered stream and tag fields.
  const directions = await page.evaluate(() => {
    const result = [];
    for (const input of document.querySelectorAll('#fields input')) {
      if (!input.checked) input.click();
    }
    for (const option of document.querySelectorAll('#order option')) {
      const button = () => [...document.querySelectorAll('th button')]
        .find(b => b.dataset.column === option.value);
      button().click();
      const first = button().parentElement.getAttribute('aria-sort');
      button().click();
      result.push([first, button().parentElement.getAttribute('aria-sort')]);
    }
    return result;
  });
  assert.equal(directions.length, keys.length);
  for (const pair of directions) assert.deepEqual(pair.sort(), ['ascending', 'descending']);
  for (const key of ['size', 'width', 'created', 'height']) {
    const ids = key === 'height' ? ['1', '0'] : ['0', '1'];
    await order.selectOption(key);
    assert.deepEqual(await visible(), [...ids, '2'], key);
    await page.click('#direction');
    assert.deepEqual(await visible(), [...ids.reverse(), '2'], key);
  }
  await order.selectOption({ label: 'QuickTime:Model' });
  assert.deepEqual(await visible(), ['0', '1', '2']);
  await page.click('#direction');
  assert.deepEqual(await visible(), ['2', '1', '0']);
  await order.selectOption('fps');
  assert.deepEqual(await visible(), ['0', '1', '2']);
  await order.selectOption('md5');
  await page.click('#direction');
  assert.deepEqual(await visible(), ['2', '1', '0']);
  assert.deepEqual(requests, []);
});

function filenameControls(page) {
  const header = page.locator('#head th:has(button[data-column=name])');
  const handle = header.getByRole('separator', { name: 'Resize filename column', exact: true });
  const width = () => header.evaluate(th => th.getBoundingClientRect().width);
  return { header, handle, width };
}

test('dragging or using arrows on the filename separator preserves other columns and sorting', async t => {
  const { page, requests } = await viewer(t, rows(3), {
    context: { viewport: { width: 1040, height: 800 } },
  });
  await page.click('#columns summary');
  await page.locator('#fields input[value=md5]').check();
  await page.click('#columns summary');
  const { header, handle, width } = filenameControls(page);
  const layout = () => page.locator('.scroller').evaluate(scroller => ({
    table: scroller.querySelector('table').getBoundingClientRect().width,
    overflow: scroller.scrollWidth - scroller.clientWidth,
    others: [...scroller.querySelectorAll('th')]
      .filter(th => !th.querySelector('button[data-column=name]'))
      .map(th => th.getBoundingClientRect().width),
  }));
  const ids = () => page.locator('#rows tr').evaluateAll(rows => rows.map(row => row.dataset.id));
  const initial = await ids(), before = await layout(), start = await width();
  assert.ok(await handle.evaluate(el => el.classList.contains('filename-resize')));
  await handle.scrollIntoViewIfNeeded();
  const box = await handle.boundingBox();
  assert.ok(box && box.width && box.height);
  const x = box.x + box.width / 2, y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 160, y, { steps: 8 });
  await page.mouse.up();
  const dragged = await width(), after = await layout();
  assert.ok(dragged > start + 120, 'filename follows the pointer');
  assert.ok(after.table - before.table >= dragged - start - 2, 'table grows with the column');
  assert.ok(after.overflow > before.overflow, 'extra width scrolls horizontally');
  assert.equal(after.others.length, before.others.length);
  after.others.forEach((w, i) => assert.ok(w >= before.others[i] - 1, 'neighbor ' + i + ' shrank'));
  await handle.press('ArrowRight');
  const wider = await width();
  assert.ok(wider > dragged);
  await handle.press('ArrowLeft');
  assert.ok(await width() < wider);
  assert.deepEqual(await ids(), initial);
  assert.equal(await header.getAttribute('aria-sort'), 'ascending');
  await header.locator('button[data-column=name]').click();
  assert.equal(await header.getAttribute('aria-sort'), 'descending');
  assert.deepEqual(await ids(), initial.reverse());
  assert.deepEqual(requests, []);
});

test('double-click fits the longest filtered filename even on a later page', async t => {
  const data = rows(12);
  data.slice(0, 10).forEach((row, i) => { row.name = 'Take ' + i + '.mov'; });
  data[10].name = 'Take 99 ' + 'W'.repeat(30) + '.mov';
  data[11].name = 'Excluded ' + 'W'.repeat(48) + '.mp4';
  const { page, requests } = await viewer(t, data);
  const { handle, width } = filenameControls(page);
  await page.selectOption('#limit', '10');
  await page.fill('#search', 'Take');
  const longest = page.locator('#rows tr[data-id="10"] .filename');
  assert.equal(await longest.count(), 0);
  const start = await width();
  await handle.dblclick();
  const fitted = await width();
  assert.ok(fitted > start, 'fit includes matching rows beyond the current page');
  await page.click('#after');
  assert.equal(await longest.textContent(), data[10].name);
  assert.ok(await longest.evaluate(el =>
    el.scrollWidth <= el.clientWidth + 1 && el.scrollWidth <= el.closest('td').clientWidth + 1),
    'full filename fits without ellipsis');
  await page.fill('#search', 'Excluded');
  await handle.dblclick();
  assert.ok(await width() > fitted + 80, 'the first fit ignored the longer excluded name');
  assert.deepEqual(requests, []);
});

test('returning from a thumbnail closes the hover strip without rebuilding the page', async t => {
  const { page } = await viewer(t, rows(2));
  const result = await page.evaluate(async () => {
    const thumbnail = document.querySelector('.preview');
    const dialog = document.getElementById('details');
    const done = new Promise(resolve => dialog.addEventListener('close', resolve, { once: true }));
    thumbnail.focus();
    thumbnail.click();
    dialog.close();
    await done;
    return { same: thumbnail.isConnected, hidden: document.getElementById('peek').hidden };
  });
  assert.deepEqual(result, { same: true, hidden: true });
});

test('full filtered order drives paging, arrows, hover, cues and Escape focus', async t => {
  const data = rows(113);
  for (const row of data.slice(0, 102)) row.source = '/Other';
  data[102].status = 'missing';
  const { page, requests } = await viewer(t, data);
  await page.click('#filters summary');
  await page.selectOption('#source', '/Videos');
  await page.click('#filters summary');
  await page.selectOption('#limit', '10');
  await page.selectOption('#order', 'size');
  await page.click('#direction');
  await page.click('#columns summary');
  await page.locator('#fields input[value=size]').uncheck();
  await page.click('#columns summary');
  assert.equal(await page.locator('#order').inputValue(), 'size');
  assert.equal(await page.locator('th button[data-column=size]').count(), 0);
  assert.equal(await page.locator('#rows tr').first().getAttribute('data-id'), '112');
  await page.locator('.preview').first().hover();
  assert.equal(await page.locator('#peek img').count(), 3);
  await page.locator('#peek button').nth(1).click();
  assert.match(await page.locator('#play').textContent(), /Play from/);
  await page.keyboard.press('Escape');
  await page.locator('.open').last().click();
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.locator('#position').textContent(), '11 of 11');
  assert.equal(await page.locator('#fileTitle').textContent(), data[102].name);
  assert.equal(await page.locator('#play').isVisible(), false);
  assert.equal(await page.locator('#frames img').count(), 3);
  await page.keyboard.press('ArrowLeft');
  assert.equal((await page.locator('#play').textContent()).trim(), 'Play');
  await page.click('#forward');
  await page.keyboard.press('Escape');
  await page.waitForSelector('tr[data-id="102"] .open:focus');
  assert.equal(await page.locator('#rows tr').count(), 1);
  assert.deepEqual(requests, []);
});

test('mobile, hostile tags, duplicate hints and error filters', async t => {
  const data = rows(5);
  const text = 'Γάτα </script><img src=x onerror="window.injection=1">';
  Object.assign(data[1], { duplicate: true, notes: [text], name: text });
  data[1].extra['QuickTime:Model'] = 'Pinecone';
  data[3].duplicate = true;
  const { page, requests } = await viewer(t, data, {
    context: { viewport: { width: 375, height: 810 }, hasTouch: true },
  });
  await page.selectOption('#order', 'height');
  assert.equal(await page.locator('thead').isVisible(), false);
  await page.tap('#filters summary');
  await page.check('#duplicate');
  assert.equal(await page.locator('#rows tr').count(), 2);
  await page.check('#errors');
  assert.equal(await page.locator('#rows tr').count(), 1);
  await page.tap('#clear');
  await page.fill('#search', 'pinecone');
  assert.equal(await page.locator('.filename').textContent(), text);
  await page.tap('.preview');
  await page.locator('#frames button').nth(2).tap();
  assert.equal(await page.locator('#fileTitle').textContent(), text);
  assert.equal(await page.evaluate(() => window.injection), undefined);
  assert.equal(await page.evaluate(() => document.body.scrollWidth <= innerWidth), true);
  assert.equal(await page.evaluate(() => document.querySelector('.stage').offsetTop <
    document.querySelector('.info').offsetTop), true);
  assert.deepEqual(requests, []);
});

test('Photos selection, cloud warning and versioned URL with zero reads before Play', async t => {
  const data = rows(2);
  const photo = { ...data[0], photoId: 'asset-id', edited: true, status: 'online',
    cloud: 'iCloud', original: { ...data[1], duration: 60 }, originalSize: 2000000000 };
  const { page, requests } = await viewer(t, [photo], { hosted: true });
  // WebKit on Windows sends video through the native media stack, which
  // may reject a mock host without emitting a Playwright network event.
  await page.evaluate(() => {
    window.assigned = [];
    const player = document.querySelector('#player');
    new MutationObserver(changes => {
      for (const c of changes) {
        const src = c.oldValue || player.getAttribute('src');
        if (src) window.assigned.push(src);
      }
    }).observe(player, { attributes: true, attributeOldValue: true, attributeFilter: ['src'] });
  });
  async function assertVersion(which) {
    const expected = site + '/media/collection/0/' + which + '/rev0';
    assert.equal(await page.evaluate(() => window.assigned.at(-1)), expected);
    if (requests.length || browser.browserType().name() !== 'webkit') {
      assert.equal(requests.at(-1), expected);
    }
  }
  assert.equal(await page.locator('#server').getAttribute('href'), '/');
  await page.click('.open');
  assert.match(await page.locator('#warning').textContent(), /may download/);
  assert.equal(await page.locator('#current').getAttribute('aria-pressed'), 'true');
  await page.locator('#frames button').nth(1).click();
  await page.click('#original');
  assert.equal((await page.locator('#play').textContent()).trim(), 'Play');
  assert.match(await page.locator('#metadata').innerText(), /01:00/);
  assert.match(await page.locator('#metadata').innerText(), /Original MD5/);
  await page.click('#stream');
  assert.deepEqual(requests, []);
  assert.deepEqual(await page.evaluate(() => window.assigned), []);
  assert.equal(await page.locator('#player').getAttribute('src'), null);
  await page.click('#play');
  await page.waitForSelector('#playError');
  await assertVersion('original');
  assert.match(await page.locator('#playError').textContent(), /external player/);
  assert.equal(await page.locator('#frames img').count(), 3);
  await page.click('#current');
  await page.click('#play');
  await page.waitForSelector('#playError');
  await assertVersion('current');
});

test('stale and withdrawn streams explain recovery after Play', async t => {
  const { page, requests } = await viewer(t, rows(2), {
    hosted: true, headStatus: url => url.endsWith('rev0') ? 409 : 404,
  });
  await page.locator('.open').first().click();
  assert.deepEqual(requests, []);
  await page.click('#play');
  await page.getByText(/Reopen the latest report/).waitFor();
  assert.equal(await page.locator('#stream').isVisible(), false);
  await page.click('#forward');
  assert.equal(await page.locator('#stream').isVisible(), true);
  await page.click('#play');
  await page.getByText(/no longer available/).waitFor();
  assert.equal(await page.locator('#stream').isVisible(), false);
});

test('a late status check cannot replace the next movie’s controls', async t => {
  const { page } = await viewer(t, rows(2), { hosted: true });
  await page.evaluate(() => {
    window.fetch = () => new Promise(resolve => {
      window.finishHead = () => resolve({ status: 409 });
    });
  });
  await page.locator('.open').first().click();
  await page.click('#play');
  await page.waitForFunction(() => !!window.finishHead);
  await page.click('#forward');
  await page.evaluate(() => window.finishHead());
  assert.equal(await page.locator('#stream').isVisible(), true);
  assert.equal(await page.locator('#playError').isVisible(), false);
});

test('online files without known size need refresh, Photos can still stream', async t => {
  const data = rows(2);
  Object.assign(data[0], { cloud: 'iCloud Drive', size: null, status: 'online' });
  Object.assign(data[1], { photoId: 'asset', size: null, status: 'online' });
  const { page, requests } = await viewer(t, data, { hosted: true });
  await page.locator('.open').first().click();
  assert.equal(await page.locator('#play').isVisible(), false);
  assert.equal(await page.locator('#stream').isVisible(), false);
  assert.match(await page.locator('#playError').innerText(), /refresh the report/);
  await page.click('#forward');
  assert.equal(await page.locator('#play').isVisible(), true);
  assert.match(await page.locator('#warning').innerText(), /size unknown/);
  assert.deepEqual(requests, []);
});

test('standalone Photos has no direct playback, including Original', async t => {
  const data = rows(2);
  const { page, requests } = await viewer(t, [
    { ...data[0], edited: true, photoId: 'asset', original: data[1] },
  ], { header: { serverUrl: site } });
  await page.click('.open');
  for (const id of ['current', 'original']) {
    await page.click('#' + id);
    assert.equal(await page.locator('#play').isVisible(), false);
    assert.equal(await page.locator('#openServed').getAttribute('href'), site + '/reports/collection/');
  }
  assert.deepEqual(requests, []);
});

test('direct local video starts at a cue and releases the stream on navigation', async t => {
  const data = rows(2);
  const h264 = browser.browserType().name() === 'webkit';
  const clip = join(dir, h264 ? 'Clip #1.mp4' : 'Clip #1 · 東京.webm');
  execFileSync(process.env.FFMPEG || 'ffmpeg', [
    '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=160x90:r=10:d=5',
    '-c:v', ...(h264 ? ['libx264', '-pix_fmt', 'yuv420p'] : ['libvpx-vp9', '-speed', '8']), clip,
  ]);
  data[0].uri = pathToFileURL(clip).href;
  data[0].frames[1].time = 2.5;
  const bad = join(dir, 'invalid.mov');
  writeFileSync(bad, 'invalid');
  data[1].uri = pathToFileURL(bad).href;
  const { page, requests } = await viewer(t, data);
  await page.locator('.open').first().click();
  await page.locator('#frames button').nth(1).click();
  assert.equal(await page.locator('#player').getAttribute('src'), null);
  assert.deepEqual(requests, []);
  await page.click('#play');
  await page.waitForFunction(() => {
    const player = document.getElementById('player');
    return player.currentTime >= 2.5 && player.readyState >= 2;
  });
  await page.click('#forward');
  assert.equal(await page.locator('#player').getAttribute('src'), null);
  await page.click('#play');
  await page.waitForSelector('#playError');
  assert.match(await page.locator('#playError').textContent(), /file path/);
});

test('a Unicode path keeps the server fallback when local access fails', async t => {
  const [row] = rows(1);
  row.uri = pathToFileURL(join(dir, 'Clip #1 · 東京.mov')).href;
  const { page, requests } = await viewer(t, [row], { header: { serverUrl: site } });
  await page.click('.open');
  assert.deepEqual(requests, []);
  await page.click('#play');
  await page.waitForSelector('#playError');
  assert.match(await page.locator('#playError').textContent(), /external player/);
  assert.equal(await page.locator('#openServed').getAttribute('href'), site + '/reports/collection/');
  assert.ok(requests.every(url => url.startsWith('file:')));
});
