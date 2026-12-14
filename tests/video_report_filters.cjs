// Run with node --test tests/video_report_filters.cjs. Only Playwright is needed.
const { before, after, test } = require('node:test');
const assert = require('node:assert/strict');
const { mkdtempSync, rmSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
const { pathToFileURL } = require('node:url');
const { launch, writeReport } = require('./video_report_fixture.cjs');

let browser;
before(async () => { browser = await launch(); });
after(async () => { await browser?.close(); });

function movie(id, width, height, label = 'River') {
  const name = String(id).padStart(4, '0') + ' ' + label + '.mp4';
  return {
    id: String(id), revision: 'rev' + id, name, width, height,
    path: '/Videos/' + name, source: '/Videos', status: 'local',
    size: 5000000 - id, duration: 10, format: 'MP4', codec: 'h264',
  };
}

async function viewer(t, rows) {
  const dir = mkdtempSync(join(tmpdir(), 'report-filters-'));
  const file = join(dir, 'report.html');
  const url = pathToFileURL(file).href;
  const errors = [], requests = [];
  const page = await browser.newPage();
  page.setDefaultTimeout(15000);
  t.after(async () => {
    await page.close();
    rmSync(dir, { recursive: true, force: true });
    assert.deepEqual(errors, []);
    assert.deepEqual(requests, []);
  });
  writeReport(file, rows);
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', request => {
    if (request.resourceType() === 'document' && request.url() === url) return;
    if (request.resourceType() !== 'media' && /^(data|blob):/.test(request.url())) return;
    requests.push(request.url());
  });
  await page.route(/^https?:/, route => route.abort());
  await page.goto(url);
  return page;
}

const visible = page => page.locator('#rows tr').evaluateAll(rows => rows.map(r => r.dataset.id));
const options = select => select.locator('option').evaluateAll(items => items.map(o => o.value));

test('larger page sizes preserve global sort order across the 1000-row boundary', async t => {
  const rows = Array.from({ length: 1007 }, (_, i) => movie(i, 1280, 720));
  const page = await viewer(t, rows);
  const limit = page.locator('#limit');
  const choices = await options(limit);
  const medium = choices.find(n => n === '200' || n === '250');
  assert.ok(medium);
  const ids = rows.map(r => r.id);
  for (const n of [medium, '500', '1000']) {
    assert.ok(choices.includes(n), n);
    await limit.selectOption(n);
    assert.deepEqual(await visible(page), ids.slice(0, Number(n)));
  }
  await page.click('#after');
  assert.deepEqual(await visible(page), ids.slice(1000));
  assert.ok(await page.isDisabled('#after'));

  // Sizes decrease with ID. Sorting from the last page must reorder every row.
  await page.selectOption('#order', 'size');
  const bySize = [...ids].reverse();
  assert.ok(await page.isDisabled('#before'));
  assert.deepEqual(await visible(page), bySize.slice(0, 1000));
  await page.click('#after');
  assert.deepEqual(await visible(page), bySize.slice(1000));
  await page.click('#before');
  await page.click('#direction');
  assert.deepEqual(await visible(page), ids.slice(0, 1000));
});

test('resolution includes portrait, rotated, scope, DCI and unknown dimensions', async t => {
  const rows = [
    movie(0, 854, 480), movie(1, 480, 854),
    movie(2, 1280, 720), movie(3, 720, 1280),
    movie(4, 1920, 1080), movie(5, 1080, 1920),
    movie(6, 3840, 2160), movie(7, 2160, 3840),
    { ...movie(8, 1920, 1080), rotation: 90, displayWidth: 1080, displayHeight: 1920 },
    { ...movie(9, 720, 1280), rotation: 270, displayWidth: 1280, displayHeight: 720 },
    { ...movie(10), displayWidth: 2160, displayHeight: 3840 },
    movie(11, 1920, 800), movie(12, 4096, 2160),
    { ...movie(13, null, null), status: 'unavailable' },
    movie(14, 2560, 1080),
  ];
  const page = await viewer(t, rows);
  await page.click('#filters summary');
  const resolution = page.locator('#filters select#resolution');
  assert.equal(await resolution.evaluate(el => el.multiple), false);
  const values = await options(resolution);
  for (const [value, ids] of [
    ['480p', [0, 1]], ['720p', [2, 3, 9]], ['1080p', [4, 5, 8, 11, 14]],
    ['4K', [6, 7, 10, 12]], ['unknown', [13]],
  ]) {
    assert.ok(values.includes(value), value);
    await resolution.selectOption(value);
    assert.deepEqual(await visible(page), ids.map(String), value);
  }
  await page.click('#clear');
  assert.deepEqual(await visible(page), rows.map(r => r.id));
});

test('resolution and search drive details navigation and clear independently', async t => {
  const rows = Array.from({ length: 24 }, (_, i) =>
    i % 2 ? movie(i, 1280, 720) : movie(i, 1920, 1080));
  rows.push(movie(24, 1920, 1080, 'Forest'));
  const page = await viewer(t, rows);
  await page.selectOption('#limit', '10');
  await page.fill('#search', 'river');
  await page.click('#after');
  await page.click('#filters summary');
  await page.selectOption('#resolution', '1080p');
  await page.click('#filters summary');
  const matches = rows.filter(r => r.height === 1080 && r.name.includes('River'));
  assert.deepEqual(await visible(page), matches.slice(0, 10).map(r => r.id));
  await page.locator('#rows .open').last().click();
  await page.keyboard.press('ArrowRight');
  await page.click('#forward');
  assert.ok(await page.isDisabled('#forward'));
  await page.click('#back');
  await page.keyboard.press('Escape');
  await page.waitForSelector('tr[data-id="20"] .open:focus');
  assert.deepEqual(await visible(page), ['20', '22']);

  await page.click('#filters summary');
  await page.click('#clear');
  assert.equal(await page.inputValue('#resolution'), '');
  assert.equal(await page.inputValue('#search'), 'river');
  assert.deepEqual(await visible(page), rows.slice(0, 10).map(r => r.id));
  await page.fill('#search', 'forest');
  assert.deepEqual(await visible(page), ['24']);
});

test('folder navigation shows one level, counts descendants and combines with other filters', async t => {
  const paths = ['C:\\Clips\\root', 'c:/CLIPS/Trips/river', 'C:/Clips/Trips/Day 1/snow',
    'C:/Clips/Trips/Day 1/boat', 'C:/Clips/Trips extra/train', 'C:/Clips/Empty-looking <img>/bird',
    '//nas/media/Trips/sea', '/home/me/One/test.mov', '/home/me/one/test.mov', '/archive/solo.mp4'];
  const rows = paths.map((path, i) => ({
    ...movie(i, ...(i === 3 ? [3840, 2160] : [1280, 720])), path,
    source: i === 9 ? path : i > 6 ? '/home/me' : i === 6 ? '\\\\nas\\media' :
      i === 2 ? 'C:\\Clips\\Trips' : 'C:\\Clips',
  }));
  rows.push({ ...movie(10), photoId: 'asset', path: null, source: 'photos://system' });
  const page = await viewer(t, rows);
  const names = () => page.locator('.folder-name').allTextContents();
  const open = name => page.locator('.folder-child').filter({ has: page.getByText(name, { exact: true }) }).click();
  await page.click('#filters summary');
  const roots = ['C:\\Clips', '\\\\nas\\media', '/home/me', '/archive', 'Apple Photos'];
  assert.deepEqual((await names()).sort(), roots.sort());
  await open('C:\\Clips');
  assert.ok(await page.isVisible('#filters .filter-menu'));
  assert.deepEqual(await names(), ['Empty-looking <img>', 'Trips', 'Trips extra']);
  assert.equal(await page.locator('.folder-list img').count(), 0);
  assert.deepEqual(await visible(page), ['0', '1', '2', '3', '4', '5']);
  assert.equal(await page.locator('.folder-count').nth(1).textContent(), '3');
  await open('Trips');
  assert.deepEqual(await names(), ['Day 1']);
  assert.deepEqual(await visible(page), ['1', '2', '3']);
  await page.check('.folder-only input');
  assert.deepEqual(await visible(page), ['1']);
  await open('Day 1');
  assert.deepEqual(await visible(page), ['2', '3']);
  await page.selectOption('#resolutionMatch', 'max');
  await page.selectOption('#resolution', '720p');
  assert.deepEqual(await visible(page), ['2']);
  assert.equal(await page.locator('#matches').textContent(), '1 video');
  await page.locator('.folder-ancestor').last().click();
  assert.deepEqual(await visible(page), ['1', '2']);
  await page.click('#filterDone');
  assert.equal(await page.locator('#active').textContent(), '2');
  await page.getByRole('button', { name: 'Remove At most 720p' }).click();
  assert.deepEqual(await visible(page), ['1', '2', '3']);
  await page.click('#applied .chip');
  assert.deepEqual(await visible(page), rows.map(r => r.id));
  await page.click('#filters summary');
  await open('\\\\nas\\media');
  assert.deepEqual(await names(), ['Trips']);
  await open('Trips');
  assert.deepEqual(await visible(page), ['6']);
  const all = () => page.locator('.folder-ancestor').first().click();
  await all();
  await open('/home/me');
  assert.deepEqual((await names()).sort(), ['One', 'one']);
  await open('one');
  assert.deepEqual(await visible(page), ['8']);
  await all();
  await open('Apple Photos');
  assert.deepEqual(await visible(page), ['10']);
  await page.click('#clear');
  assert.deepEqual(await visible(page), rows.map(r => r.id));
});

test('resolution cutoffs exclude unknown sizes and respect display orientation on a phone', async t => {
  const rows = [movie(0, 320, 240), movie(1, 640, 480),
    { ...movie(2, 1280, 720), rotation: -90 }, movie(3, 1920, 1080),
    movie(4, 2160, 3840), movie(5, null, null), movie(6, 720, 720)];
  const page = await viewer(t, rows);
  await page.setViewportSize({ width: 320, height: 640 });
  await page.click('#filters summary');
  await page.selectOption('#resolutionMatch', 'max');
  await page.selectOption('#resolution', '720p');
  assert.deepEqual(await visible(page), ['0', '1', '2', '6']);
  await page.selectOption('#orientation', 'Landscape');
  assert.deepEqual(await visible(page), ['0', '1']);
  await page.selectOption('#orientation', 'Portrait');
  assert.deepEqual(await visible(page), ['2']);
  await page.selectOption('#resolutionMatch', 'min');
  assert.deepEqual(await visible(page), ['2', '4']);
  await page.selectOption('#orientation', '');
  assert.deepEqual(await visible(page), ['2', '3', '4', '6']);
  await page.selectOption('#resolution', 'unknown');
  assert.ok(await page.isDisabled('#resolutionMatch'));
  assert.deepEqual(await visible(page), ['5']);
  assert.ok(await page.locator('.filter-body').evaluate(el => el.scrollWidth <= el.clientWidth));
  await page.click('#clear');
  assert.equal(await page.inputValue('#resolutionMatch'), 'is');
  assert.equal(await page.isDisabled('#resolutionMatch'), false);
  assert.deepEqual(await visible(page), rows.map(r => r.id));
});

test('large sibling lists can be narrowed without searching the catalog', async t => {
  const rows = Array.from({ length: 35 }, (_, i) => ({
    ...movie(i, 854, 480), path: '/Videos/Trip ' + i + '/nested/video.mp4',
  }));
  const page = await viewer(t, rows);
  await page.click('#filters summary');
  await page.click('.folder-child');
  await page.fill('.folder-search', 'nested');
  assert.equal(await page.locator('.folder-child:visible').count(), 0);
  assert.ok(await page.isVisible('.folder-empty'));
  await page.fill('.folder-search', 'trip 31');
  assert.equal(await page.locator('.folder-child:visible').count(), 1);
  assert.equal(await page.inputValue('#search'), '');
  await page.click('.folder-child:visible');
  assert.deepEqual(await visible(page), ['31']);
  assert.equal(await page.locator('.folder-name').textContent(), 'nested');
});

test('pending large-page searches preserve the selected video by identity', async t => {
  const page = await viewer(t, [movie(0), movie(1), movie(2)]);
  await page.selectOption('#limit', '200');
  // Click in the same event turn to avoid depending on the debounce interval.
  const searchThenClick = id => page.evaluate(id => {
    const search = document.getElementById('search');
    search.value = '0002';
    search.dispatchEvent(new Event('input'));
    document.querySelector('tr[data-id="' + id + '"] .open').click();
  }, id);
  await searchThenClick(0);
  assert.equal(await page.isVisible('#details'), false);
  assert.deepEqual(await visible(page), ['2']);
  await page.fill('#search', '');
  await page.waitForSelector('tr[data-id="0"]');
  await searchThenClick(2);
  assert.equal(await page.locator('#position').textContent(), '1 of 1');
  assert.equal(await page.locator('#fileTitle').textContent(), '0002 River.mp4');
  assert.ok(await page.isDisabled('#forward'));
  await page.keyboard.press('Escape');
  await page.waitForSelector('tr[data-id="2"] .open:focus');
});

test('legacy FFprobe rotations and literal backslashes in POSIX paths', async t => {
  const source = '/\\Clips';
  const page = await viewer(t, [
    { ...movie(0, 640, 360), source, path: source + '/a.mp4',
      rotation: '90', displayWidth: 640, displayHeight: 360 },
    { ...movie(1, 640, 360), source, path: source + '/b.mp4' },
  ]);
  await page.click('#filters summary');
  assert.deepEqual(await page.locator('.folder-name').allTextContents(), [source]);
  await page.click('.folder-child');
  await page.selectOption('#orientation', 'Portrait');
  assert.deepEqual(await visible(page), ['0']);
});
