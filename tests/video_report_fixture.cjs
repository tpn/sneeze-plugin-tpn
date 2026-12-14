// Standalone fixtures for the browser tests and scale measurements.
const { readFileSync, writeFileSync, appendFileSync } = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const playwright = require('playwright');

async function launch() {
  const channel = process.env.VIDEO_REPORT_BROWSER || 'chromium';
  if (channel === 'firefox' || channel === 'webkit') return playwright[channel].launch();
  return playwright.chromium.launch(channel === 'chromium' ? {} : { channel });
}

function writeReport(file, rows, header = {}) {
  const dir = path.join(__dirname, '../src/sneeze/tpn/video_report');
  const read = name => readFileSync(path.join(dir, 'report.' + name), 'utf8');
  const [start, end] = read('html').replace('/* style */', () => read('css'))
    .replace('/* theme */', () => readFileSync(path.join(dir, 'theme.js'), 'utf8'))
    .replace('/* code */', () => read('js')).split('<!-- catalog -->');
  const data = {
    title: 'Studio archive', generated: '2026-09-16T19:24:08+00:00',
    rows: [], id: 'collection', roots: ['/Videos'], ...header,
  };
  const json = obj => JSON.stringify(obj).replaceAll('<', '\\u003c');
  writeFileSync(file, start + '<script type="application/json" id="video-report">' +
    json(data) + '</script>');
  let batch = [];
  function flush() {
    appendFileSync(file, '<script type="application/json" class="video-rows">' +
      json(batch) + '</script>');
    batch = [];
  }
  for (const row of rows) {
    batch.push(row);
    if (batch.length === 100) flush();
  }
  if (batch.length) flush();
  appendFileSync(file, end);
}

// Generate a small, repeatable set of true JPEGs. No user media is needed.
function samples() {
  const bytes = execFileSync(process.env.FFMPEG || 'ffmpeg', [
    '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=320x180:r=5',
    '-frames:v', '12', '-c:v', 'mjpeg', '-q:v', '3', '-f', 'image2pipe', '-',
  ]);
  const frames = [];
  let offset = 0;
  while (offset < bytes.length) {
    const end = bytes.indexOf(Buffer.from([0xff, 0xd9]), offset);
    if (end === -1) throw new Error('Incomplete JPEG fixture');
    frames.push(bytes.subarray(offset, end + 2));
    offset = end + 2;
  }
  return frames;
}

function* movies(count, images) {
  const formats = ['MP4', 'WEBM', 'MOV', 'MKV'];
  for (let i = 0; i < count; i++) {
    const format = formats[i % formats.length];
    const name = 'Camera ' + (i + 1) + '.' + format.toLowerCase();
    const duration = 20 + i % 130;
    // A JPEG comment makes each frame distinct, avoiding a cache-only trial.
    const frames = [0.1, 0.5, 0.9].map((fraction, f) => {
      const bytes = images[(i + f) % images.length];
      const marker = Buffer.alloc(8);
      marker.writeUInt32BE(0xfffe0006);
      marker.writeUInt32BE(3 * i + f, 4);
      const jpeg = Buffer.concat([bytes.subarray(0, 2), marker, bytes.subarray(2)]);
      return { jpeg: jpeg.toString('base64'), time: duration * fraction };
    });
    yield {
      id: String(i), revision: 'rev' + i, name, format, duration, frames,
      source: '/Videos', path: '/Videos/' + name, uri: 'file:///Videos/' + name,
      size: 100000000 + i * 14567, md5: i.toString(16).padStart(32, '0'),
      width: 1920, height: 1080, fps: 29.97, bitrate: 9710254, status: 'local',
      codec: format === 'WEBM' ? 'vp9' : 'h264',
      created: '2020-01-01T15:00:00-05:00',
      modified: '2021-03-06T16:25:00Z', fileCreated: '2020-01-01T21:00:00Z',
      filesystem: { FinderTags: ['Vacation', 'Draft'] },
      extra: { 'QuickTime:Model': 'Model ' + (i % 10) },
      probe: {
        format: { tags: { title: name, location: 'Bay ' + (i % 20) } },
        streams: [{ codec_type: 'video', width: 1920, height: 1080 },
          { codec_type: 'audio', codec_name: 'aac', channels: 2, sample_rate: '48000' }],
      },
    };
  }
}

module.exports = { launch, movies, samples, writeReport };
