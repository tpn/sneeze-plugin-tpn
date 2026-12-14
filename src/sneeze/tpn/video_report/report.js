(() => {
  'use strict';

  const $ = id => document.getElementById(id);
  const html = (tag, content, cls) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (content != null) el.append(content);
    return el;
  };
  function icon(name) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    const use = document.createElementNS(svg.namespaceURI, 'use');
    use.setAttribute('href', '#' + name);
    svg.setAttribute('aria-hidden', 'true');
    svg.append(use);
    return svg;
  }
  function button(text, cls, click) {
    const el = html('button', text, cls);
    el.onclick = click;
    return el;
  }
  // Parse and release one chunk at a time instead of concatenating all previews.
  function read(el) {
    const value = JSON.parse(el.textContent);
    el.remove();
    return value;
  }
  const report = read($('video-report'));
  const rows = report.rows;
  document.querySelectorAll('script.video-rows').forEach(el => rows.push(...read(el)));
  // Existing catalogs may store a string rotation tag and unswapped dimensions.
  function normalizeRotation(row) {
    if (typeof row?.rotation !== 'string') return;
    const degrees = Number(row.rotation);
    if (!Number.isFinite(degrees)) return;
    row.rotation = degrees;
    if (Math.abs(degrees) % 180 === 90 && row.width && row.height) {
      row.displayWidth = row.height;
      row.displayHeight = row.width;
    }
  }
  for (const row of rows) {
    normalizeRotation(row);
    normalizeRotation(row.original);
  }
  const hosted = ['https:', 'http:'].includes(location.protocol);
  function serverOrigin() {
    if (hosted) return location.origin;
    if (!report.serverUrl) return null;
    try {
      const url = new URL(report.serverUrl);
      if (['https:', 'http:'].includes(url.protocol)) return url.origin;
    } catch { /* No server configured. */ }
    return null;
  }
  const origin = serverOrigin();
  const reportLink = origin && origin + '/reports/' + encodeURIComponent(report.id) + '/';
  const title = report.title || 'Video report';
  document.title = title + ' · Media Viewer';
  document.querySelector('h1').textContent = title;
  if (origin) {
    $('server').hidden = false;
    $('server').href = hosted ? '/' : reportLink;
    if (!hosted) $('server').querySelector('span').textContent = 'Open on server';
  }

  const unknown = value => value == null || value === '' || Number.isNaN(value);
  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });
  const compare = (a, b) => typeof a === 'number' && typeof b === 'number'
    ? a - b : collator.compare(a, b);
  const number = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 });
  const short = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
  function metric(value, unit) {
    let power = 0;
    while (value >= 1000 && power < 5) { value /= 1000; power++; }
    return short.format(value) + ' ' + ['', 'k', 'M', 'G', 'T', 'P'][power] + unit;
  }
  const size = value => metric(value, 'B');
  function time(value) {
    const t = Math.max(0, Math.floor(value));
    const pad = n => String(n).padStart(2, '0');
    return (t >= 3600 ? Math.floor(t / 3600) + ':' : '') +
      pad(Math.floor(t / 60) % 60) + ':' + pad(t % 60);
  }
  function date(value, full = false) {
    const str = String(value).replace('T', ' ');
    if (!/^\d{4}-\d\d-\d\d/.test(str)) return str;
    const zone = /(?:Z|[+-]\d\d:?\d\d)$/.test(str);
    if (!full) return str.slice(0, 10) + (zone ? '' : ' *');
    return str + (zone ? '' : ' (time zone unknown)');
  }
  const availability = {
    local: 'Local', online: 'Online only', error: 'Error',
    missing: 'Missing', unavailable: 'Unavailable',
  };
  const status = row => row.status || (row.stale ? 'missing' : 'local');
  const source = row => row.source || (row.photoId ? 'Apple Photos' : row.cloud || 'File');
  const identity = row => row.path || row.photoId || row.id;
  const issues = row => !!row.notes?.length || !!row.error ||
    ['error', 'unavailable', 'missing'].includes(status(row));
  const audio = row => row.audio || row.probe?.streams?.filter(s => s.codec_type === 'audio');
  const details = $('details');
  const player = $('player');
  let results = [], page = 0, index = 0, sort = 'name', descending = false;
  let version = 'current', cue = 0;
  let visible;
  const columns = new Map();
  function column(id, name, get, format = String, group = 'Video') {
    columns.set(id, { id, name, get, format, group });
  }
  column('preview', 'Preview', r => r.frames?.length || 0);
  column('name', 'Filename', r => r.name);
  column('path', 'Full path', r => r.path);
  column('source', 'Source', source);
  column('status', 'Availability', r => availability[status(r)] || status(r));
  column('cloud', 'Cloud provider', r => r.cloud);
  column('format', 'Format', r => r.format);
  column('codec', 'Video encoding', r => r.codec);
  column('width', 'Width', r => r.width);
  column('height', 'Height', r => r.height);
  column('displayWidth', 'Display width', r => r.displayWidth);
  column('displayHeight', 'Display height', r => r.displayHeight);
  column('rotation', 'Rotation', r => r.rotation, value => value + '°');
  column('fps', 'Frame rate', r => r.fps, n => number.format(n) + ' fps');
  column('bitrate', 'Bitrate', r => r.bitrate, n => metric(n, 'bit/s'));
  column('size', 'File size', r => r.size, size);
  column('duration', 'Duration', r => r.duration, time);
  column('created', 'Media created', r => r.created, date);
  column('fileCreated', 'File created', r => r.fileCreated, date);
  column('modified', 'Modified', r => r.modified, date);
  column('lastSeen', 'Last analyzed', r => r.lastSeen, date);
  column('md5', 'MD5', r => r.md5);
  column('tracks', 'Audio streams', r => audio(r)?.length);
  column('audio', 'Audio encoding', r => audio(r)?.map(s => s.codec_name || 'Unknown').join(', '));
  column('duplicate', 'Possible duplicate', r => r.md5 ? (r.duplicate ? 'Yes' : 'No') : null);
  column('moved', 'Previous path', r => r.moved);
  column('photoId', 'Photos ID', r => r.photoId);
  column('originalSize', 'Original size', r => r.originalSize, size);

  // A metadata field is a path of keys, including stream positions. Never
  // interpret a tag name as an expression, selector or HTML fragment.
  const groups = {
    filesystem: 'Filesystem', probe: 'FFprobe', extra: 'ExifTool',
  };
  const metadata = new Map();
  function collect(value, path) {
    if (unknown(value)) return;
    if (typeof value === 'object' && (!Array.isArray(value) ||
        value.some(item => item && typeof item === 'object'))) {
      for (const key in value) {
        if (Object.hasOwn(value, key)) collect(value[key], [...path, key]);
      }
      return;
    }
    const id = JSON.stringify(path);
    if (!metadata.has(id)) metadata.set(id, path);
  }
  for (const row of rows) {
    for (const field of Object.keys(groups)) collect(row[field], [field]);
  }
  function readField(row, path) {
    let item = row;
    for (const key of path) {
      if (item == null || !Object.hasOwn(item, key)) return null;
      item = item[key];
    }
    return Array.isArray(item) ? item.join(', ') : item;
  }
  for (const [id, path] of [...metadata].sort(([a], [b]) => compare(a, b))) {
    const name = path.slice(1).map((part, i) =>
      i && path[i] === 'streams' ? 'Track ' + (Number(part) + 1) : part
    ).join(' › ');
    column(id, name, r => readField(r, path), String, groups[path[0]]);
  }
  function display(c, row, full = false) {
    const value = c.get(row);
    return unknown(value) ? '—' : c.format(value, full);
  }
  function keyFor(c, row) {
    const value = c.get(row);
    if (unknown(value)) return null;
    if (c.format === date) {
      // Keep a wall-clock time independent of the viewer's local time zone.
      const v = String(value);
      const stamp = Date.parse(v.includes('T') && !/(Z|[+-]\d\d:?\d\d)$/.test(v) ? v + 'Z' : v);
      return Number.isNaN(stamp) ? null : stamp;
    }
    if (c.group !== 'Video' && typeof value === 'string' && /^-?\d+(?:\.\d+)?$/.test(value)) {
      return Number(value);
    }
    return value;
  }

  function createFolderFilter(rows, onChange) {
    const browser = $('folderBrowser');
    const make = (name, path = name) => ({ name, path, children: new Map(), count: 0, direct: 0 });
    const all = make('All folders'), locations = new WeakMap();
    const windows = path => /^(?:[a-z]:|\/\/)/i.test(path);
    const key = path => windows(path) ? path.toLowerCase() : path;
    function normalize(path) {
      if (!path || typeof path !== 'string') return '';
      if (/^(?:[a-z]:[\\/]|\\\\|\/\/)/i.test(path)) {
        path = path.replaceAll('\\', '/').replace(/^\/\/\?\/UNC\//i, '//').replace(/^\/\/\?\//, '');
      }
      return path.replace(/\/+$/, '') || '/';
    }
    const roots = new Set((report.roots || []).map(path => key(normalize(path))));
    for (const row of rows) {
      if (!row.photoId) roots.add(key(normalize(source(row))));
    }

    function locate(row) {
      // Never derive a path or display name from a Photos library asset.
      const photos = row.photoId || source(row) === 'Apple Photos' || source(row) === 'photos://system';
      const file = photos ? '' : normalize(row.path);
      const base = file.match(/^(?:\/\/[^/]+\/[^/]+|[a-z]:|\/)/i)?.[0];
      if (!base) {
        const name = photos ? 'Apple Photos' : 'Other files';
        if (!all.children.has(name)) all.children.set(name, make(name));
        return all.children.get(name);
      }
      const parts = file.slice(base.length).split('/').filter(Boolean);
      parts.pop();
      let node = all, path = '';
      for (const part of [base, ...parts]) {
        path = (path && path !== '/' ? path + '/' : path) + part;
        const id = key(path);
        if (!node.children.has(id)) {
          const display = windows(path) ? path.replaceAll('/', '\\') + (path.endsWith(':') ? '\\' : '') : path;
          const child = make(part, display);
          child.root = roots.has(id);
          child.parent = node;
          node.children.set(id, child);
        }
        node = node.children.get(id);
      }
      if (roots.has(key(file))) node.root = true; // A single-file source starts at its parent.
      return node;
    }
    for (const row of rows) {
      const node = locate(row);
      locations.set(row, node);
      node.direct++;
      for (let p = node; p && p !== all; p = p.parent) p.count++;
    }
    // Skip ancestors outside the catalog. Overlapping roots share one subtree.
    const pending = [...all.children.values()];
    all.children.clear();
    for (const node of pending) {
      if (node.root || node.direct) {
        node.parent = all;
        node.name = node.path;
        all.children.set(node.path, node);
      } else {
        for (const child of node.children.values()) pending.push(child);
      }
    }

    let current = all, only = false;
    function select(node) {
      return event => {
        event.stopPropagation(); // Replacing the target would look like an outside click.
        current = node;
        only = false;
        draw().focus({ preventScroll: true });
        onChange();
      };
    }
    function draw() {
      const trail = html('nav', null, 'folder-trail');
      trail.setAttribute('aria-label', 'Folder path');
      const ancestors = [];
      for (let p = current.parent; p; p = p.parent) ancestors.push(p);
      for (const node of ancestors.reverse()) {
        const link = button(html('bdi', node.name), 'folder-ancestor', select(node));
        link.title = node.path;
        trail.append(link, icon('next'));
      }
      const here = html('bdi', current.name, 'folder-current');
      here.title = current.path;
      here.tabIndex = -1;
      here.setAttribute('aria-current', 'location');
      trail.append(here);
      browser.replaceChildren(trail);
      if (current.direct && current.children.size) {
        const check = html('input');
        check.type = 'checkbox';
        check.onchange = () => { only = check.checked; onChange(); };
        const label = html('label', check, 'tick folder-only');
        label.append('This folder only');
        browser.append(label);
      }
      const list = html('div', null, 'folder-list');
      const children = [...current.children.values()].sort((a, b) => compare(a.name, b.name));
      for (const node of children) {
        const child = button(null, 'folder-child', select(node));
        child.title = node.path;
        const count = number.format(node.count);
        child.setAttribute('aria-label', node.name + ', ' + count + (node.count === 1 ? ' video' : ' videos'));
        child.append(icon('folder'), html('bdi', node.name, 'folder-name'), html('span', count, 'folder-count'));
        if (node.children.size) child.append(icon('next'));
        list.append(child);
      }
      if (children.length > 10) {
        const find = html('input', null, 'folder-search');
        find.type = 'search';
        find.placeholder = 'Find a folder at this level';
        find.setAttribute('aria-label', find.placeholder);
        const empty = html('p', 'No matching folders', 'folder-empty');
        empty.hidden = true;
        find.oninput = () => {
          const query = find.value.trim().toLowerCase();
          let found = 0;
          children.forEach((node, i) => {
            const show = node.name.toLowerCase().includes(query);
            list.children[i].hidden = !show;
            if (show) found++;
          });
          list.hidden = !found;
          empty.hidden = !!found;
          list.scrollTop = 0;
        };
        browser.append(find, empty);
      }
      if (children.length) browser.append(list);
      else browser.append(html('p', current === all ? 'No folders in this report' :
        'No subfolders in this report', 'folder-empty'));
      return here;
    }
    draw();
    return {
      matches(row) {
        if (current === all) return true;
        let node = locations.get(row);
        if (!only) while (node && node !== current) node = node.parent;
        return node === current;
      },
      clear() { current = all; only = false; draw(); },
      get active() { return current !== all; },
      get label() { return current.path + (only ? ' (this folder only)' : ''); }
    };
  }

  const folders = createFolderFilter(rows, filter);

  // Compare the shorter edge, independent of rotation. Keep widescreen crops
  // such as 1920 × 800 in the corresponding standard video family.
  const widescreen = new Map([[1280, 720], [1920, 1080], [2048, 1080],
    [2560, 1440], [3840, 2160], [4096, 2160], [7680, 4320], [8192, 4320]]);
  const standardLines = new Set([480, 576, ...widescreen.values()]);
  function dimensions(row) {
    let { displayWidth: w, displayHeight: h } = row;
    if (!(w > 0 && h > 0)) {
      w = row.width;
      h = row.height;
      if (Math.abs(row.rotation) % 180 === 90) [w, h] = [h, w];
    }
    if (!(w > 0 && h > 0)) return { lines: null, shape: null };
    const long = Math.max(w, h), short = Math.min(w, h);
    const standard = widescreen.get(long);
    // An actual standard height wins, e.g. 2560 × 1080 is ultrawide 1080p.
    const crop = standard && short < standard && !standardLines.has(short) && long / short <= 2.6;
    const lines = crop ? standard : short;
    return { lines, shape: w === h ? 'Square' : w > h ? 'Landscape' : 'Portrait' };
  }
  const sizes = new Map(rows.map(row => [row, dimensions(row)]));
  const levels = new Set([480, 720, 1080, 2160]);
  for (const { lines } of sizes.values()) levels.add(lines);
  const resolutions = new Map();
  for (const lines of [...levels].filter(Boolean).sort((a, b) => a - b)) {
    const value = lines === 2160 ? '4K' : lines === 4320 ? '8K' : lines + 'p';
    const label = value.endsWith('K') ? value + ' (' + lines + 'p)' : value;
    resolutions.set(value, lines);
    $('resolution').add(new Option(label, value));
  }
  if (levels.has(null)) $('resolution').add(new Option('Unknown', 'unknown'));
  const fields = new Map(['source', 'status', 'format', 'codec'].map(id => [id, columns.get(id).get]));
  fields.set('orientation', row => sizes.get(row).shape);
  for (const [id, get] of fields) {
    const values = [...new Set(rows.map(get).filter(Boolean))];
    for (const value of values.sort(compare)) $(id).add(new Option(value, value));
    $(id).onchange = filter;
  }
  $('resolutionMatch').onchange = $('resolution').onchange = filter;
  $('duplicate').onchange = $('errors').onchange = filter;
  let searchTimer;
  $('search').oninput = () => {
    clearTimeout(searchTimer);
    if (limit() >= 200) searchTimer = setTimeout(filter, 120);
    else filter();
  };
  const searchIndex = new WeakMap();
  function searchText(row) {
    if (!searchIndex.has(row)) {
      const tags = [row.name, row.path, row.photoId, row.md5, row.cloud, source(row),
        row.format, row.codec, row.filesystem, row.extra, row.probe?.format?.tags,
        row.probe?.streams?.map(s => s.tags), row.notes, row.error];
      searchIndex.set(row, JSON.stringify(tags).toLowerCase());
    }
    return searchIndex.get(row);
  }
  function filter() {
    clearTimeout(searchTimer);
    searchTimer = undefined;
    const query = $('search').value.trim().toLowerCase();
    const tests = [], chips = [];
    function add(label, test, clear) {
      tests.push(test);
      const chip = button(html('bdi', label), 'chip', () => {
        clear();
        filter();
        $('filters').querySelector('summary').focus();
      });
      chip.title = 'Remove ' + label;
      chip.setAttribute('aria-label', chip.title);
      chip.append(icon('x'));
      chips.push(chip);
    }
    if (folders.active) add(folders.label, folders.matches, folders.clear);
    const resolution = $('resolution').value;
    const match = $('resolutionMatch');
    match.disabled = resolution === 'unknown';
    if (match.disabled) match.value = 'is';
    if (resolution) {
      const mode = match.value, target = resolutions.get(resolution);
      const label = mode === 'is' ? '' : match.selectedOptions[0].text + ' ';
      add(resolution === 'unknown' ? 'Unknown resolution' : label + resolution, row => {
        const { lines } = sizes.get(row);
        if (resolution === 'unknown') return lines === null;
        if (lines === null) return false;
        return mode === 'max' ? lines <= target : mode === 'min' ? lines >= target : lines === target;
      }, clearResolution);
    }
    for (const [id, get] of fields) {
      const value = $(id).value;
      if (value) add(value, row => get(row) === value, () => { $(id).value = ''; });
    }
    if ($('duplicate').checked) {
      add('Possible duplicates', row => row.duplicate, () => { $('duplicate').checked = false; });
    }
    if ($('errors').checked) {
      add('Errors and warnings', issues, () => { $('errors').checked = false; });
    }
    $('active').hidden = $('applied').hidden = !chips.length;
    $('active').textContent = chips.length;
    $('applied').replaceChildren(...chips);
    results = rows.filter(row => tests.every(test => test(row)) &&
      (!query || searchText(row).includes(query)));
    $('matches').textContent = number.format(results.length) + (results.length === 1 ? ' video' : ' videos');
    orderBy();
  }
  function clearResolution() {
    $('resolution').value = '';
    $('resolutionMatch').value = 'is';
  }
  function closeFilters() {
    $('filters').open = false;
    $('filters').querySelector('summary').focus();
  }
  function clearFilters() {
    for (const id of fields.keys()) $(id).value = '';
    folders.clear();
    clearResolution();
    $('duplicate').checked = $('errors').checked = false;
    closeFilters();
    filter();
  }
  $('filterDone').onclick = closeFilters;
  $('clear').onclick = clearFilters;
  $('reset').onclick = () => { $('search').value = ''; clearFilters(); };
  function orderBy(id = sort, reverse = descending) {
    sort = id;
    descending = reverse;
    const direction = reverse ? -1 : 1;
    $('order').value = sort;
    const directionName = reverse ? 'Descending' : 'Ascending';
    $('direction').title = directionName + ' · Reverse order';
    $('direction').setAttribute('aria-label', $('direction').title);
    $('direction').classList.toggle('reverse', reverse);
    const c = columns.get(sort);
    const keys = new Map(results.map(row => [row, keyFor(c, row)]));
    results.sort((a, b) => {
      const left = keys.get(a), right = keys.get(b);
      if (unknown(left) !== unknown(right)) return unknown(left) ? 1 : -1;
      return (!unknown(left) && direction * compare(left, right)) ||
        compare(identity(a), identity(b)) || compare(a.id, b.id);
    });
    page = 0;
    draw();
  }
  $('order').onchange = () => orderBy($('order').value, false);
  $('direction').onclick = () => orderBy(sort, !descending);
  const defaults = () => {
    const width = window.innerWidth;
    const fields = ['name', 'format', 'size', 'status'];
    if (width >= 800) fields.push('duration');
    if (width >= 960) fields.push('codec');
    if (width >= 1120) fields.push('width', 'height');
    if (width >= 1300) fields.push('created');
    if (width >= 1460) fields.push('fps');
    return new Set(fields);
  };
  let manual = false;
  visible = defaults();
  function updateChoices() {
    for (const check of $('fields').querySelectorAll('input')) {
      check.checked = visible.has(check.value);
    }
  }
  $('defaults').onclick = () => {
    manual = false;
    filenameWidth = undefined;
    grid.style.removeProperty('--filename-width');
    visible = defaults();
    updateChoices();
    draw();
  };
  window.addEventListener('resize', () => {
    if (!manual && [...visible].join() !== [...defaults()].join()) {
      visible = defaults();
      updateChoices();
      draw();
    }
    hidePeek();
  });
  let group;
  for (const c of columns.values()) {
    if (group?.label !== c.group) {
      group = html('optgroup');
      group.label = c.group;
      $('order').append(group);
      $('fields').append(html('h2', c.group));
    }
    group.append(new Option(c.name, c.id));
    if (c.id === 'preview') continue;
    const check = html('input');
    check.type = 'checkbox';
    check.value = c.id;
    check.checked = visible.has(c.id);
    check.onchange = () => {
      manual = true;
      if (check.checked) visible.add(c.id);
      else visible.delete(c.id);
      draw();
    };
    const label = html('label', check, 'tick');
    label.append(c.name);
    $('fields').append(label);
  }
  $('findField').oninput = () => {
    const query = $('findField').value.trim().toLowerCase();
    for (const child of $('fields').children) {
      child.hidden = child.tagName === 'H2' ? !!query : !child.textContent.toLowerCase().includes(query);
    }
  };
  const menus = [$('filters'), $('columns')];
  document.addEventListener('click', e => {
    for (const menu of menus) if (!menu.contains(e.target)) menu.open = false;
  });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    hidePeek();
    for (const menu of menus) {
      if (menu.open) {
        menu.open = false;
        menu.querySelector('summary').focus();
      }
    }
  });

  const imageURL = frame => 'data:image/jpeg;base64,' + frame.jpeg;
  function picture(frame) {
    const figure = html('figure');
    const image = html('img');
    image.alt = '';
    image.loading = 'lazy';
    image.src = imageURL(frame);
    figure.append(image, html('figcaption', time(frame.time)));
    return figure;
  }
  const peek = $('peek');
  let peekTimer;
  function hidePeek() {
    clearTimeout(peekTimer);
    peek.hidden = true;
    peek.replaceChildren();
  }
  function delayHide() { peekTimer = setTimeout(hidePeek, 180); }
  peek.onmouseenter = () => clearTimeout(peekTimer);
  peek.onmouseleave = delayHide;
  window.addEventListener('scroll', hidePeek, true);
  function showPeek(target, i) {
    const row = results[i];
    if (!row.frames?.length || details.open || innerWidth < 700) return;
    hidePeek();
    for (const frame of row.frames) {
      const pick = button(picture(frame), 'pick', () => show(i, frame));
      pick.tabIndex = -1;
      pick.title = 'Cue ' + time(frame.time);
      peek.append(pick);
    }
    const rect = target.getBoundingClientRect();
    peek.hidden = false;
    peek.style.left = Math.max(6, Math.min(rect.left, innerWidth - peek.offsetWidth - 10)) + 'px';
    const top = rect.bottom + peek.offsetHeight > innerHeight - 12
      ? rect.top - peek.offsetHeight - 6 : rect.bottom + 6;
    peek.style.top = Math.max(6, top) + 'px';
  }
  function preview(row, i) {
    const el = button(null, 'preview', () => show(i));
    el.setAttribute('aria-label', 'Preview ' + row.name +
      (unknown(row.duration) ? '' : ', ' + time(row.duration)));
    if (row.frames?.length) {
      const image = html('img');
      image.alt = '';
      image.loading = 'lazy';
      image.src = imageURL(row.frames[0]);
      el.append(image);
      el.onmouseenter = el.onfocus = () => showPeek(el, i);
      el.onmouseleave = el.onblur = delayHide;
    } else el.append(icon('film'));
    if (!unknown(row.duration)) el.append(html('span', time(row.duration)));
    return el;
  }
  function rowName(row, i) {
    const name = button(row.name || identity(row), 'filename', () => show(i));
    name.title = name.textContent;
    const el = html('div', name, 'name');
    const directory = row.photoId ? 'Apple Photos' : row.path?.replace(/[/\\][^/\\]*$/, '');
    if (directory) {
      const pieces = directory.split(/[/\\]/);
      const shortPath = pieces.length > 3 ? '…' + pieces.slice(-2).join(' / ') : directory;
      const folder = html('p', shortPath, 'directory');
      folder.title = identity(row);
      el.append(folder);
    }
    const flags = [];
    if (row.edited) flags.push('Edited');
    if (row.duplicate) flags.push('Possible duplicate');
    if (row.moved) flags.push('Possible move');
    if (row.notes?.length || row.error) flags.push('See notes');
    if (flags.length) el.append(html('p', flags.join(' · '), 'flags'));
    return el;
  }
  function valueNode(c, row) {
    const value = display(c, row);
    if (c.id === 'status') return html('span', value, 'status ' + status(row));
    if (c.id === 'format' && value !== '—') {
      const badge = html('span', value, 'badge');
      badge.dataset.format = value;
      return badge;
    }
    if (c.id === 'md5' && row.md5) {
      const code = html('code', row.md5);
      code.title = 'Original MD5';
      return code;
    }
    return value;
  }
  const limit = () => Number($('limit').value);
  $('before').onclick = () => { page--; draw(true); };
  $('after').onclick = () => { page++; draw(true); };
  $('limit').onchange = () => { page = 0; draw(true); };

  // The table owns this width, so sorting, paging and filtering keep it.
  const grid = $('head').closest('table');
  const minName = 130, maxName = 16384;
  let filenameWidth;

  function resizeHandle(th) {
    const handle = html('span', null, 'filename-resize');
    th.className = 'filename-heading';
    th.append(handle);
    handle.tabIndex = 0;
    handle.setAttribute('role', 'separator');
    handle.setAttribute('aria-label', 'Resize filename column');
    handle.setAttribute('aria-orientation', 'vertical');
    handle.setAttribute('aria-valuemin', minName);
    handle.setAttribute('aria-valuemax', maxName);
    handle.title = 'Drag to resize · Double-click or press End to fit all matching filenames · Home to reset';
    const padding = () => {
      const style = getComputedStyle(th);
      return parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
    };
    const current = () => filenameWidth ?? Math.max(minName, Math.round(th.offsetWidth - padding()));
    function describe() {
      handle.setAttribute('aria-valuenow', current());
      handle.setAttribute('aria-valuetext', current() + ' pixels');
    }
    function size(width) {
      if (width == null) {
        filenameWidth = undefined;
        grid.style.removeProperty('--filename-width');
        for (const cell of th.parentElement.cells) cell.style.removeProperty('min-width');
      } else {
        filenameWidth = Math.min(maxName, Math.max(minName, Math.round(width)));
        grid.style.setProperty('--filename-width', filenameWidth + 'px');
      }
      describe();
    }
    function holdNeighbors() {
      // Preserve the other columns instead of redistributing their space.
      const others = [...th.parentElement.cells].filter(cell => cell !== th);
      const widths = others.map(cell => cell.getBoundingClientRect().width);
      others.forEach((cell, i) => { cell.style.minWidth = widths[i] + 'px'; });
    }
    function fit() {
      const sample = $('rows').querySelector('.filename');
      if (!sample) return;
      const font = getComputedStyle(sample);
      const ctx = document.createElement('canvas').getContext('2d');
      ctx.font = font.fontWeight + ' ' + font.fontSize + ' ' + font.fontFamily;
      let width = minName;
      for (const row of results) {
        width = Math.max(width, ctx.measureText(row.name || identity(row)).width + 8);
      }
      holdNeighbors();
      size(Math.ceil(width));
    }
    let drag;
    handle.onpointerdown = e => {
      if (!e.isPrimary || e.button !== 0) return;
      handle.setPointerCapture(e.pointerId);
      drag = { id: e.pointerId, x: e.clientX, width: current() };
      handle.classList.add('dragging');
    };
    handle.onpointermove = e => {
      if (drag?.id !== e.pointerId) return;
      if (!drag.moved) {
        if (Math.abs(e.clientX - drag.x) < 2) return;
        // Keep the handle stationary until a real drag, including the
        // first press of a double-click on a table with spare width.
        holdNeighbors();
        drag.moved = true;
      }
      size(drag.width + e.clientX - drag.x);
    };
    handle.onlostpointercapture = () => {
      drag = null;
      handle.classList.remove('dragging');
    };
    handle.ondblclick = fit;
    handle.onkeydown = e => {
      if (e.key === 'Home') size(null);
      else if (e.key === 'End' || e.key === 'Enter') fit();
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        holdNeighbors();
        size(current() + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 64 : 16));
      } else return;
      e.preventDefault();
      e.stopPropagation();
    };
    describe();
  }

  function draw(scroll = false) {
    hidePeek();
    const active = [...columns.values()].filter(c => visible.has(c.id) || c.id === 'preview');
    const head = $('head');
    const focused = head.contains(document.activeElement) && document.activeElement.dataset.column;
    head.replaceChildren();
    for (const c of active) {
      const label = button(c.name, '', () => orderBy(c.id, c.id === sort && !descending));
      label.append(icon(c.id === sort ? 'arrow' : 'sort'));
      label.dataset.column = c.id;
      const th = html('th', label);
      th.scope = 'col';
      if (c.id === sort) th.setAttribute('aria-sort', descending ? 'descending' : 'ascending');
      if (c.id === 'md5') label.title = 'Original MD5';
      head.append(th);
      if (focused === c.id) label.focus({ preventScroll: true });
    }
    head.append(html('th', html('span', 'Actions', 'sr')));
    const start = page * limit(), end = Math.min(start + limit(), results.length);
    const body = $('rows');
    const fragment = document.createDocumentFragment();
    for (let i = start; i < end; i++) {
      const r = results[i];
      const tr = html('tr');
      tr.dataset.id = r.id;
      tr.classList.toggle('auto', !manual);
      for (const c of active) {
        const cell = html('td', null, 'field');
        if (c.id === 'preview') {
          cell.className = 'thumbnail';
          cell.append(preview(r, i));
        } else if (c.id === 'name') {
          cell.className = 'title';
          cell.append(rowName(r, i));
        } else {
          const value = html('div', valueNode(c, r), 'value');
          value.title = display(c, r, true);
          cell.append(value);
          cell.dataset.label = c.name;
          if (['status', 'format'].includes(c.id)) cell.classList.add('compact');
        }
        cell.dataset.column = c.id;
        tr.append(cell);
      }

      const open = button('Details', 'open', () => show(i));
      open.setAttribute('aria-label', 'Details for ' + (r.name || identity(r)));
      open.append(icon('next'));
      tr.append(html('td', open, 'action'));
      fragment.append(tr);
    }
    body.replaceChildren(fragment);
    const nameHeader = head.querySelector('button[data-column="name"]');
    if (nameHeader) resizeHandle(nameHeader.parentElement);
    $('empty').hidden = results.length > 0;
    $('empty').querySelector('p').textContent = rows.length
      ? 'No videos match these filters.' : 'This report contains no videos.';
    $('reset').hidden = !rows.length;
    $('before').disabled = page === 0;
    $('after').disabled = end >= results.length;
    $('count').textContent = (results.length ? (start + 1) + '–' + end + ' of ' : '') +
      results.length.toLocaleString() + (results.length === 1 ? ' video' : ' videos');
    $('count').append(html('span', ', sorted by ' + columns.get(sort).name +
      (descending ? ' descending' : ' ascending'), 'sr'));
    if (scroll) document.querySelector('.catalog').scrollIntoView({ block: 'start' });
  }

  function fact(list, label, value) {
    if (unknown(value)) return;
    list.append(html('dt', label), html('dd', value));
  }
  function renderInfo(row, movie) {
    const info = $('metadata');
    info.replaceChildren();
    const notes = [...new Set([...(row.notes || []), ...(movie.notes || []),
      row.error, movie.error].filter(Boolean))];
    if (['missing', 'unavailable'].includes(status(row))) {
      notes.unshift('Last known details. This video was ' + status(row) + ' at the last scan.');
    }
    if (row.stale && !['missing', 'unavailable'].includes(status(row))) {
      notes.unshift('Cached details and frames may be out of date.');
    }
    if (row.duplicate) notes.push('Another entry has the same original size and MD5.');
    for (const note of notes) info.append(html('p', note, 'notice'));
    const list = html('dl');
    const basic = ['name', 'path', 'photoId', 'source', 'status', 'cloud', 'moved'];
    function entry(field, data, name) {
      const c = columns.get(field);
      if (!unknown(c.get(data))) fact(list, name || c.name, display(c, data, true));
    }
    for (const field of basic) entry(field, row);
    if (row.photoId) entry('originalSize', row);
    entry('md5', row, 'Original MD5');
    entry('fileCreated', row);
    entry('modified', row);
    entry('lastSeen', row);
    info.append(list);
    const video = html('dl');
    for (const id of ['format', 'codec', 'width', 'height', 'rotation', 'fps', 'bitrate', 'duration', 'size', 'created']) {
      const c = columns.get(id);
      let text = display(c, movie, true);
      if (id === 'size' && movie.size != null) text += ' (' + movie.size.toLocaleString() + ' bytes)';
      if (id === 'duration' && movie.duration != null) text += ' (' + number.format(movie.duration) + ' s)';
      if (id === 'created' && movie.dateSource) text += ' · ' + movie.dateSource;
      fact(video, c.name, text);
      if (id === 'rotation' && movie.displayWidth && movie.displayWidth !== movie.width) {
        fact(video, 'Displayed dimensions', movie.displayWidth + ' × ' + movie.displayHeight);
      }
    }
    info.append(html('h3', row.edited ? (version === 'original' ? 'Original video' : 'Edited video') : 'Video'), video);
    const tracks = audio(movie);
    if (tracks) info.append(html('h3', 'Audio streams (' + tracks.length + ')'));
    for (const [i, track] of (tracks || []).entries()) {
      const fields = html('dl');
      fact(fields, 'Track ' + (i + 1), track.codec_long_name || track.codec_name || 'Unknown');
      fact(fields, 'Language', track.tags?.language);
      fact(fields, 'Channels', track.channels);
      fact(fields, 'Channel layout', track.channel_layout);
      if (track.sample_rate) fact(fields, 'Sample rate', track.sample_rate + ' Hz');
      if (track.bit_rate) fact(fields, 'Bitrate', metric(track.bit_rate, 'bit/s'));
      info.append(fields);
    }
    for (const [key, label] of Object.entries(groups)) {
      const data = movie[key] || (key === 'filesystem' && row[key]);
      if (!data || !Object.keys(data).length) continue;
      const group = html('details', html('summary', label));
      group.append(html('pre', JSON.stringify(data, null, 2)));
      info.append(group);
    }
    info.parentElement.scrollTop = 0;
  }

  let diagnostic;
  function stop() {
    diagnostic?.abort();
    player.onloadedmetadata = player.onerror = null;
    player.pause();
    player.removeAttribute('src');
    player.load();
    player.hidden = true;
  }
  function localURL(row) {
    if (row.photoId || !row.uri) return null;
    try {
      const url = new URL(row.uri);
      if (url.protocol === 'file:') return url.href;
    } catch { /* The metadata still works without a file URL. */ }
    return null;
  }
  function show(i, selected = null, choice = 'current') {
    if (searchTimer !== undefined) {
      const selectedRow = results[i];
      filter();
      i = results.indexOf(selectedRow);
    }
    if (i < 0 || i >= results.length) return;
    stop();
    hidePeek();
    index = i;
    version = choice;
    const row = results[index];
    const movie = version === 'current' ? row : row.original || {};
    const frames = movie.frames || [];
    const needsRefresh = !row.photoId && status(row) === 'online' && row.size == null;
    const missing = needsRefresh || ['missing', 'unavailable', 'error'].includes(status(row));
    const url = origin && !missing && origin + '/media/' +
      [report.id, row.id, version, row.revision].map(encodeURIComponent).join('/');
    const src = missing ? null : hosted ? url : localURL(row);
    const play = $('play');
    const still = $('still');
    const message = $('playError');
    const prompt = $('warning');
    const stream = $('stream');
    $('fileTitle').textContent = row.name || identity(row);
    $('fileTitle').title = $('fileTitle').textContent;
    $('position').textContent = (i + 1) + ' of ' + results.length;
    $('back').disabled = i === 0;
    $('forward').disabled = i === results.length - 1;
    if (details.open && !details.contains(document.activeElement)) $('close').focus();
    $('versions').hidden = !(row.photoId && row.edited);
    for (const which of ['original', 'current']) {
      $(which).setAttribute('aria-pressed', String(version === which));
    }
    renderInfo(row, movie);
    $('frames').replaceChildren();
    play.hidden = !src;
    function selectFrame(frame) {
      cue = frame?.time || 0;
      const poster = frame || frames[0];
      still.hidden = !poster;
      if (poster) still.src = imageURL(poster);
      else still.removeAttribute('src');
      play.querySelector('span').textContent = frame ? 'Play from ' + time(cue) : 'Play';
      for (const [n, el] of [...$('frames').children].entries()) {
        el.setAttribute('aria-pressed', String(frames[n] === frame));
      }
    }
    for (const frame of frames) {
      const pick = button(picture(frame), 'pick', () => {
        selectFrame(frame);
        if (!player.hidden) {
          still.hidden = true;
          if (player.readyState) player.currentTime = cue;
        }
      });
      pick.setAttribute('aria-label', 'Cue ' + time(frame.time));
      $('frames').append(pick);
    }
    selectFrame(selected);
    $('url').hidden = true;
    stream.hidden = !url;
    stream.replaceChildren(icon('copy'), 'Copy stream URL');
    stream.onclick = async () => {
      try {
        await navigator.clipboard.writeText(url);
        stream.textContent = 'URL copied';
        setTimeout(() => stream.replaceChildren(icon('copy'), 'Copy stream URL'), 1800);
      } catch {
        $('url').value = url;
        $('url').hidden = false;
        $('url').select();
      }
    };
    $('openServed').hidden = hosted || !reportLink || missing;
    if (reportLink) $('openServed').href = reportLink;
    const cloudWarning = !missing && (row.cloud || row.photoId || status(row) === 'online');
    prompt.hidden = !cloudWarning;
    const bytes = row.photoId ? row.originalSize || movie.size : movie.size;
    prompt.textContent = 'Playing here or in an external player may download ' +
      (bytes ? 'up to ' + size(bytes) : 'this video (size unknown)') + '.';
    message.hidden = !!src;
    message.textContent = needsRefresh ? 'Download this file on the scanning computer, then refresh the report before playback.' :
      missing ? 'Playback unavailable · ' + display(columns.get('status'), row) :
      row.photoId ? 'Play this version through the Mac’s server.' : 'No local file is available.';
    async function failed() {
      if (player.hidden) return;
      stop();
      play.hidden = false;
      selectFrame(frames.find(f => f.time === cue));
      message.hidden = false;
      message.textContent = 'The browser couldn’t play this video. Check availability or try ' +
        (url ? 'the stream URL in an external player.' : 'the file path in an external player.');
      if (!hosted) return;
      // The media element hides HTTP status. Ask only after a failed Play,
      // and ignore late answers after a retry, version change or navigation.
      diagnostic = new AbortController();
      const { signal } = diagnostic;
      try {
        const response = await fetch(url, { method: 'HEAD', signal, redirect: 'error' });
        if (signal.aborted) return;
        if (response.status === 409 || response.status === 404) {
          message.textContent = response.status === 409
            ? 'This video or its link changed. Reopen the latest report or refresh the scan.'
            : 'This movie or report is no longer available. Check the source and reopen the report.';
          stream.hidden = $('url').hidden = prompt.hidden = true;
        } else if (response.status === 503) {
          message.textContent = 'The server cannot access this movie right now. Check the source and try again.';
        }
      } catch { /* Keep the local fallback if the server is offline. */ }
    }
    play.onclick = () => {
      diagnostic?.abort();
      stream.hidden = !url;
      prompt.hidden = !cloudWarning;
      message.hidden = play.hidden = still.hidden = true;
      player.hidden = false;
      player.onloadedmetadata = () => {
        if (cue > 0) player.currentTime = cue;
      };
      player.onerror = failed;
      player.src = src;
      player.play().catch(error => {
        if (error.name !== 'AbortError' && player.src === src) failed();
      });
    };
    if (!details.open) details.showModal();
  }
  $('forward').onclick = () => show(index + 1);
  $('back').onclick = () => show(index - 1);
  $('close').onclick = () => details.close();
  $('current').onclick = () => show(index);
  $('original').onclick = () => show(index, null, 'original');
  details.onkeydown = e => {
    if (e.target === player || e.target.tagName === 'INPUT' || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      show(index + (e.key === 'ArrowRight' ? 1 : -1));
    }
  };
  details.onclose = () => {
    stop();
    hidePeek();
    const targetPage = Math.floor(index / limit());
    if (page !== targetPage) {
      page = targetPage;
      draw();
    }
    const target = $('rows').children[index % limit()]?.querySelector('.open');
    target?.focus();
  };
  $('origins').querySelector('button').onclick = () => $('origins').close();
  $('sources').onclick = () => $('origins').showModal();
  for (const root of report.roots || []) $('paths').append(html('p', root));
  if (report.issues?.length) {
    $('sources').classList.add('warn');
    $('sources').querySelector('span').textContent = 'Sources (' + report.issues.length + ' issues)';
    $('paths').append(html('h3', 'Scan issues'));
    for (const warning of report.issues) $('paths').append(html('p', warning));
  }
  const scanTime = new Date(report.generated);
  $('generated').textContent = 'Availability as of ' + (Number.isNaN(+scanTime)
    ? report.generated : scanTime.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }));
  $('generated').title = report.generated;
  function total(symbol, value, hint) {
    const item = html('span', icon(symbol));
    item.append(value);
    item.title = hint;
    $('totals').append(item);
  }
  total('film', rows.length.toLocaleString() + (rows.length === 1 ? ' video' : ' videos'), 'All entries');
  const knownSizes = rows.filter(r => r.size != null);
  const knownTimes = rows.filter(r => r.duration != null);
  if (knownSizes.length) total('disc', size(knownSizes.reduce((n, r) => n + r.size, 0)), 'Sum of known sizes');
  if (knownTimes.length) total('clock', time(knownTimes.reduce((n, r) => n + r.duration, 0)), 'Sum of known durations');
  filter();
})();
