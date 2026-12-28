const $ = (id) => document.getElementById(id);
const REPO = 'https://github.com/doooooodlesssss/Spectral-Dual-Attention-Captioning';
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const link = (href, text) => el('a', { href, textContent: text });
const get = async (file) => { const r = await fetch(file); if (!r.ok) throw new Error(file); return r.json(); };
const calm = matchMedia('(prefers-reduced-motion: reduce)');

// ---- the pad: each tile is the real DCT pattern for that pair of frequencies ----
const tiles = [];
function buildPad() {
  const style = getComputedStyle(document.documentElement);
  const c = el('canvas', { width: 10, height: 10 }), g = c.getContext('2d', { willReadFrequently: true });
  const rgb = (name) => { g.fillStyle = style.getPropertyValue(name); g.fillRect(0, 0, 1, 1); return g.getImageData(0, 0, 1, 1).data; };
  const low = rgb('--color-stage-2'), high = rgb('--color-gold');
  const wave = (k, i) => Math.cos(Math.PI * (2 * i + 1) * k / 20);
  for (let v = 0; v < 10; v++) for (let u = 0; u < 10; u++) {
    const image = g.createImageData(10, 10);
    for (let y = 0; y < 10; y++) for (let x = 0; x < 10; x++) {
      const t = (wave(v, y) * wave(u, x) + 1) / 2, at = (y * 10 + x) * 4;
      for (let n = 0; n < 3; n++) image.data[at + n] = low[n] + (high[n] - low[n]) * t;
      image.data[at + 3] = 255;
    }
    g.putImageData(image, 0, 0);
    const tile = el('i');
    tile.style.backgroundImage = `url(${c.toDataURL()})`;
    tile.ring = Math.max(u, v);
    tiles.push(tile);
  }
  $('pad').append(...tiles);
}
function drawPad(before) {
  for (const t of tiles) {
    // the change spreads outward, one ring after another
    t.style.transitionDelay = calm.matches ? '0ms' : `${Math.min(Math.abs(t.ring - before + 0.5) | 0, 6) * 25}ms`;
    t.classList.toggle('kept', t.ring < now.keep);
  }
}

// ---- demonstration ----
let demo, timer, frame, shown = Array(100).fill(1);
const now = { photo: 0, keep: 10, word: null };
const setting = () => demo.photos[now.photo].settings[now.keep - 1];

function weights() {
  const { looks } = setting(), sum = Array(100).fill(0);
  for (const row of now.word === null ? looks : [looks[now.word]]) for (let i = 0; i < 100; i++) sum[i] += parseInt(row[i], 36);
  const top = Math.max(...sum, 1);
  return looks.length ? sum.map((x) => x / top) : sum.fill(1);
}
function paint() {
  const pixels = new ImageData(10, 10);
  shown.forEach((w, i) => { pixels.data[i * 4 + 3] = Math.round((1 - w) * 215); });
  $('veil').getContext('2d').putImageData(pixels, 0, 0);
}
function drawVeil() {
  $('veil').hidden = !$('show').checked;
  cancelAnimationFrame(frame);
  const from = shown, to = weights(), began = performance.now();
  if (calm.matches) { shown = to; return paint(); }
  const tick = (t) => {
    const p = Math.min(1, Math.max(0, (t - began) / 220)), e = 1 - (1 - p) ** 3;
    shown = to.map((x, i) => from[i] + (x - from[i]) * e);
    paint();
    if (p < 1) frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
}
function fitVeil() {
  $('veil').style.width = $('photo').clientWidth + 'px';
  $('veil').style.height = $('photo').clientHeight + 'px';
}

function choose(word) {
  now.word = word;
  [...$('caption').children].forEach((b, i) => {
    b.setAttribute('aria-pressed', String(i === word));
    b.classList.toggle('ahead', word !== null && i > word);
  });
  drawVeil();
}
function stop() {
  clearInterval(timer); timer = null;
  $('caption').classList.remove('playing');
  $('play').textContent = 'Play the caption';
}
function play() {
  if (timer) { stop(); return choose(null); }
  if (!setting().words.length) return;
  $('show').checked = true;
  $('caption').classList.add('playing');
  $('play').textContent = 'Stop';
  let i = 0;
  choose(0);
  timer = setInterval(() => { if (++i < setting().words.length) choose(i); else { stop(); choose(null); } }, 550);
}

function drawSetting(before = 0) {
  stop();
  const k = now.keep;
  $('caption').replaceChildren(...setting().words.flatMap((w, i) => [el('button', { type: 'button', textContent: w,
    onclick: () => { stop(); choose(now.word === i ? null : i); } }), ' ']));
  $('detail').value = k;
  $('detail').setAttribute('aria-valuetext', `${k} of 10`);
  $('detail-out').textContent = `${k} of 10`;
  $('detail-help').textContent = k === 10 ? 'All 100 patterns are retained.'
    : k === 1 ? 'Only 1 of 100 patterns is retained.' : `${k * k} of 100 patterns are retained.`;
  for (const { firstChild: b } of $('ten').children) b.setAttribute('aria-current', String(k >= b.from && k <= b.to));
  drawPad(before);
  choose(null);
}
function setKeep(k) {
  if (k === now.keep) return;
  const before = now.keep;
  now.keep = k;
  drawSetting(before);
}
function drawPhoto() {
  const p = demo.photos[now.photo], img = $('photo');
  img.width = p.width; img.height = p.height;
  img.src = `photos/${p.id}.jpg`;
  img.alt = p.people_wrote;
  $('human').textContent = `For comparison, a person wrote: “${p.people_wrote.trim()}”`;
  $('credit').replaceChildren('Photograph by ', link(p.page, `${p.author} on Flickr`), ', ',
    link('https://creativecommons.org/licenses/by/2.0/', 'CC BY 2.0'));
  // settings in a row that give the same caption share one line
  const groups = [];
  p.settings.forEach((s, i) => {
    const text = s.words.join(' '), last = groups[groups.length - 1];
    if (last && last.text === text) last.to = i + 1; else groups.push({ text, from: i + 1, to: i + 1 });
  });
  $('ten').replaceChildren(...groups.map((g) => el('li', {}, el('button', { type: 'button', from: g.from, to: g.to,
    onclick: () => { setKeep(g.from); remember(); } },
  el('b', { textContent: g.from === g.to ? `${g.from}` : `${g.from} to ${g.to}` }), el('span', { textContent: g.text })))));
}
const remember = () => history.replaceState(null, '', `?photo=${demo.photos[now.photo].id}&detail=${now.keep}${location.hash}`);

function startDemo(data) {
  demo = data;
  const q = new URLSearchParams(location.search), keep = Number(q.get('detail'));
  now.photo = Math.max(0, demo.photos.findIndex((p) => String(p.id) === q.get('photo')));
  if (Number.isInteger(keep) && keep >= 1 && keep <= 10) now.keep = keep;
  $('photos').append(...demo.photos.map((p, i) => {
    const input = el('input', { type: 'radio', name: 'photo', checked: i === now.photo,
      onchange: () => { now.photo = i; drawPhoto(); drawSetting(now.keep); remember(); } });
    input.setAttribute('aria-label', p.people_wrote);
    return el('label', {}, input, el('img', { src: `photos/small/${p.id}.jpg`, alt: '', width: 160, height: 160 }));
  }));
  $('detail').oninput = (e) => setKeep(Number(e.target.value));
  $('detail').onchange = remember;
  const pad = $('pad');
  const point = (e) => {
    const r = pad.getBoundingClientRect(), cell = (a, b, size) => Math.floor((a - b) / size * 10);
    setKeep(Math.min(10, Math.max(1, 1 + Math.max(cell(e.clientX, r.left, r.width), cell(e.clientY, r.top, r.height)))));
  };
  pad.onpointerdown = (e) => { pad.setPointerCapture(e.pointerId); point(e); };
  pad.onpointermove = (e) => { if (pad.hasPointerCapture(e.pointerId)) point(e); };
  pad.onpointerup = remember;
  $('show').onchange = drawVeil;
  $('play').onclick = play;
  for (const id of ['detail', 'show', 'play']) $(id).disabled = false;
  $('photo').onload = fitVeil;
  new ResizeObserver(fitVeil).observe($('photo'));
  drawPhoto(); drawSetting(); fitVeil();
}

// ---- results: every number comes from results.json and followup.json, copies of the files in results/ ----
const NAMES = { plain: 'Plain', fft: 'FFT', full: 'FFT and DCT', keep3: '3 of 10 kept', keep5: '5 of 10 kept', keep7: '7 of 10 kept', keep10: 'All 10 kept' };
const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
const spread = (x) => Math.sqrt(x.reduce((a, b) => a + (b - mean(x)) ** 2, 0) / (x.length - 1));
const signed = (x) => { const n = Math.abs(100 * x).toFixed(1); return n === '0.0' ? n : (x < 0 ? '−' : '+') + n; };

function plot(rows) {
  const all = rows.flatMap((c) => [c.low, c.high, ...c.seeds, 0]), pad = (Math.max(...all) - Math.min(...all)) * 0.08 || 1;
  const from = Math.min(...all) - pad, size = Math.max(...all) + pad - from;
  const at = (x) => (100 * (x - from) / size) + '%';
  const mark = (className, left, width) => { const e = el('span', { className }); e.style.left = left; if (width) e.style.width = width; return e; };
  return el('div', { className: 'plot' }, ...rows.map((c) => {
    const track = el('div', { className: 'track' }, mark('zero', at(0)), mark('range', at(c.low), (100 * (c.high - c.low) / size) + '%'),
      mark('dot', at(c.change)), ...c.seeds.map((s) => mark('seed', at(s))));
    track.setAttribute('aria-hidden', 'true');
    return el('div', { className: 'row' }, el('b', { textContent: `${NAMES[c.new]} against ${NAMES[c.old].replace("All 10 kept", "all 10")}` }), track,
      el('span', {}, el('strong', { textContent: c.verdict[0].toUpperCase() + c.verdict.slice(1) }), el('br'),
        `${signed(c.change)}, range ${signed(c.low)} to ${signed(c.high)}`));
  }), el('p', { className: 'key', textContent: 'Large dot: average change in CIDEr. Bar: 95% range. Small circles: the three separate runs. Dashed line: no change.' }));
}
function scoreTable(r, name) {
  const versions = Object.keys(r.scores), metrics = Object.keys(r.scores[versions[0]]);
  const t = el('table', {}, el('thead', {}, el('tr', {}, ...['Version', ...metrics].map((h) => el('th', { scope: 'col', textContent: h })))),
    el('tbody', {}, ...versions.map((v) => el('tr', {}, el('th', { scope: 'row', textContent: NAMES[v] }), ...metrics.map((m) => {
      const x = r.scores[v][m];
      return el('td', {}, (100 * mean(x)).toFixed(1), el('span', { className: 'spread', textContent: ` ± ${(100 * spread(x)).toFixed(1)}` }));
    })))));
  const box = el('div', { className: 'wide', tabIndex: 0 }, t);
  box.setAttribute('role', 'region');
  box.setAttribute('aria-label', name);
  return box;
}
function startResults([r, more]) {
  $('tables').replaceChildren(
    el('p', { textContent: `The study trained three versions of the same captioner three times each and scored every run on ${r.images.toLocaleString('en')} photographs. One version is plain, one adds an FFT layer, and one adds DCT fusion as well.` }),
    plot(r.comparisons),
    el('h3', { textContent: 'All scores' }),
    el('p', { textContent: 'Scores are multiplied by 100. Each is the mean of three runs, ± their standard deviation.' }),
    scoreTable(r, 'Scores for each version'),
    el('h3', { textContent: 'Why the DCT step made captions worse' }),
    el('p', { textContent: 'The DCT version changes two things: it combines the features as patterns, and it discards the finer ones. A follow-up study trained it again with 5, 7 and all 10 patterns kept in each direction. Keeping everything did not recover the loss, so the cause is the way the features are combined and not the missing detail.' }),
    plot(more.comparisons),
    scoreTable(more, 'Scores for each amount of detail kept'),
    el('p', { textContent: 'The follow-up was planned after the first scores were known and uses the same photographs. Its comparisons were fixed before its own runs were scored.' }),
    el('p', {}, 'A version is described as better or worse only if the entire range lies on one side of zero and all three runs agree. The ',
      link(`${REPO}/tree/main/results`, 'saved runs'), ', the ', link(`${REPO}/actions/runs/52139244433`, 'job for the main study'), ' and the ', link(`${REPO}/actions/runs/52299716664`, 'job for the follow-up'), ' are public.'));
}

buildPad();
get('demo.json').then(startDemo).catch((e) => { console.error(e); $('credit').textContent = 'The demonstration could not be loaded. Please check your connection and reload the page.'; });
Promise.all([get('results.json'), get('followup.json')]).then(startResults).catch((e) => {
  console.error(e);
  $('tables').replaceChildren(el('p', {}, 'The results could not be loaded. They are also available in ', link(`${REPO}/blob/main/results/RESULTS.md`, 'RESULTS.md'), '.'));
});
