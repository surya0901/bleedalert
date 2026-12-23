// The worklist. reader.js does the reading, this draws the head and keeps the line in order.
import * as THREE from './vendor/three.module.min.js';

const LABELS = ['any', 'epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural'];
const URGENT = 0.65, UNSURE = 0.35; // same thresholds as app.py
const SLICES = 16;
/** What was drawn into each made up head. The model is not told. */
const HEADS = [
  { kind: 'subdural', drawn: 'blood under the skull', seed: 1 },
  { kind: 'intraparenchymal', drawn: 'a clot in the brain', seed: 8 },
  { kind: 'normal', drawn: 'nothing wrong', seed: 22 },
  { kind: 'intraventricular', drawn: 'blood in the ventricles', seed: 15 },
];
const WHERE = { epidural: 'outside the lining', intraparenchymal: 'inside the brain', intraventricular: 'in the ventricles', subarachnoid: 'on the surface', subdural: 'under the lining' };

const $ = (id) => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const triage = (p) => (p >= URGENT ? 'URGENT' : p >= UNSURE ? 'REVIEW' : 'ROUTINE');
const SAY = { URGENT: 'Urgent', REVIEW: 'Review', ROUTINE: 'Routine' };
const pct = (p) => `${(p * 100).toFixed(p >= 0.9995 || p < 0.0005 ? 0 : 1)}%`;
const mix = (a, b, t) => a + (b - a) * t;
const ease = (t) => t * t * (3 - 2 * t);

const studies = new Map();
let current = null; // the study on screen
let open = null; // the slice pulled out of it
let touched = false;

/* ── The head ── */

const canvas = $('stack');
let renderer = null;
try {
  renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
} catch {
  // No WebGL in this browser. The open slice is drawn flat instead.
}
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 50);
const head = new THREE.Group();
scene.add(head);
const sheet = new THREE.PlaneGeometry(2, 2).rotateX(-Math.PI / 2);

function paint(image, heat) {
  // The scan, with everything outside the skull see through. With `heat`, where the model looked, on its own.
  const out = new Uint8Array(256 * 256 * 4);
  for (let i = 0; i < 65536; i++) {
    const [r, g, b] = [image[i * 3], image[i * 3 + 1], image[i * 3 + 2]];
    if (heat) {
      const x = ((i % 256) + 0.5) / 32 - 0.5, y = (Math.floor(i / 256) + 0.5) / 32 - 0.5;
      const v = r + g + b > 24 ? bilinear(heat, x, y) : 0;
      out.set([255, mix(70, 214, v * v), mix(30, 130, v ** 3), 255 * 0.86 * v], i * 4);
    } else out.set([r, g, b, Math.min(255, (r + g + b) * 9)], i * 4);
  }
  const t = new THREE.DataTexture(out, 256, 256);
  t.colorSpace = THREE.SRGBColorSpace;
  t.minFilter = t.magFilter = THREE.LinearFilter;
  t.flipY = false;
  t.needsUpdate = true;
  return t;
}
function bilinear(m, x, y) {
  x = Math.min(Math.max(x, 0), 7); y = Math.min(Math.max(y, 0), 7);
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, 7), y1 = Math.min(y0 + 1, 7), fx = x - x0, fy = y - y0;
  return (m[y0 * 8 + x0] * (1 - fx) + m[y0 * 8 + x1] * fx) * (1 - fy) + (m[y1 * 8 + x0] * (1 - fx) + m[y1 * 8 + x1] * fx) * fy;
}
function addSlice(study, s) {
  if (!renderer) {
    // Two flat pictures, the slice and where the model looked, for drawFlat.
    s.flat = [paint(s.image), paint(s.image, s.heat)].map(({ image }) => {
      const c = document.createElement('canvas');
      c.width = image.width; c.height = image.height;
      c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(image.data), image.width), 0, 0);
      return c;
    });
    return;
  }
  const look = (map, extra) => new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false, side: THREE.DoubleSide, ...extra });
  s.mesh = new THREE.Mesh(sheet, look(paint(s.image)));
  s.glow = new THREE.Mesh(sheet, look(paint(s.image, s.heat), { blending: THREE.AdditiveBlending, opacity: 0 }));
  s.glow.position.y = 0.004;
  s.mesh.add(s.glow);
  s.mesh.renderOrder = s.place;
  s.glow.renderOrder = s.place + 0.5;
  s.born = clock;
  s.show = 0;
  if (study === current) head.add(s.mesh);
}

let clock = 0, turn = 0.5, spread = 0, drag = null;
const look = { x: 0, y: 0, wx: 0, wy: 0 };
canvas.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, turn }; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', (e) => {
  if (drag) turn = drag.turn - (e.clientX - drag.x) / 160;
  look.wx = (e.clientX / innerWidth) * 2 - 1; look.wy = (e.clientY / innerHeight) * 2 - 1;
});
canvas.addEventListener('pointerup', () => { drag = null; });

function draw(dt) {
  clock += dt;
  if (!drag) turn += dt * 0.16;
  const near = calm ? 1 : 1 - Math.exp(-dt * 5);
  look.x += (look.wx - look.x) * near; look.y += (look.wy - look.y) * near;
  spread += ((open ? 1 : 0) - spread) * (calm ? 1 : 1 - Math.exp(-dt * 3.4));
  const s = ease(Math.min(1, Math.max(0, spread)));
  const all = current?.slices ?? [];
  const many = Math.max(...all.map((x) => x.place + 1), SLICES);
  const gap = 2.05 / many;
  const pulse = 0.62 + 0.38 * Math.sin(clock * 2.4);
  for (const x of all) {
    if (!x.mesh) continue;
    const mine = x === open, above = open && x.place > open.place;
    const fresh = Math.exp(-(clock - x.born) * 2.2);
    let y = (x.place - (many - 1) / 2) * gap;
    if (open) y = mix(y, mine ? 0.06 : above ? y + 1.5 + (x.place - open.place) * 0.12 : (x.place - open.place) * gap * 0.62 - 0.1, s);
    x.y ??= y + 0.5;
    x.y += (y - x.y) * (calm ? 1 : 1 - Math.exp(-dt * 9));
    x.mesh.position.y = x.y;
    x.mesh.scale.setScalar(mix(1, mine ? 1.12 : 1, s));
    x.show += ((mine ? 1 : above ? 0 : open ? 0.32 : 0.6 + 0.4 * fresh) - x.show) * (calm ? 1 : 1 - Math.exp(-dt * 6));
    x.mesh.material.opacity = x.show;
    x.mesh.visible = x.show > 0.01;
    x.glow.material.opacity = mine ? s * pulse : fresh * 0.5 * x.scores[0];
  }
  if (!renderer) return drawFlat(open ?? all.at(-1));
  const aspect = canvas.width / canvas.height;
  camera.aspect = aspect;
  const far = (aspect < 1 ? 5.2 / Math.max(0.62, aspect) : 6.3) - s * 0.5;
  const up = mix(0.42, 0.98, s) + look.y * 0.12, round = turn * (1 - s * 0.0) + look.x * 0.3;
  camera.position.set(Math.sin(round) * Math.cos(up) * far, Math.sin(up) * far, Math.cos(round) * Math.cos(up) * far);
  camera.lookAt(0, 0, 0);
  camera.setViewOffset(canvas.width, canvas.height, aspect < 1 ? canvas.width * 0.05 : 0, canvas.height * (aspect < 1 ? 0.075 * s : 0.02), canvas.width, canvas.height);
  renderer.render(scene, camera);
}
function drawFlat(slice) {
  const pen = canvas.getContext('2d');
  if (!pen) return;
  const [w, h] = [canvas.width, canvas.height];
  pen.clearRect(0, 0, w, h);
  if (!slice?.flat) return;
  const side = Math.min(w * 0.68, h * 0.62);
  for (const [i, picture] of slice.flat.entries()) {
    pen.globalAlpha = i && slice !== open ? 0 : 1;
    pen.drawImage(picture, (w - side) / 2, h * 0.45 - side / 2, side, side);
  }
  pen.globalAlpha = 1;
}
function size() {
  const { clientWidth: w, clientHeight: h } = $('room');
  if (!renderer) {
    canvas.width = w * Math.min(devicePixelRatio, 2);
    canvas.height = h * Math.min(devicePixelRatio, 2);
  }
  if (renderer) {
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setSize(w, h, false);
  }
  draw(0);
}
addEventListener('resize', size);
let before = performance.now(), seen = true;
new IntersectionObserver(([e]) => { seen = e.isIntersecting; }).observe($('room'));
requestAnimationFrame(function loop(time) {
  if (seen) draw(Math.min(0.05, Math.max(0, (time - before) / 1000)));
  before = time;
  requestAnimationFrame(loop);
});

/* ── The worklist ── */

const worst = (s) => s.slices.reduce((a, b) => (b.scores[0] > a.scores[0] ? b : a), s.slices[0]);
const kindOf = (s) => LABELS.slice(1).reduce((a, b) => (s.scores[LABELS.indexOf(b)] > s.scores[LABELS.indexOf(a)] ? b : a));

function show(study, slice) {
  if (current !== study) {
    head.clear();
    for (const s of study.slices) if (s.mesh) { s.y = undefined; head.add(s.mesh); }
    spread = 0;
  }
  current = study;
  open = slice ?? (study.done ? worst(study) : null);
  render();
}

function render() {
  const s = current;
  if (!s) return;
  const n = s.slices.length;
  const top = n ? worst(s) : null;
  const status = s.done ? triage(top.scores[0]) : '';
  document.body.className = status;
  if (!s.done) {
    $('call').textContent = n ? `Slice ${n}` : 'Reading';
    $('why').textContent = n ? `of ${s.total}, ${pct(s.slices.at(-1).scores[0])} likely a bleed` : 'the first slice';
  } else {
    const at = open ?? top;
    $('call').textContent = SAY[status];
    $('why').textContent = at === top
      ? `${pct(top.scores[0])} likely a bleed${status === 'ROUTINE' ? '' : `, ${WHERE[kindOf(top)]}`}${s.head?.kind === 'normal' && status !== 'ROUTINE' ? '. A false alarm, this one is clean' : ''}`
      : `this slice, ${pct(at.scores[0])}`;
  }
  $('aloud').hidden = $('reviewed').hidden = !s.done;

  const bars = $('slices');
  const many = Math.max(s.total, n);
  if (bars.children.length !== many || bars.study !== s) {
    bars.study = s;
    bars.replaceChildren(...Array.from({ length: many }, (_, i) => {
      const b = document.createElement('button');
      b.append(document.createElement('i'));
      b.onclick = () => { touched = true; const x = s.slices.find((q) => q.place === many - 1 - i); if (x && s.done) show(s, x); };
      return b;
    }));
  }
  for (const x of s.slices) {
    const b = bars.children[many - 1 - x.place];
    b.firstChild.style.setProperty('--p', x.scores[0]);
    b.classList.toggle('hot', x.scores[0] >= URGENT);
    b.setAttribute('aria-pressed', x === open);
    b.ariaLabel = `${x.name}, ${pct(x.scores[0])}`;
  }

  const waiting = [...studies.values()].filter((x) => x.done && !x.reviewed).sort((a, b) => worst(b).scores[0] - worst(a).scores[0]);
  $('queue').replaceChildren(...waiting.map((x) => {
    x.chip ??= (() => {
      const b = document.createElement('button');
      const c = document.createElement('canvas');
      c.width = c.height = 128;
      const pen = c.getContext('2d'), full = document.createElement('canvas');
      full.width = full.height = 256;
      const w = worst(x), data = new ImageData(256, 256);
      for (let i = 0; i < 65536; i++) data.data.set([w.image[i * 3], w.image[i * 3 + 1], w.image[i * 3 + 2], Math.min(255, (w.image[i * 3] + w.image[i * 3 + 1] + w.image[i * 3 + 2]) * 9)], i * 4);
      full.getContext('2d').putImageData(data, 0, 0);
      pen.drawImage(full, 18, 18, 220, 220, 0, 0, 128, 128);
      const words = document.createElement('span');
      words.innerHTML = `<b>${pct(w.scores[0])}</b><span></span>`;
      words.lastChild.textContent = x.head ? `drawn with ${x.head.drawn}` : x.name;
      b.append(c, words);
      b.onclick = () => { touched = true; show(x); };
      return b;
    })();
    x.chip.setAttribute('aria-pressed', x === s);
    return x.chip;
  }));
}

/* ── Reading ── */

const reader = new Worker('reader.js');
function studyFor(id, extra) {
  if (!studies.has(id)) studies.set(id, { id, slices: [], done: false, total: SLICES, ...extra });
  return studies.get(id);
}
let next = 0;
function readHead() {
  if (next >= HEADS.length) return;
  const h = HEADS[next];
  const study = studyFor(`head ${++next}`, { head: h });
  if (!touched) show(study);
  reader.postMessage({ type: 'head', study: study.id, kind: h.kind, seed: h.seed, slices: SLICES });
}
reader.onmessage = ({ data }) => {
  if (data.type === 'ready') readHead();
  if (data.type === 'failed') { $('call').textContent = 'No model'; $('why').textContent = `It could not be loaded here: ${data.message}`; }
  if (data.type === 'unreadable') { $('note').textContent = `${data.name} could not be read. ${data.message}`; }
  if (data.type === 'slice') {
    const study = studyFor(data.study, { name: data.name, total: Math.max(1, files) });
    const s = { place: data.place, name: data.name, scores: data.scores, image: data.image, heat: data.heat };
    study.slices.push(s);
    addSlice(study, s);
    if (data.own && current !== study) show(study);
    else if (study === current) render();
  }
  if (data.type === 'done') {
    const study = studies.get(data.study);
    study.done = true;
    if (study === current) show(study);
    else render();
    // Leave the answer up for a while, then read the next head.
    if (study.head) setTimeout(readHead, calm ? 0 : 4200);
  }
};

let files = 0;
async function add(list) {
  const mine = [...list];
  files = mine.length;
  touched = true;
  for (const [i, f] of mine.entries()) reader.postMessage({ type: 'file', buffer: await f.arrayBuffer(), name: f.name, place: mine.length - 1 - i, last: i === mine.length - 1 });
}
$('file').onchange = (e) => add(e.target.files);
const room = $('room');
room.ondragover = (e) => { e.preventDefault(); room.classList.add('over'); };
room.ondragleave = () => room.classList.remove('over');
room.ondrop = (e) => { e.preventDefault(); room.classList.remove('over'); add(e.dataTransfer.files); };

$('reviewed').onclick = () => {
  current.reviewed = true;
  const rest = [...studies.values()].filter((x) => x.done && !x.reviewed).sort((a, b) => worst(b).scores[0] - worst(a).scores[0]);
  if (rest[0]) show(rest[0]);
  else { render(); $('call').textContent = 'All read'; $('why').textContent = 'nothing left in the line'; }
};
$('aloud').onclick = () => {
  const w = worst(current), status = triage(w.scores[0]);
  const text = `${SAY[status]}. The model gives a ${Math.round(w.scores[0] * 100)} percent chance of a bleed${status === 'ROUTINE' ? '' : `, most like ${kindOf(w)}`}. A doctor must review the images.`;
  if ('speechSynthesis' in window) speechSynthesis.speak(new SpeechSynthesisUtterance(text));
};

/* ── Queueing simulation, ported from simulate.py (same algorithm and defaults) ── */
function rng(seed) { // mulberry32
  return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function simulate(perDay = 120, bleedRate = 0.1, readMin = 8, sens = 0.9, spec = 0.85, days = 200) {
  const r = rng(0), waits = { fifo: [], triage: [] };
  for (let d = 0; d < days; d++) {
    const scans = Array.from({ length: perDay }, () => r() * 1440).sort((a, b) => a - b).map((t) => {
      const bleed = r() < bleedRate; return [t, bleed, r() < (bleed ? sens : 1 - spec)];
    });
    for (const mode of ['fifo', 'triage']) {
      let clock = 0, i = 0; const q = [];
      while (i < scans.length || q.length) {
        if (!q.length && i < scans.length && scans[i][0] > clock) clock = scans[i][0];
        while (i < scans.length && scans[i][0] <= clock) {
          const [t, bleed, flagged] = scans[i++]; q.push([mode === 'triage' && flagged ? 0 : 1, t, bleed]);
        }
        q.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
        const [, t, bleed] = q.shift();
        if (bleed) waits[mode].push(clock - t);
        clock += -Math.log(1 - r()) * readMin;
      }
    }
  }
  const avg = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  return { fifo: avg(waits.fifo), triage: avg(waits.triage) };
}
function sim() {
  const n = +$('load').value; $('loadv').textContent = n;
  const r = simulate(n);
  $('simout').innerHTML = `A patient with a bleed waits <b>${r.fifo.toFixed(1)} minutes</b> in the order scans arrive, and <b>${r.triage.toFixed(1)} minutes</b> when the model sorts the line.`;
}
$('load').oninput = sim;
setTimeout(sim, 300);
size();
