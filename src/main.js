// 3D Brain Tumor Segmentation. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { mistakes, overlap, volume } from './network.js';
import { blur, surface } from './surface.js';
const $ = (id) => document.getElementById(id),
  D = [80, 80, 52],
  N = 80 * 80 * 52,
  TYPES = ['FLAIR', 'T1', 'T1 with contrast', 'T2'],
  PARTS = [
    ['Swelling', '#f3c552', [1]],
    ['Inactive core', '#58bfe0', [2]],
    ['Active edge', '#ff6f5b', [3]],
    ['All together', null, [1, 2, 3]],
  ],
  /** What `mistakes` returns, in the same order: agreed, missed, marked wrongly. */
  WRONG = [
    ['Both marked it', '#7fd1a0'],
    ['Missed by the network', '#ff6f5b'],
    ['Marked by mistake', '#f3c552'],
  ],
  rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)),
  /** The colours of the three kinds of point in what is shown now. */
  colours = () => (shown === 'diff' ? WRONG : PARTS).slice(0, 3).map(([, colour]) => colour),
  WHO = ['Typical patient', 'Easier patient', 'Harder patient', 'Worst result'];
let info,
  now = null,
  shown = 'net',
  type = 0,
  cut = [40, 40, 26],
  job = 0,
  scene,
  cam,
  gl,
  ctl,
  brain,
  blobs = [],
  asked = false;
const cache = new Map(),
  at = (x, y, z) => (x * 80 + y) * 52 + z,
  get = async (f) => {
    const r = await fetch(new URL('../' + f, import.meta.url));
    if (!r.ok) throw new Error('Could not load ' + f);
    return new Uint8Array(await r.arrayBuffer());
  };
function setup() {
  gl = new THREE.WebGLRenderer({ canvas: $('brain'), antialias: true, alpha: true });
  gl.setPixelRatio(Math.min(2, devicePixelRatio));
  scene = new THREE.Scene();
  cam = new THREE.PerspectiveCamera(32, 1, 1, 1000);
  cam.position.set(74, 37, 105);
  ctl = new OrbitControls(cam, $('brain'));
  ctl.enableDamping = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  ctl.enablePan = false;
  ctl.minDistance = 60;
  ctl.maxDistance = 320;
  ctl.addEventListener('change', draw);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a82c0, 2.4));
  const l = new THREE.DirectionalLight(0xffffff, 2.4);
  l.position.set(60, 90, 80);
  scene.add(l);
  const r = new THREE.DirectionalLight(0xb8a8ff, 2);
  r.position.set(-80, 20, -90);
  scene.add(r);
  new ResizeObserver(() => {
    const w = $('stage').clientWidth,
      h = $('stage').clientHeight;
    gl.setSize(w, h, false);
    cam.aspect = w / h;
    cam.fov = w < h * 1.05 ? 38 : 32;
    cam.updateProjectionMatrix();
    draw();
  }).observe($('stage'));
}
function draw() {
  if (asked || !gl) return;
  asked = true;
  requestAnimationFrame(() => {
    asked = false;
    ctl.update();
    gl.render(scene, cam);
  });
}
/** Scan axes run right, front, up. The 3D view uses left, up, front, so the face looks at you. */
function mesh(vol, level, material) {
  const { points: p, triangles } = surface(vol, D, level),
    q = new Float32Array(p.length);
  for (let i = 0; i < p.length; i += 3) {
    q[i] = 40 - p[i];
    q[i + 1] = p[i + 2] - 24;
    q[i + 2] = p[i + 1] - 40;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(q, 3));
  g.setIndex(new THREE.BufferAttribute(triangles, 1));
  g.computeVertexNormals();
  return new THREE.Mesh(g, material);
}
const drop = (m) => {
  if (m) {
    scene.remove(m);
    m.geometry.dispose();
    m.material.dispose();
  }
};
function buildBrain() {
  if (!gl) return;
  drop(brain);
  brain = mesh(
    blur(now.scan.subarray(N, 2 * N), D, 1),
    64,
    new THREE.MeshPhysicalMaterial({
      color: '#cfc9ee',
      transparent: true,
      opacity: 0.2,
      roughness: 0.35,
      depthWrite: false,
      side: THREE.FrontSide,
    }),
  );
  brain.renderOrder = 5;
  scene.add(brain);
  draw();
}
function buildTumour() {
  if (!gl) return;
  blobs.forEach(drop);
  blobs = [];
  const l = now[shown];
  if (l)
    for (const [k, op, order] of shown === 'diff'
      ? [
          [1, 0.35, 3],
          [2, 0.95, 1],
          [3, 0.95, 2],
        ]
      : [
          [1, 0.32, 3],
          [2, 0.75, 2],
          [3, 1, 1],
        ]) {
      const m = Float32Array.from(l, (v) => (k === 1 && shown !== 'diff' ? v > 0 : v === k));
      if (!m.some(Boolean)) continue;
      const b = mesh(
        blur(m, D, 1),
        0.4,
        new THREE.MeshStandardMaterial({
          color: colours()[k - 1],
          transparent: op < 1,
          opacity: op,
          depthWrite: op === 1,
          roughness: 0.5,
          side: THREE.DoubleSide,
        }),
      );
      b.renderOrder = order;
      blobs.push(b);
      scene.add(b);
    }
  draw();
}
function slices() {
  if (!now) return;
  const RGB = [null, ...colours().map(rgb)];
  for (const c of document.querySelectorAll('figure canvas')) {
    const a = +c.dataset.a,
      W = 80,
      H = a === 2 ? 80 : 52,
      g = c.getContext('2d'),
      small = new OffscreenCanvas(W, H),
      s = small.getContext('2d'),
      im = s.createImageData(W, H),
      l = now[shown];
    for (let j = 0; j < H; j++)
      for (let i = 0; i < W; i++) {
        const p =
            a === 2 ? at(79 - i, 79 - j, cut[2]) : a === 1 ? at(79 - i, cut[1], 51 - j) : at(cut[0], 79 - i, 51 - j),
          v = Math.min(255, now.scan[type * N + p] * 1.25),
          o = (j * W + i) * 4,
          t = l ? RGB[l[p]] : null;
        for (let k = 0; k < 3; k++) im.data[o + k] = t ? v * 0.5 + t[k] * 0.5 : v;
        im.data[o + 3] = 255;
      }
    s.putImageData(im, 0, 0);
    c.width = W * 6;
    c.height = H * 6;
    g.imageSmoothingQuality = 'high';
    g.drawImage(small, 0, 0, c.width, c.height);
    const [px, py] =
      a === 2 ? [79 - cut[0], 79 - cut[1]] : a === 1 ? [79 - cut[0], 51 - cut[2]] : [79 - cut[1], 51 - cut[2]];
    g.strokeStyle = '#ffffff70';
    g.lineWidth = 1.5;
    g.beginPath();
    g.moveTo(px * 6 + 3, 0);
    g.lineTo(px * 6 + 3, c.height);
    g.moveTo(0, py * 6 + 3);
    g.lineTo(c.width, py * 6 + 3);
    g.stroke();
    const r = c.parentElement.querySelector('input');
    r.max = D[a] - 1;
    r.value = cut[a];
  }
}
const num = (v) => (v >= 10 ? v.toFixed(0) : v.toFixed(1)),
  pct = (v) => (v === null ? 'none' : Math.round(v * 100) + '%');
function table() {
  const make = (tag) => (text) => Object.assign(document.createElement(tag), { textContent: text }),
    c = make('td'),
    line = document.createElement('tr'),
    wrong = shown === 'diff';
  line.append(...(wrong ? ['Point by point', 'Volume'] : ['Part', 'Network', 'Doctors', 'Overlap']).map(make('th')));
  $('heads').replaceChildren(line);
  $('parts').replaceChildren(
    ...(wrong ? WRONG : PARTS).map(([n, col, k], i) => {
      const tr = document.createElement('tr'),
        first = make('th')(n);
      first.scope = 'row';
      if (col) {
        const i = document.createElement('i');
        i.style.background = col;
        first.prepend(i);
      }
      if (wrong) {
        tr.append(first, c(num(volume(now.diff, [i + 1])) + ' ml'));
        return tr;
      }
      tr.append(
        first,
        c(now.net ? num(volume(now.net, k)) + ' ml' : ''),
        c(num(volume(now.doc, k)) + ' ml'),
        c(now.net ? pct(overlap(now.net, now.doc, k)) : ''),
      );
      return tr;
    }),
  );
}
function middle(l) {
  const s = new Float64Array(52);
  l.forEach((v, i) => {
    if (v) s[i % 52]++;
  });
  let z = s.indexOf(Math.max(...s)),
    n = 0,
    x = 0,
    y = 0;
  for (let i = 0; i < 80; i++)
    for (let j = 0; j < 80; j++)
      if (l[at(i, j, z)]) {
        x += i;
        y += j;
        n++;
      }
  if (!n) return [40, 40, 26];
  x = Math.round(x / n);
  y = Math.round(y / n);
  return [x, y, z];
}
function refresh() {
  table();
  buildTumour();
  slices();
  for (const b of $('show').children) b.setAttribute('aria-pressed', b.dataset.v === shown);
}
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
worker.onmessage = ({ data: m }) => {
  if (m.id !== job) return;
  if (m.done) {
    $('busy').firstChild.style.width = m.done * 100 + '%';
    return;
  }
  $('busy').hidden = true;
  if (m.error) {
    $('verdict').textContent = 'The network could not run';
    $('note').textContent = m.error + ". The doctors' outline is shown.";
    return;
  }
  now.net = m.labels;
  now.diff = mistakes(now.net, now.doc);
  now.time = m.seconds;
  shown = 'net';
  done();
};
worker.onerror = () => {
  $('busy').hidden = true;
  $('verdict').textContent = 'The network could not run';
  $('note').textContent = "Your browser may be too old. The doctors' outline is shown.";
};
function done() {
  const o = overlap(now.net, now.doc, [1, 2, 3]);
  $('verdict').textContent = `The network's outline overlaps ${pct(o)}`;
  $('note').textContent =
    `It read the whole scan on this device in ${now.time.toFixed(1)} seconds. 100% would be a perfect match with the doctors' outline.`;
  refresh();
}
async function open(i) {
  const id = ++job,
    s = info.samples[i];
  [...$('pick').children].forEach((b, k) => b.setAttribute('aria-pressed', k === i));
  try {
    if (!cache.has(i)) {
      $('verdict').textContent = 'Loading the scan';
      $('note').textContent = '';
      const [scan, doc] = await Promise.all([get(`samples/${s.id}.bin`), get(`samples/${s.id}.labels.bin`)]);
      cache.set(i, { scan, doc, net: null });
    }
    if (id !== job) return;
    now = cache.get(i);
    cut = middle(now.doc);
    buildBrain();
    if (now.net) {
      shown = 'net';
      $('busy').hidden = true;
      return done();
    }
    shown = 'doc';
    refresh();
    $('verdict').textContent = 'The network is reading the scan';
    $('note').textContent = "The doctors' outline is shown until it finishes.";
    $('busy').hidden = false;
    $('busy').firstChild.style.width = 0;
    worker.postMessage({ id, scan: now.scan });
  } catch (e) {
    console.error(e);
    if (id === job) {
      $('verdict').textContent = 'The scan could not be loaded';
      $('note').textContent = 'Check your connection, then choose the patient again.';
    }
  }
}
$('show').onclick = (e) => {
  const v = e.target.dataset.v;
  if (!v || !now || !now[v]) return;
  shown = v;
  refresh();
};
TYPES.forEach((n, k) => {
  const b = document.createElement('button');
  b.textContent = n;
  b.setAttribute('aria-pressed', k === 0);
  b.onclick = () => {
    type = k;
    [...$('types').children].forEach((x, i) => x.setAttribute('aria-pressed', i === k));
    slices();
  };
  $('types').append(b);
});
for (const f of document.querySelectorAll('figure')) {
  const c = f.querySelector('canvas'),
    a = +c.dataset.a;
  f.querySelector('input').oninput = (e) => {
    cut[a] = +e.target.value;
    slices();
  };
  c.onpointerdown = (e) => {
    const r = c.getBoundingClientRect(),
      u = Math.min(79, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * 80))),
      h = a === 2 ? 80 : 52,
      v = Math.min(h - 1, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * h)));
    if (a === 2) {
      cut[0] = 79 - u;
      cut[1] = 79 - v;
    } else if (a === 1) {
      cut[0] = 79 - u;
      cut[2] = 51 - v;
    } else {
      cut[1] = 79 - u;
      cut[2] = 51 - v;
    }
    slices();
  };
}
$('brain').onkeydown = (e) => {
  const k = { ArrowLeft: -0.15, ArrowRight: 0.15 }[e.key],
    u = { ArrowUp: -0.12, ArrowDown: 0.12 }[e.key];
  if (!k && !u) return;
  e.preventDefault();
  const s = new THREE.Spherical().setFromVector3(cam.position);
  s.theta += k || 0;
  s.phi = Math.min(3, Math.max(0.14, s.phi + (u || 0)));
  cam.position.setFromSpherical(s);
  draw();
};
try {
  setup();
} catch (e) {
  console.warn(e);
  gl = null;
  const p = document.createElement('p');
  p.textContent = 'The 3D view needs hardware acceleration. The slices below still work.';
  p.style.padding = '24px';
  $('stage').prepend(p);
}
try {
  const r = await fetch(new URL('../model/model.json', import.meta.url));
  if (!r.ok) throw new Error('model.json');
  info = await r.json();
  info.samples.forEach((s, i) => {
    const b = document.createElement('button');
    b.textContent = WHO[i];
    b.onclick = () => open(i);
    $('pick').append(b);
  });
  const t = info.test;
  $('results').textContent =
    `Trained on ${info.patients.train} patients, chosen on ${info.patients.validation} more, then scored once on ${info.patients.test} it had never seen. Good on the whole tumour on average, unreliable on its parts, and very different from patient to patient.`;
  $('overlaps').replaceChildren(
    ...[
      ['Whole tumour', t.whole],
      ['Core, inactive and active', t.core],
      ['Active edge', t.active],
    ].map(([name, v]) => {
      const tr = document.createElement('tr');
      tr.append(
        Object.assign(document.createElement('th'), { scope: 'row', textContent: name }),
        ...[v.mean, v.median, v.worst].map((share) => {
          const td = document.createElement('td'),
            bar = document.createElement('i'),
            fill = document.createElement('b');
          fill.style.width = share * 100 + '%';
          bar.append(fill);
          td.append(pct(share), bar);
          return td;
        }),
      );
      return tr;
    }),
  );
  // Both axes run from 0 to 240 ml.
  const X = (v) => 38 + (v / 240) * 300,
    Y = (v) => 308 - (v / 240) * 300,
    off = info.volumes.map(([net, doc]) => Math.abs(net - doc) / doc).sort((a, b) => a - b);
  $('volumes').innerHTML =
    `<svg viewBox="0 0 350 350" role="img" aria-label="Volume measured by the network against volume measured by the doctors, one dot for each test patient">${[0, 60, 120, 180, 240]
      .map(
        (v) =>
          `<path d="M38 ${Y(v)}H338M${X(v)} 8V308"/><text x="32" y="${Y(v) + 4}" text-anchor="end">${v}</text><text x="${X(v)}" y="325" text-anchor="middle">${v}</text>`,
      )
      .join(
        '',
      )}<path class="even" d="M38 308L338 8"/>${info.volumes.map(([net, doc]) => `<circle cx="${X(doc)}" cy="${Y(net)}" r="5"><title>Doctors ${num(doc)} ml, network ${num(net)} ml</title></circle>`).join('')}<text x="188" y="345" text-anchor="middle">Doctors, ml. Up: network, ml</text></svg>`;
  $('off').textContent =
    `On the dashed line both agree. Half of the patients are off by less than ${pct((off[11] + off[12]) / 2)}, the worst by ${pct(off.at(-1))}.`;
  await open(0);
} catch (e) {
  console.error(e);
  $('verdict').textContent = 'The model could not be loaded';
  $('note').textContent = 'Reload the page. If you opened the file directly, start a local web server first.';
}
