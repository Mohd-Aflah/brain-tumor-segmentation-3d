// Trains the 3D brain tumour network in the browser, on the graphics card. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { readNpz } from './npz.js';
import { SIZE, CORNER, create, forward, flatten } from './net.js';
import { Network, crop, paste, label, overlap, volume, FULL } from '../src/network.js';
export const REGIONS = { whole: [1, 2, 3], core: [2, 3], active: [3] },
  TEST = [0, 24],
  VALID = [24, 36],
  WEIGHTS = [0.3, 1, 1.5, 1.5];
const random = (seed) => () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  },
  mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
/** The learning rate rises for the first 30% of the steps, then falls almost to zero. */
export const rate = (i, n, top = 6e-3) => {
  const up = 0.3 * n - 1,
    c = (a, b, t) => b + ((a - b) * (1 + Math.cos(Math.PI * t))) / 2;
  return i <= up ? c(top / 25, top, i / up) : c(top, top / 25e4, (i - up) / (n - 1 - up));
};
export const loss = (z, truth) =>
  tf.tidy(() => {
    const logp = tf.logSoftmax(z.reshape([-1, 4])),
      p = logp.exp(),
      t = truth.reshape([-1, 4]),
      w = tf.tensor(WEIGHTS),
      pick = t.mul(w).sum(1),
      ce = t.mul(w).mul(logp).sum().neg().div(pick.sum());
    let s = ce;
    for (const k of Object.values(REGIONS)) {
      const from = k[0],
        a = p.slice([0, from], [-1, 4 - from]).sum(1),
        b = t.slice([0, from], [-1, 4 - from]).sum(1);
      s = s.add(
        tf
          .scalar(1)
          .sub(a.mul(b).sum().mul(2).add(1).div(a.sum().add(b.sum()).add(1)))
          .div(3),
      );
    }
    return s;
  });
/** Shrinks the gradients together when their overall length is above 1, so one odd scan cannot throw training off. */
export const clip = (list) =>
  tf.tidy(() => {
    const size = tf.addN(list.map((g) => g.square().sum())).sqrt(),
      k = tf.scalar(1).div(tf.maximum(size, 1));
    return list.map((g) => g.mul(k));
  });
/** Hooks: log(text), save(state) after each pass, and state to go on from. Returns the files of the finished model. */
export async function train(buffer, { epochs = 22, log = console.log, save = async () => {}, state = null } = {}) {
  tf.env().set('WEBGL_PACK', false);
  await tf.setBackend('webgl');
  await tf.ready();
  const { images, labels, names } = await readNpz(buffer),
    [n, , X, Y, Z] = images.shape,
    [sx, sy, sz] = SIZE,
    S = sx * sy * sz,
    P = X * Y * Z,
    [FX, FY, FZ] = FULL,
    id = (i) => names.data[i].split('.')[0];
  const full = (i) => {
    const s = new Uint8Array(4 * FX * FY * FZ),
      l = new Uint8Array(FX * FY * FZ);
    for (let x = 0; x < X; x++)
      for (let y = 0; y < Y; y++)
        for (let z = 0; z < Z; z++) {
          const a = (x * Y + y) * Z + z,
            b = (x * FY + y) * FZ + z;
          l[b] = labels.data[i * P + a];
          for (let c = 0; c < 4; c++) s[c * l.length + b] = images.data[(i * 4 + c) * P + a];
        }
    return { scan: s, truth: l };
  };
  /** One scan as tensors, with optional mirror images, a shift, and changes in brightness. */
  const load = (i, { flip = [0, 0], shift = [0, 0, 0], gain = [1, 1, 1, 1], lift = [0, 0, 0, 0] } = {}) => {
    const x = new Float32Array(S * 4),
      t = new Float32Array(S * 4);
    let o = 0;
    for (let a = 0; a < sx; a++)
      for (let b = 0; b < sy; b++)
        for (let c = 0; c < sz; c++, o += 4) {
          let u = a + CORNER[0] + shift[0],
            v = b + CORNER[1] + shift[1];
          const w = c + CORNER[2] + shift[2];
          if (flip[0]) u = X - 1 - u;
          if (flip[1]) v = Y - 1 - v;
          const inside = u >= 0 && u < X && v >= 0 && v < Y && w >= 0 && w < Z,
            q = (u * Y + v) * Z + w;
          for (let k = 0; k < 4; k++)
            x[o + k] = ((inside ? images.data[(i * 4 + k) * P + q] : 0) / 32 - 3) * gain[k] + lift[k];
          t[o + (inside ? labels.data[i * P + q] : 0)] = 1;
        }
    return [tf.tensor(x, [1, sx, sy, sz, 4]), tf.tensor(t, [1, sx, sy, sz, 4])];
  };
  const list = Array.from({ length: n - VALID[1] }, (_, i) => i + VALID[1]),
    net = create(),
    vars = Object.values(net).flatMap((l) => [l.w, l.b]),
    opt = tf.train.adam(1e-3),
    steps = epochs * list.length;
  let done = 0,
    best = { score: -1, weights: null };
  if (state) {
    if (state.epochs !== epochs) throw new Error('The saved progress is for a different number of passes');
    done = state.done;
    best = state.best;
    vars.forEach((v, i) => v.assign(tf.tensor(state.vars[i], v.shape)));
    await opt.setWeights(state.opt.map((o) => ({ name: o.name, tensor: tf.tensor(o.data, o.shape, o.type) })));
    log('going on after pass ' + done);
  }
  for (let e = done; e < epochs; e++) {
    const start = performance.now(),
      r = random(1000 + e),
      order = list.slice();
    for (let i = order.length - 1; i; i--) {
      const j = Math.floor(r() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    let total = 0;
    for (const [k, i] of order.entries()) {
      const [x, t] = load(i, {
          flip: [r() < 0.5, r() < 0.2],
          shift: [0, 0, 0].map(() => Math.floor(r() * 7) - 3),
          gain: [0, 0, 0, 0].map(() => 0.85 + r() * 0.3),
          lift: [0, 0, 0, 0].map(() => r() * 0.3 - 0.15),
        }),
        { value, grads } = tf.variableGrads(() => loss(forward(net, x), t), vars),
        g = Object.keys(grads),
        clipped = clip(g.map((q) => grads[q])),
        lr = rate(e * list.length + k, steps);
      opt.learningRate = lr;
      tf.tidy(() => vars.forEach((v) => v.assign(v.mul(1 - lr * 1e-4))));
      opt.applyGradients(Object.fromEntries(g.map((q, j) => [q, clipped[j]])));
      const l = (await value.data())[0];
      if (!Number.isFinite(l)) throw new Error('Training went wrong at pass ' + (e + 1));
      total += l;
      tf.dispose([x, t, value, grads, clipped]);
    }
    const scores = [];
    for (let i = VALID[0]; i < VALID[1]; i++) {
      const [x, t] = load(i),
        p = tf.tidy(() => forward(net, x).argMax(4)),
        got = paste(Uint8Array.from(await p.data()));
      scores.push(Object.values(REGIONS).map((k) => overlap(got, full(i).truth, k)));
      tf.dispose([x, t, p]);
    }
    const m = [0, 1, 2].map((k) => mean(scores.map((s) => s[k]).filter((v) => v !== null))),
      score = mean(m);
    if (score > best.score) best = { score, pass: e + 1, weights: await flatten(net) };
    log(
      `pass ${e + 1}  loss ${(total / list.length).toFixed(3)}  validation overlap ${Object.keys(REGIONS)
        .map((k, i) => k + ' ' + m[i].toFixed(3))
        .join(', ')}  ${Math.round((performance.now() - start) / 1000)}s  tensors ${tf.memory().numTensors}`,
    );
    await save({
      epochs,
      done: e + 1,
      best,
      vars: await Promise.all(vars.map((v) => v.data())),
      opt: await Promise.all(
        (await opt.getWeights()).map(async (o) => ({
          name: o.name,
          shape: o.tensor.shape,
          type: o.tensor.dtype,
          data: await o.tensor.data(),
        })),
      ),
    });
  }
  // The test patients are scored once, with the plain JavaScript network that the page itself uses.
  const files = { 'model/weights.bin': new Uint8Array(best.weights.buffer) },
    page = new Network(best.weights),
    results = [];
  for (let i = TEST[0]; i < TEST[1]; i++) {
    const { scan, truth } = full(i),
      z = page.run(crop(scan)),
      got = paste(label(z));
    results.push({
      i,
      z,
      overlap: Object.fromEntries(Object.entries(REGIONS).map(([k, c]) => [k, overlap(got, truth, c)])),
      volume: [volume(got, REGIONS.whole), volume(truth, REGIONS.whole)],
    });
    await new Promise((q) => setTimeout(q));
  }
  const test = Object.fromEntries(
      Object.keys(REGIONS).map((k) => {
        const v = results
          .map((r) => r.overlap[k])
          .filter((q) => q !== null)
          .sort((a, b) => a - b);
        return [
          k,
          { mean: mean(v), median: (v[(v.length - 1) >> 1] + v[v.length >> 1]) / 2, worst: v[0], patients: v.length },
        ];
      }),
    ),
    sorted = results.slice().sort((a, b) => a.overlap.whole - b.overlap.whole),
    N = S;
  const samples = [0.5, 0.75, 0.25, 0].map((f) => {
    const r = sorted[Math.floor(f * (sorted.length - 1))],
      { scan, truth } = full(r.i);
    files[`samples/${id(r.i)}.bin`] = scan;
    files[`samples/${id(r.i)}.labels.bin`] = truth;
    return {
      id: id(r.i),
      overlap: r.overlap,
      volume: r.volume,
      checks: [
        [28, 32, 26],
        [18, 37, 30],
        [38, 22, 20],
        [23, 27, 35],
      ].map((at) => ({
        at,
        scores: [0, 1, 2, 3].map((c) => +r.z[c * N + (at[0] * sy + at[1]) * sz + at[2]].toFixed(4)),
      })),
    };
  });
  files['model/model.json'] = new TextEncoder().encode(
    JSON.stringify({
      shape: FULL,
      voxel_mm: 3,
      parameters: best.weights.length,
      chosen_pass: best.pass,
      passes: epochs,
      patients: { train: list.length, validation: VALID[1] - VALID[0], test: TEST[1] - TEST[0] },
      test_names: results.map((r) => id(r.i)),
      test,
      volumes: results.map((r) => r.volume),
      validation: best.score,
      samples,
    }),
  );
  log(JSON.stringify(test));
  return files;
}
