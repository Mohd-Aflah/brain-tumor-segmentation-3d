// A small 3D U-Net in plain JavaScript. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
// Data is stored as [channel][x][y][z], one block per channel.
const same = (c, d) => ({ c, d, v: new Float32Array(c * d[0] * d[1] * d[2]) });
/** 3x3x3 convolution, or 1x1x1 when k is 1. Works row by row along z, which keeps it quick. */
export function conv(x, w, b, n, k, s) {
  const [X, Y, Z] = x.d,
    out = [X, Y, Z].map((v) => Math.ceil(v / s)),
    y = same(n, out),
    [A, B, C] = out,
    XY = Y * Z,
    vol = X * XY,
    h = k >> 1;
  for (let o = 0; o < n; o++) {
    const base = o * A * B * C;
    y.v.fill(b[o], base, base + A * B * C);
    for (let m = 0; m < x.c; m++) {
      const wm = (o * x.c + m) * k * k * k;
      for (let i = 0; i < A; i++)
        for (let p = 0; p < k; p++) {
          const xi = i * s + p - h;
          if (xi < 0 || xi >= X) continue;
          for (let j = 0; j < B; j++) {
            const to = base + (i * B + j) * C;
            for (let q = 0; q < k; q++) {
              const yj = j * s + q - h;
              if (yj < 0 || yj >= Y) continue;
              const from = m * vol + xi * XY + yj * Z,
                wa = wm + (p * k + q) * k;
              if (k === 1) {
                const c = w[wa];
                for (let t = 0; t < C; t++) y.v[to + t] += c * x.v[from + t * s];
                continue;
              }
              const w0 = w[wa],
                w1 = w[wa + 1],
                w2 = w[wa + 2];
              y.v[to] += w1 * x.v[from] + (Z > 1 ? w2 * x.v[from + 1] : 0);
              for (let t = 1; t < C; t++) {
                const f = from + t * s;
                y.v[to + t] += w0 * x.v[f - 1] + w1 * x.v[f] + (t * s + 1 < Z ? w2 * x.v[f + 1] : 0);
              }
            }
          }
        }
    }
  }
  return y;
}
/** Scales every channel to an average of 0 and a spread of 1, then drops negatives. */
export function normRelu(x) {
  const n = x.v.length / x.c;
  for (let c = 0; c < x.c; c++) {
    let s = 0,
      q = 0;
    for (let i = c * n; i < (c + 1) * n; i++) s += x.v[i];
    const m = s / n;
    for (let i = c * n; i < (c + 1) * n; i++) q += (x.v[i] - m) ** 2;
    const k = 1 / Math.sqrt(q / n + 1e-5);
    for (let i = c * n; i < (c + 1) * n; i++) x.v[i] = Math.max(0, (x.v[i] - m) * k);
  }
  return x;
}
function addUp(big, small) {
  const [X, Y, Z] = big.d,
    [, B, C] = small.d,
    n = X * Y * Z,
    m = small.v.length / small.c;
  for (let c = 0; c < big.c; c++)
    for (let x = 0; x < X; x++)
      for (let y = 0; y < Y; y++)
        for (let z = 0; z < Z; z++)
          big.v[c * n + (x * Y + y) * Z + z] += small.v[c * m + ((x >> 1) * B + (y >> 1)) * C + (z >> 1)];
  return big;
}
/** Scans are 80 x 80 x 52 points. The network reads only the box that holds the brain, which saves nearly half the work. */
export const FULL = [80, 80, 52],
  SIZE = [56, 64, 52],
  CORNER = [12, 4, 0];
const rows = (f) => {
  for (let x = 0; x < SIZE[0]; x++)
    for (let y = 0; y < SIZE[1]; y++)
      f((x * SIZE[1] + y) * SIZE[2], ((x + CORNER[0]) * FULL[1] + y + CORNER[1]) * FULL[2] + CORNER[2]);
};
export function crop(scan) {
  const n = SIZE[0] * SIZE[1] * SIZE[2],
    N = FULL[0] * FULL[1] * FULL[2],
    out = new Uint8Array(4 * n);
  if (scan.length !== 4 * N) throw new Error('The scan has the wrong size');
  for (let c = 0; c < 4; c++) rows((a, b) => out.set(scan.subarray(c * N + b, c * N + b + SIZE[2]), c * n + a));
  return out;
}
/** Puts labels for the box back into the whole scan. Everything outside the box is healthy. */
export function paste(labels) {
  const out = new Uint8Array(FULL[0] * FULL[1] * FULL[2]);
  rows((a, b) => out.set(labels.subarray(a, a + SIZE[2]), b));
  return out;
}
const SHAPE = {
  a: [4, 8, 3, 1],
  b: [8, 16, 3, 2],
  c: [16, 16, 3, 1],
  d: [16, 32, 3, 2],
  e: [32, 32, 3, 1],
  f: [32, 16, 1, 1],
  g: [16, 16, 3, 1],
  h: [16, 8, 1, 1],
  i: [8, 8, 3, 1],
  o: [8, 4, 1, 1],
};
export class Network {
  constructor(weights) {
    let at = 0;
    const take = (n) => weights.subarray(at, (at += n));
    this.l = {};
    for (const [k, [i, o, s, step]] of Object.entries(SHAPE))
      this.l[k] = { w: take(i * o * s ** 3), b: take(o), o, s, step };
    if (at !== weights.length) throw new Error('The model files do not fit together');
  }
  /** scan: bytes, 4 scan types x the box from crop(). Returns raw scores for 4 classes. step(share) reports progress. */
  run(scan, d = SIZE, step = () => {}) {
    const x = same(4, d);
    if (scan.length !== x.v.length) throw new Error('The scan has the wrong size');
    for (let i = 0; i < scan.length; i++) x.v[i] = scan[i] / 32 - 3;
    let n = 0;
    const go = (k, v) => {
      const { w, b, o, s, step: st } = this.l[k],
        y = conv(v, w, b, o, s, st);
      step(++n / 10);
      return k === 'o' ? y : normRelu(y);
    };
    const p = go('a', x),
      q = go('c', go('b', p)),
      s = go('e', go('d', q)),
      r = go('g', addUp(q, go('f', s)));
    return go('o', go('i', addUp(p, go('h', r)))).v;
  }
}
/** Best class for every point: 0 healthy, 1 swelling, 2 core, 3 active. */
export function label(scores) {
  const n = scores.length / 4,
    out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let b = 0;
    for (let c = 1; c < 4; c++) if (scores[c * n + i] > scores[b * n + i]) b = c;
    out[i] = b;
  }
  return out;
}
/** Overlap (Dice) of two label volumes for one group of classes. 1 is a perfect match. */
export function overlap(a, b, classes) {
  let both = 0,
    sum = 0;
  for (let i = 0; i < a.length; i++) {
    const p = classes.includes(a[i]),
      q = classes.includes(b[i]);
    both += p && q;
    sum += p + q;
  }
  return sum ? (2 * both) / sum : null;
}
export const volume = (l, classes) => {
  let n = 0;
  for (const v of l) n += classes.includes(v);
  return (n * 27) / 1000;
};

/** Point by point: 0 where neither marks tumour, 1 where both do, 2 where the network missed it, 3 where only the network marks it. */
export const mistakes = (net, doctors) =>
  Uint8Array.from(net, (v, i) => (doctors[i] ? (v ? 1 : 2) : v ? 3 : 0));
