// Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Network, conv, normRelu, crop, paste, label, overlap, SIZE, FULL, CORNER } from '../src/network.js';
const weights = new Float32Array(
  new Uint8Array(fs.readFileSync(new URL('../model/weights.bin', import.meta.url))).buffer,
);
/** The same convolution written the slow, obvious way: one output point at a time. */
function plain(x, w, b, n, k, s) {
  const [X, Y, Z] = x.d,
    [A, B, C] = x.d.map((v) => Math.ceil(v / s)),
    h = k >> 1,
    out = new Float32Array(n * A * B * C);
  for (let o = 0; o < n; o++)
    for (let i = 0; i < A; i++)
      for (let j = 0; j < B; j++)
        for (let t = 0; t < C; t++) {
          let sum = b[o];
          for (let m = 0; m < x.c; m++)
            for (let p = 0; p < k; p++)
              for (let q = 0; q < k; q++)
                for (let r = 0; r < k; r++) {
                  const xi = i * s + p - h,
                    yj = j * s + q - h,
                    zt = t * s + r - h;
                  if (xi < 0 || xi >= X || yj < 0 || yj >= Y || zt < 0 || zt >= Z) continue;
                  sum += w[(((o * x.c + m) * k + p) * k + q) * k + r] * x.v[((m * X + xi) * Y + yj) * Z + zt];
                }
          out[((o * A + i) * B + j) * C + t] = sum;
        }
  return out;
}
test('the quick convolution matches a plain one for even and odd sizes, both kernels and both steps', () => {
  let seed = 1;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1,
    fill = (n) => Float32Array.from({ length: n }, random);
  for (const [d, c, n, k, s] of [
    [[5, 4, 6], 2, 3, 3, 1],
    [[5, 4, 7], 2, 3, 3, 2],
    [[6, 7, 5], 3, 2, 3, 2],
    [[4, 4, 4], 2, 2, 1, 1],
    [[5, 3, 7], 2, 2, 1, 2],
    [[3, 3, 1], 1, 1, 3, 2],
    [[1, 1, 1], 1, 2, 3, 1],
  ]) {
    const x = { c, d, v: fill(c * d[0] * d[1] * d[2]) },
      w = fill(n * c * k ** 3),
      b = fill(n),
      got = conv(x, w, b, n, k, s),
      want = plain(x, w, b, n, k, s);
    assert.deepEqual(
      got.d,
      d.map((v) => Math.ceil(v / s)),
    );
    assert.equal(got.v.length, want.length);
    want.forEach((v, i) => assert.ok(Math.abs(got.v[i] - v) < 1e-5, `size ${d}, kernel ${k}, step ${s}, value ${i}`));
  }
});
test('scaling works on each channel alone, drops negatives and leaves an even channel at zero', () => {
  const { v } = normRelu({ c: 2, d: [1, 1, 4], v: Float32Array.from([1, 2, 3, 4, 10, 10, 10, 10]) }),
    spread = Math.sqrt(1.25 + 1e-5);
  [0, 0, 0.5 / spread, 1.5 / spread, 0, 0, 0, 0].forEach((want, i) => assert.ok(Math.abs(v[i] - want) < 1e-6, `${i}`));
});
test('the box that the network reads starts 12, 4 and 0 points into the scan', () => {
  const N = FULL[0] * FULL[1] * FULL[2],
    n = SIZE[0] * SIZE[1] * SIZE[2],
    full = (x, y, z) => (x * FULL[1] + y) * FULL[2] + z,
    box = (x, y, z) => (x * SIZE[1] + y) * SIZE[2] + z,
    scan = new Uint8Array(4 * N);
  assert.deepEqual(CORNER, [12, 4, 0]);
  scan[2 * N + full(12, 4, 0)] = 7; // first point of the box, third scan type
  scan[3 * N + full(67, 67, 51)] = 9; // last point of the box, fourth scan type
  scan[full(11, 4, 0)] = 5; // just outside
  scan[full(40, 68, 20)] = 5; // just outside
  const cut = crop(scan);
  assert.equal(cut.length, 4 * n);
  assert.equal(cut[2 * n + box(0, 0, 0)], 7);
  assert.equal(cut[3 * n + box(55, 63, 51)], 9);
  assert.equal(
    cut.reduce((a, b) => a + b, 0),
    16,
  );
});
test('labels for the box go back to the same points of the whole scan', () => {
  const N = FULL[0] * FULL[1] * FULL[2],
    full = (x, y, z) => (x * FULL[1] + y) * FULL[2] + z,
    truth = new Uint8Array(N);
  truth[full(12, 4, 0)] = 1;
  truth[full(40, 30, 26)] = 2;
  truth[full(67, 67, 51)] = 3;
  const scan = new Uint8Array(4 * N);
  scan.set(truth);
  const back = paste(crop(scan).subarray(0, SIZE[0] * SIZE[1] * SIZE[2]));
  assert.equal(back.length, N);
  assert.deepEqual(back, truth);
});
test('every point gets the class with the highest score, and healthy wins a tie', () => {
  // Scores are stored class by class: 4 classes x 3 points.
  const scores = Float32Array.from([0, 5, 1, 9, 5, 1, 2, 6, 1, 3, 5, 1]);
  assert.deepEqual([...label(scores)], [1, 2, 0]);
  assert.deepEqual([...label(Float32Array.from([-3, -1, -2, -0.5]))], [3]);
});
test('overlap counts the classes of a part together and gives 0 when only one outline is empty', () => {
  // Inactive core marked as active costs nothing in the core, as the paper says.
  assert.equal(overlap([2, 3, 0], [3, 2, 0], [2, 3]), 1);
  assert.equal(overlap([2, 3, 0], [3, 2, 0], [3]), 0);
  assert.equal(overlap([3, 0], [0, 0], [3]), 0);
  assert.equal(overlap([0, 0], [3, 0], [3]), 0);
  assert.equal(overlap([1, 1, 2, 0], [1, 0, 0, 3], [1, 2, 3]), overlap([1, 0, 0, 3], [1, 1, 2, 0], [1, 2, 3]));
  assert.equal(overlap([1, 1, 2, 0], [1, 0, 0, 3], [1, 2, 3]), 2 / 5);
});
test('the network runs on a small box, reports ten steps of progress and refuses a scan of another size', () => {
  const net = new Network(weights),
    d = [6, 4, 5],
    scan = Uint8Array.from({ length: 4 * 6 * 4 * 5 }, (_, i) => (i * 37) % 256),
    steps = [],
    scores = net.run(scan, d, (share) => steps.push(share));
  assert.equal(scores.length, 4 * 6 * 4 * 5);
  assert.ok(scores.every(Number.isFinite));
  assert.deepEqual(
    steps,
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((n) => n / 10),
  );
  assert.throws(() => net.run(scan), /wrong size/);
});
