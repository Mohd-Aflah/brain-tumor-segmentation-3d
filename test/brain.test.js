// Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Network, crop, paste, label, mistakes, overlap, volume, SIZE, FULL } from '../src/network.js';
import { blur, surface } from '../src/surface.js';
const root = new URL('../', import.meta.url),
  bytes = (f) => new Uint8Array(fs.readFileSync(new URL(f, root))),
  info = JSON.parse(fs.readFileSync(new URL('model/model.json', root))),
  weights = new Float32Array(bytes('model/weights.bin').buffer),
  REGIONS = { whole: [1, 2, 3], core: [2, 3], active: [3] };
for (const s of info.samples)
  test(`sample ${s.id} gives the scores and overlap that were recorded after training`, () => {
    const z = new Network(weights).run(crop(bytes(`samples/${s.id}.bin`))),
      n = z.length / 4,
      truth = bytes(`samples/${s.id}.labels.bin`),
      got = paste(label(z));
    for (const { at, scores } of s.checks)
      scores.forEach((v, c) => assert.ok(Math.abs(z[c * n + (at[0] * SIZE[1] + at[1]) * SIZE[2] + at[2]] - v) < 2e-3));
    for (const [k, c] of Object.entries(REGIONS)) {
      const o = overlap(got, truth, c);
      s.overlap[k] === null ? assert.equal(o, null) : assert.ok(Math.abs(o - s.overlap[k]) < 1e-3, k);
    }
    assert.ok(Math.abs(volume(got, REGIONS.whole) - s.volume[0]) < 0.1);
  });
test('the figures on the page follow from the patients in the test', () => {
  assert.equal(info.test_names.length, 24);
  assert.equal(new Set(info.test_names).size, 24);
  assert.equal(info.parameters, weights.length);
  for (const s of info.samples) assert.ok(info.test_names.includes(s.id));
});
test('no tumour lies outside the box the network reads', () => {
  for (const s of info.samples) {
    const t = bytes(`samples/${s.id}.labels.bin`),
      inside = paste(new Uint8Array(SIZE[0] * SIZE[1] * SIZE[2]).fill(1));
    assert.ok(t.every((v, i) => !v || inside[i]));
  }
});
test('files that do not fit are refused', () => {
  assert.throws(() => new Network(weights.subarray(1)), /do not fit/);
  assert.throws(() => crop(new Uint8Array(10)), /wrong size/);
});
test('overlap and volume', () => {
  assert.equal(overlap([1, 1, 0], [1, 0, 0], [1]), 2 / 3);
  assert.equal(overlap([0], [0], [1]), null);
  assert.equal(volume([1, 2, 0], [1, 2]), 54 / 1000);
});
test('a tumour surface is closed, faces outwards and has the right size', () => {
  const D = [24, 24, 24],
    v = new Float32Array(24 ** 3);
  for (let x = 0; x < 24; x++)
    for (let y = 0; y < 24; y++)
      for (let z = 0; z < 24; z++) v[(x * 24 + y) * 24 + z] = Math.hypot(x - 12, y - 12, z - 12) < 7 ? 1 : 0;
  const { points: p, triangles: t } = surface(blur(v, D), D, 0.5),
    edges = new Map();
  let six = 0;
  for (let i = 0; i < t.length; i += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => {
      const o = t[i + k] * 3;
      return [p[o], p[o + 1], p[o + 2]];
    });
    six += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
    for (let k = 0; k < 3; k++) {
      const e = `${t[i + k]},${t[i + ((k + 1) % 3)]}`;
      edges.set(e, (edges.get(e) ?? 0) + 1);
    }
  }
  for (const [e, n] of edges) {
    assert.equal(n, 1);
    assert.ok(edges.has(e.split(',').reverse().join(',')));
  }
  assert.ok(six / 6 > 1250 && six / 6 < 1550, String(six / 6));
});
test('mistakes are sorted into agreed, missed and marked wrongly', () => {
  assert.deepEqual([...mistakes([0, 2, 0, 3], [0, 1, 3, 0])], [0, 1, 2, 3]);
});
test('the two smallest tumours have the two largest volume errors, as the page says', () => {
  const off = info.volumes.map(([net, doctors]) => [doctors, Math.round((Math.abs(net - doctors) / doctors) * 100)]),
    worst = off.toSorted((a, b) => b[1] - a[1]).slice(0, 2),
    smallest = off.toSorted((a, b) => a[0] - b[0]).slice(0, 2);
  assert.deepEqual(worst, smallest);
  assert.deepEqual(worst.map(([, share]) => share), [80, 72]);
});
