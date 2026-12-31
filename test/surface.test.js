// Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import test from 'node:test';
import assert from 'node:assert/strict';
import { blur, surface } from '../src/surface.js';
const D = [16, 16, 16],
  at = (x, y, z) => (x * 16 + y) * 16 + z;
/** A solid box. from and to are the first and last filled point along each axis. */
function box(from, to) {
  const v = new Float32Array(16 ** 3);
  for (let x = from[0]; x <= to[0]; x++)
    for (let y = from[1]; y <= to[1]; y++) for (let z = from[2]; z <= to[2]; z++) v[at(x, y, z)] = 1;
  return v;
}
/** Edges that belong to one triangle only. A closed surface has none. */
function openEdges(triangles) {
  const seen = new Set();
  for (let i = 0; i < triangles.length; i += 3)
    for (let k = 0; k < 3; k++) seen.add(`${triangles[i + k]},${triangles[i + ((k + 1) % 3)]}`);
  return [...seen].filter((e) => !seen.has(e.split(',').reverse().join(','))).length;
}
test('blurring leaves an even volume even and keeps the total of a shape that is away from the sides', () => {
  assert.ok(blur(new Float32Array(16 ** 3).fill(3), D, 2).every((v) => v === 3));
  const total = (v) => v.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(total(blur(box([5, 5, 5], [9, 9, 9]), D, 2)) - 125) < 1e-3);
});
test('blurring spreads one point to its neighbours by a quarter along each axis', () => {
  const v = new Float32Array(16 ** 3);
  v[at(8, 8, 8)] = 1;
  const b = blur(v, D);
  assert.equal(b[at(8, 8, 8)], 0.125);
  for (const p of [at(7, 8, 8), at(9, 8, 8), at(8, 7, 8), at(8, 9, 8), at(8, 8, 7), at(8, 8, 9)])
    assert.equal(b[p], 0.0625);
  assert.equal(b[at(7, 7, 7)], 0.015625);
  assert.equal(b[at(10, 8, 8)], 0);
});
test('a volume that never crosses the level has no surface', () => {
  for (const fill of [0, 1]) {
    const { points, triangles } = surface(new Float32Array(16 ** 3).fill(fill), D, 0.5);
    assert.equal(points.length, 0);
    assert.equal(triangles.length, 0);
  }
});
test('the surface of a box lies where the box ends', () => {
  const { points } = surface(blur(box([5, 5, 5], [10, 10, 10]), D), D, 0.4);
  assert.ok(points.length > 0);
  for (const p of points) assert.ok(p > 3.5 && p < 11.5, String(p));
});
test('a shape one point away from any side of the volume still gets a closed surface', () => {
  for (let axis = 0; axis < 3; axis++)
    for (const [first, last] of [
      [1, 6],
      [9, 14],
    ]) {
      const from = [5, 5, 5],
        to = [10, 10, 10];
      from[axis] = first;
      to[axis] = last;
      const { triangles } = surface(blur(box(from, to), D), D, 0.4);
      assert.ok(triangles.length > 0);
      assert.equal(openEdges(triangles), 0, `axis ${axis}, points ${first} to ${last}`);
    }
});
