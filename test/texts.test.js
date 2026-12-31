// The figures in README.md and docs/PAPER.md, checked against the model and the example patients.
// Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Network, crop, paste, label, overlap } from '../src/network.js';
const root = new URL('../', import.meta.url),
  text = (f) => fs.readFileSync(new URL(f, root), 'utf8'),
  bytes = (f) => new Uint8Array(fs.readFileSync(new URL(f, root))),
  info = JSON.parse(text('model/model.json')),
  readme = text('README.md'),
  paper = text('docs/PAPER.md'),
  net = new Network(new Float32Array(bytes('model/weights.bin').buffer)),
  /** The numbers of one table row, found by its first cell. */
  row = (from, first) => {
    const line = from.split(/\r?\n/).find((l) => l.startsWith(`| ${first} |`));
    assert.ok(line, `no row "${first}"`);
    return line
      .split('|')
      .slice(2, -1)
      .map((c) => Number(c.replace(/[,%]/g, '')));
  },
  /** For each example: Dice of the three parts, inactive core points of the doctors, and what the network made of them. */
  examples = info.samples.map(({ id }) => {
    const doctors = bytes(`samples/${id}.labels.bin`),
      got = paste(label(net.run(crop(bytes(`samples/${id}.bin`))))),
      count = (f) => doctors.reduce((n, v, i) => n + f(v, got[i]), 0);
    return {
      id,
      dice: [[1, 2, 3], [2, 3], [3]].map((c) => overlap(got, doctors, c)),
      core: count((d) => d === 2),
      coreAsActive: count((d, g) => d === 2 && g === 3),
      coreAsSwelling: count((d, g) => d === 2 && g === 1),
      doctorsActive: count((d) => d === 3),
      wronglyActive: count((d, g) => d !== 3 && g === 3),
    };
  });
test('the README table gives the recorded overlap of the 24 test patients in whole percent', () => {
  for (const [name, part] of [
    ['Whole tumour', 'whole'],
    ['Core (inactive and active parts)', 'core'],
    ['Active edge', 'active'],
  ]) {
    const { mean, median, worst } = info.test[part];
    assert.deepEqual(
      row(readme, name),
      [mean, median, worst].map((v) => Math.round(v * 100)),
      name,
    );
  }
});
test('the results table of the paper gives the same overlap to three places', () => {
  for (const [name, part] of [
    ['Whole tumour', 'whole'],
    ['Core', 'core'],
    ['Active tumour', 'active'],
  ]) {
    const { mean, median, worst, patients } = info.test[part];
    assert.deepEqual(row(paper, name), [...[mean, median, worst].map((v) => +v.toFixed(3)), patients], name);
  }
});
test('the table of example patients in the paper follows from running the network on them', () => {
  for (const e of examples)
    assert.deepEqual(row(paper, e.id), [...e.dice.map((v) => +v.toFixed(3)), e.core, e.coreAsActive], e.id);
});
test('the failures named in the README and the paper are what the network does', () => {
  const worst = examples.find((e) => e.id === 'BRATS_169');
  assert.equal(worst.doctorsActive, 0);
  assert.equal(worst.wronglyActive, +readme.match(/model marks (\d+) points as active/)[1]);
  assert.equal(worst.wronglyActive, +paper.match(/marks (\d+) points as active that are not/)[1]);
  const [, swelling, core] = paper
    .match(/core swelling \(([\d,]+) of ([\d,]+) points\)/)
    .map((v) => +v.replace(',', ''));
  assert.deepEqual([worst.coreAsSwelling, worst.core], [swelling, core]);
  assert.match(readme, /In three of the four examples it marks more than half of the inactive core as active tumour/);
  assert.equal(examples.filter((e) => e.coreAsActive > e.core / 2).length, 3);
});
test('the volume figures in the paper follow from the 24 pairs in model.json', () => {
  const middle = (a) => (a.sort((x, y) => x - y), (a[11] + a[12]) / 2),
    off = info.volumes.map(([got, doctors]) => Math.abs(got - doctors)),
    doctors = info.volumes.map((v) => v[1]),
    [, mean, median] = paper.match(/mean absolute error is ([\d.]+) cubic centimetres and the median is ([\d.]+)\./),
    [, low, high] = paper.match(/reference volumes run from ([\d.]+) to ([\d.]+) cubic/),
    [, larger, smaller] = paper.match(/larger volume than the doctors in (\d+) patients and a smaller one in (\d+)/),
    [, share] = paper.match(/median relative error is (\d+) percent/);
  assert.equal(info.volumes.length, 24);
  assert.equal((off.reduce((a, b) => a + b) / 24).toFixed(1), mean);
  assert.equal(middle(off).toFixed(1), median);
  assert.deepEqual([Math.min(...doctors).toFixed(1), Math.max(...doctors).toFixed(1)], [low, high]);
  assert.deepEqual(
    [info.volumes.filter(([g, d]) => g > d).length, info.volumes.filter(([g, d]) => g < d).length],
    [+larger, +smaller],
  );
  assert.equal(String(Math.round(middle(info.volumes.map(([g, d]) => Math.abs(g - d) / d)) * 100)), share);
});
