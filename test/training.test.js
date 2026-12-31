// Parts of the training code that run without a graphics card. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import { readNpz } from '../training/npz.js';
import { rate } from '../training/train.js';
/** One array as NumPy stores it: a short text header, then the values. */
function npy(type, shape, values) {
  const head = `{'descr': '${type}', 'fortran_order': False, 'shape': (${shape.join(', ')}${shape.length === 1 ? ',' : ''}), }`,
    text = Buffer.from(head.padEnd(118 - 1) + '\n');
  return Buffer.concat([Buffer.from([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, text.length, 0]), text, values]);
}
/** A zip archive as NumPy writes it, with room for large files after each name. */
function zip(files, squeeze) {
  const parts = [],
    list = [];
  let at = 0;
  for (const [name, raw] of Object.entries(files)) {
    const data = squeeze ? zlib.deflateRawSync(raw) : raw,
      local = Buffer.alloc(30 + name.length + 20),
      entry = Buffer.alloc(46 + name.length);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(squeeze ? 8 : 0, 8);
    local.writeUInt32LE(zlib.crc32(raw), 14);
    local.writeUInt32LE(0xffffffff, 18);
    local.writeUInt32LE(0xffffffff, 22);
    local.writeUInt16LE(name.length, 26);
    local.writeUInt16LE(20, 28);
    local.write(name, 30);
    local.writeUInt16LE(1, 30 + name.length);
    local.writeUInt16LE(16, 32 + name.length);
    local.writeBigUInt64LE(BigInt(raw.length), 34 + name.length);
    local.writeBigUInt64LE(BigInt(data.length), 42 + name.length);
    entry.writeUInt32LE(0x02014b50, 0);
    entry.writeUInt16LE(squeeze ? 8 : 0, 10);
    entry.writeUInt32LE(zlib.crc32(raw), 16);
    entry.writeUInt32LE(data.length, 20);
    entry.writeUInt32LE(raw.length, 24);
    entry.writeUInt16LE(name.length, 28);
    entry.writeUInt32LE(at, 42);
    entry.write(name, 46);
    parts.push(local, data);
    list.push(entry);
    at += local.length + data.length;
  }
  const end = Buffer.alloc(22),
    size = list.reduce((n, e) => n + e.length, 0);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(list.length, 8);
  end.writeUInt16LE(list.length, 10);
  end.writeUInt32LE(size, 12);
  end.writeUInt32LE(at, 16);
  const all = Buffer.concat([...parts, ...list, end]);
  return all.buffer.slice(all.byteOffset, all.byteOffset + all.length);
}
const letters = (names, width) => {
  const out = new Uint32Array(names.length * width);
  names.forEach((n, i) => [...n].forEach((c, k) => (out[i * width + k] = c.codePointAt(0))));
  return Buffer.from(out.buffer);
};
for (const squeeze of [false, true])
  test(`a scans file is read back as written, ${squeeze ? 'squeezed' : 'not squeezed'}`, async () => {
    const images = Uint8Array.from({ length: 2 * 4 * 3 * 2 * 5 }, (_, i) => (i * 7) % 256),
      labels = Uint8Array.from({ length: 2 * 3 * 2 * 5 }, (_, i) => i % 4),
      got = await readNpz(
        zip(
          {
            'images.npy': npy('|u1', [2, 4, 3, 2, 5], Buffer.from(images)),
            'labels.npy': npy('|u1', [2, 3, 2, 5], Buffer.from(labels)),
            'names.npy': npy('<U16', [2], letters(['BRATS_001.nii.gz', 'BRATS_12.nii.gz'], 16)),
          },
          squeeze,
        ),
      );
    assert.deepEqual(Object.keys(got), ['images', 'labels', 'names']);
    assert.deepEqual(got.images.shape, [2, 4, 3, 2, 5]);
    assert.deepEqual([...got.images.data], [...images]);
    assert.deepEqual(got.labels.shape, [2, 3, 2, 5]);
    assert.deepEqual([...got.labels.data], [...labels]);
    assert.deepEqual(got.names, { shape: [2], data: ['BRATS_001.nii.gz', 'BRATS_12.nii.gz'] });
  });
test('the learning rate follows the curve that the paper describes', () => {
  const n = 22 * 84,
    all = Array.from({ length: n }, (_, i) => rate(i, n)),
    top = all.indexOf(Math.max(...all));
  assert.ok(Math.abs(all[0] - 0.00024) < 1e-12);
  assert.ok(Math.abs(all[top] - 0.006) < 1e-6);
  assert.ok(Math.abs(top / n - 0.3) < 0.002, `the top is at step ${top}`);
  assert.ok(all.at(-1) < 1e-7 && all.at(-1) > 0);
  for (let i = 1; i < n; i++) assert.ok(i <= top ? all[i] > all[i - 1] : all[i] < all[i - 1], `step ${i}`);
});
