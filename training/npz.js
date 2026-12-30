// Reads the arrays inside a NumPy .npz file. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
export async function readNpz(buffer) {
  const v = new DataView(buffer),
    out = {};
  let end = buffer.byteLength - 22;
  while (v.getUint32(end, true) !== 0x06054b50) end--;
  let at = v.getUint32(end + 16, true);
  for (let n = v.getUint16(end + 10, true); n; n--) {
    const method = v.getUint16(at + 10, true),
      size = v.getUint32(at + 20, true),
      nl = v.getUint16(at + 28, true),
      skip = v.getUint16(at + 30, true) + v.getUint16(at + 32, true),
      local = v.getUint32(at + 42, true),
      name = new TextDecoder().decode(new Uint8Array(buffer, at + 46, nl)).replace('.npy', ''),
      start = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true);
    let raw = buffer.slice(start, start + size);
    if (method === 8)
      raw = await new Response(
        new Blob([raw]).stream().pipeThrough(new DecompressionStream('deflate-raw')),
      ).arrayBuffer();
    const h = new DataView(raw).getUint16(8, true),
      head = new TextDecoder().decode(new Uint8Array(raw, 10, h)),
      shape = head
        .match(/\(([\d, ]*)\)/)[1]
        .split(',')
        .filter((s) => s.trim())
        .map(Number),
      type = head.match(/'descr': '([^']+)'/)[1];
    if (type === '|u1') out[name] = { shape, data: new Uint8Array(raw, 10 + h) };
    else if (type.startsWith('<U')) {
      const w = +type.slice(2),
        c = new Uint32Array(raw.slice(10 + h));
      out[name] = {
        shape,
        data: Array.from({ length: shape[0] }, (_, i) =>
          String.fromCodePoint(...c.subarray(i * w, (i + 1) * w)).replace(/\0/g, ''),
        ),
      };
    }
    at += 46 + nl + skip;
  }
  return out;
}
