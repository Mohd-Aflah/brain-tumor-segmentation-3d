// Turns a volume into a smooth surface (surface nets). Copyright (c) 2026 Mohammed Aflah. MIT Licence.
/** Blurs a volume a little, so surfaces come out smooth instead of blocky. */
export function blur(v, [X, Y, Z], times = 1) {
  let a = Float32Array.from(v);
  const S = [Y * Z, Z, 1],
    D = [X, Y, Z];
  for (let t = 0; t < times; t++)
    for (let ax = 0; ax < 3; ax++) {
      const b = new Float32Array(a.length),
        s = S[ax],
        n = D[ax];
      for (let i = 0; i < a.length; i++) {
        const k = Math.floor(i / s) % n;
        b[i] = (k ? a[i - s] : a[i]) * 0.25 + a[i] * 0.5 + (k < n - 1 ? a[i + s] : a[i]) * 0.25;
      }
      a = b;
    }
  return a;
}
/** Points (in grid units) and triangles of the surface where the volume crosses the level. */
export function surface(v, [X, Y, Z], level) {
  const id = new Int32Array(v.length).fill(-1),
    P = [],
    T = [],
    at = (x, y, z) => v[(x * Y + y) * Z + z],
    E = [
      [0, 1],
      [0, 2],
      [0, 4],
      [1, 3],
      [1, 5],
      [2, 3],
      [2, 6],
      [3, 7],
      [4, 5],
      [4, 6],
      [5, 7],
      [6, 7],
    ],
    g = new Float32Array(8);
  for (let x = 0; x < X - 1; x++)
    for (let y = 0; y < Y - 1; y++)
      for (let z = 0; z < Z - 1; z++) {
        let m = 0;
        for (let c = 0; c < 8; c++) {
          g[c] = at(x + (c & 1), y + ((c >> 1) & 1), z + (c >> 2)) - level;
          if (g[c] > 0) m |= 1 << c;
        }
        if (m === 0 || m === 255) continue;
        let n = 0,
          a = 0,
          b = 0,
          d = 0;
        for (const [i, j] of E)
          if (((m >> i) & 1) !== ((m >> j) & 1)) {
            const t = g[i] / (g[i] - g[j]);
            a += (i & 1) + t * ((j & 1) - (i & 1));
            b += ((i >> 1) & 1) + t * (((j >> 1) & 1) - ((i >> 1) & 1));
            d += (i >> 2) + t * ((j >> 2) - (i >> 2));
            n++;
          }
        id[(x * Y + y) * Z + z] = P.length / 3;
        P.push(x + a / n, y + b / n, z + d / n);
      }
  const quad = (a, b, c, d, flip) => {
      if (a < 0 || b < 0 || c < 0 || d < 0) return;
      flip ? T.push(a, c, b, a, d, c) : T.push(a, b, c, a, c, d);
    },
    k = (x, y, z) => id[(x * Y + y) * Z + z];
  // Every crossed edge gets a square between the four cells around it. An edge on a side of the volume gets none.
  for (let x = 0; x < X - 1; x++)
    for (let y = 0; y < Y - 1; y++)
      for (let z = 0; z < Z - 1; z++) {
        const s = at(x, y, z) > level;
        if (y && z && s !== at(x + 1, y, z) > level)
          quad(k(x, y - 1, z - 1), k(x, y, z - 1), k(x, y, z), k(x, y - 1, z), !s);
        if (x && z && s !== at(x, y + 1, z) > level)
          quad(k(x - 1, y, z - 1), k(x - 1, y, z), k(x, y, z), k(x, y, z - 1), !s);
        if (x && y && s !== at(x, y, z + 1) > level)
          quad(k(x - 1, y - 1, z), k(x, y - 1, z), k(x, y, z), k(x - 1, y, z), !s);
      }
  return { points: new Float32Array(P), triangles: new Uint32Array(T) };
}
