// The network from src/network.js, in TensorFlow.js so it can be trained. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
// Needs the global tf. Volumes are [1, x, y, z, channels].
export const SIZE = [56, 64, 52],
  CORNER = [12, 4, 0],
  LAYERS = {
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
export function create(seed = 5) {
  const vars = {};
  let s = seed;
  for (const [k, [i, o, n]] of Object.entries(LAYERS))
    vars[k] = {
      w: tf.variable(tf.randomNormal([n, n, n, i, o], 0, Math.sqrt(2 / (i * n ** 3)), 'float32', s++)),
      b: tf.variable(tf.zeros([o])),
    };
  return vars;
}
// tf.pad has no 3D version for the graphics card. A step of 2 needs one row of zeros in front of each axis, as in src/network.js.
const front = (x) => {
  for (const ax of [1, 2, 3]) {
    const d = x.shape.slice();
    d[ax] = 1;
    x = tf.concat([tf.zeros(d), x], ax);
  }
  return x;
};
const conv = (x, l, [, , , step]) =>
    (step === 1 ? tf.conv3d(x, l.w, 1, 'same') : tf.conv3d(front(x), l.w, step, 'valid')).add(l.b),
  relu = (x) => {
    const { mean, variance } = tf.moments(x, [1, 2, 3], true);
    return x.sub(mean).div(variance.add(1e-5).sqrt()).relu();
  };
const twice = (x) => {
  const [, X, Y, Z, C] = x.shape;
  let t = x
    .reshape([X, 1, Y * Z * C])
    .tile([1, 2, 1])
    .reshape([2 * X * Y, 1, Z * C])
    .tile([1, 2, 1]);
  return t
    .reshape([4 * X * Y * Z, 1, C])
    .tile([1, 2, 1])
    .reshape([1, 2 * X, 2 * Y, 2 * Z, C]);
};
export function forward(v, x) {
  const go = (k, y) => relu(conv(y, v[k], LAYERS[k])),
    p = go('a', x),
    q = go('c', go('b', p)),
    s = go('e', go('d', q)),
    r = go('g', q.add(twice(go('f', s))));
  return conv(go('i', p.add(twice(go('h', r)))), v.o, LAYERS.o);
}
/** All weights in the order src/network.js reads them: per layer out, in, x, y, z, then the biases. */
export async function flatten(v) {
  const out = [];
  for (const k of Object.keys(LAYERS)) {
    const t = v[k].w.transpose([4, 3, 0, 1, 2]);
    out.push(await t.data(), await v[k].b.data());
    t.dispose();
  }
  const f = new Float32Array(out.reduce((a, b) => a + b.length, 0));
  let at = 0;
  for (const o of out) {
    f.set(o, at);
    at += o.length;
  }
  return f;
}
