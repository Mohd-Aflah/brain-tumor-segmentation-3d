// Runs the network away from the page, so the page stays responsive. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { Network, crop, paste, label } from './network.js';
let net = null;
onmessage = async ({ data: { id, scan } }) => {
  try {
    if (!net) {
      const r = await fetch(new URL('../model/weights.bin', import.meta.url));
      if (!r.ok) throw new Error('Could not load the model');
      net = new Network(new Float32Array(await r.arrayBuffer()));
    }
    const start = performance.now(),
      out = paste(label(net.run(crop(scan), undefined, (done) => postMessage({ id, done }))));
    postMessage({ id, labels: out, seconds: (performance.now() - start) / 1000 });
  } catch (e) {
    postMessage({ id, error: e.message });
  }
};
