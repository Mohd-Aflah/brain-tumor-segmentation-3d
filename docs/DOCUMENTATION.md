# 3D Brain Tumor Segmentation: documentation

## Files

| File | Purpose |
|---|---|
| `src/network.js` | The network in plain JavaScript, and the comparison with the doctors |
| `src/worker.js` | Runs it without freezing the page |
| `src/surface.js` | Turns outlines into 3D surfaces |
| `src/main.js` | The page |
| `site/` | Menu, address and chapters of the site, and `build.mjs`, which writes the documentation pages |
| `docs/PAPER.md` | The research paper: question, method, data, results, limits and references |
| `kit/` | Shared frame, typeface and icons |
| `model/` | The trained network and its test results |
| `samples/` | Four example patients |
| `training/prepare.py` | Gets the scans |
| `training/index.html` | Trains the network in the browser |
| `test/brain.test.js` | Tests |

## Training it again

1. Install Python, then run `pip install -r training/requirements.txt`.
2. Run `python training/prepare.py scans.npz`. It downloads only the patients it needs, not the whole 7 GB archive.
3. Run `npx serve .` and open `/training/`.
4. Choose `scans.npz` and start. It takes about 25 minutes on a laptop with built-in graphics. This page loads TensorFlow.js from a public server, so it needs the internet.
5. Download the finished files into `model/` and `samples/`, then run `npm test`.

Training starts from fixed random numbers, but graphics cards round differently, so your results can vary a little.

## How the data was divided

Patients were split before training: 24 for testing, 12 for choosing the best pass, and 84 for training. No patient is in two groups. The names of the test patients are in `model/model.json`.

## Data format

Each file in `samples/` holds one byte per point, 80 by 80 by 52 points of 3 mm. A scan holds four volumes in turn: FLAIR, T1, T1 with contrast, and T2. A labels file holds 0 for healthy, 1 for swelling, 2 for inactive core and 3 for active tumour.

## Support

support@aflah.xyz

Copyright © 2026 Mohammed Aflah
