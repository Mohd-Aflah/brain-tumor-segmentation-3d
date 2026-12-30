# 3D Brain Tumor Segmentation

A 3D neural network outlines brain tumours in MRI scans, in the browser, and shows how closely it matches the doctors' outlines. For learning only.

![A scan with the network's outline in 3D](docs/pictures/scan.png)

**Live:** https://brain.aflah.xyz/ · **Documentation:** https://brain.aflah.xyz/documentation/ · **Paper:** [docs/PAPER.md](docs/PAPER.md)

| What the network missed and marked wrongly, dark theme | Overlap and volume on 24 test patients | Documentation in the site |
|---|---|---|
| ![What the network missed and marked wrongly, dark theme](docs/pictures/mistakes-dark.png) | ![Overlap and volume on 24 test patients](docs/pictures/accuracy.png) | ![Documentation in the site](docs/pictures/documentation.png) |

## Features

- The tumour in 3D inside a glass brain, split into swelling, inactive core and active edge
- The network reads a whole scan on your own device in a few seconds
- Switch between the network's outline and the doctors' outline
- Mistakes shown point by point: what the network missed and what it marked wrongly
- Tumour volume from the network and from the doctors for all 24 test patients
- Slices from three directions, in four kinds of MRI
- Volume and overlap for each part
- Four example patients, including the network's worst result
- Nothing loaded from other sites

## Run it

It is a static site, so any web server works:

```bash
npx serve .
```

Then open the address it prints.

## Test it

```bash
npm test
```

The tests run the network on the four example patients and compare the results with those recorded after training. They also check the 3D surfaces.

## How it works

![Architecture of 3D Brain Tumor Segmentation](docs/architecture.svg)

The network is a small 3D U-Net with 62,172 numbers. It was trained on 84 patients. Another 12 patients were used to choose the best training pass. It was then scored once on 24 patients it had never seen:

| Part | Average overlap | Middle patient | Worst patient |
|---|---|---|---|
| Whole tumour | 84% | 87% | 57% |
| Core (inactive and active parts) | 68% | 80% | 3% |
| Active edge | 65% | 77% | 0% |

Overlap is the Dice score. 100% is a perfect match with the doctors' outline.

## Limits

- **Not a medical device.** Never use it to make a decision about a real person
- Results differ a lot between patients. The example patient BRATS_169 scores 0% for the active edge: the doctors' outline has no active edge there, but the model marks 108 points as active
- In three of the four examples it marks more than half of the inactive core as active tumour
- 24 test patients is a small number, so the averages are rough
- Scans were shrunk to 3 mm per point, so small details are lost
- Every scan in the data contains a tumour. It was never tested on healthy brains
- It shows the four example patients only and cannot open your own scans

## Documentation

| Page | What it answers |
|---|---|
| [Overview](https://brain.aflah.xyz/documentation/overview/) | What the network outlines, and how well it did on 24 patients it had never seen. |
| [Run and test it](https://brain.aflah.xyz/documentation/run/) | Start it on your computer and check it against the recorded results. |
| [Training and data](https://brain.aflah.xyz/documentation/training/) | How the patients were divided, and how to train the network again in a browser. |
| [Code](https://brain.aflah.xyz/documentation/code/) | Where everything is. |
| [Limits](https://brain.aflah.xyz/documentation/limits/) | What it must not be used for, and where it goes wrong. |
| [Research paper](https://brain.aflah.xyz/documentation/paper/) | Question, method, data, results, failures and references. |

The pages are built from this file and [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) by `node site/build.mjs`, and the tests fail when they are out of date.

## Credits

- Typeface [Public Sans](https://github.com/uswds/public-sans), SIL Open Font Licence, and icons from [Phosphor](https://phosphoricons.com), MIT
- Scans and outlines: [Medical Segmentation Decathlon](http://medicaldecathlon.com), Task 01, from the BraTS challenge, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The scans here were shrunk to 3 mm
- The files in `samples/` and `model/` are shared under the same CC BY-SA 4.0 licence. The MIT licence covers the code only
- 3D drawing: [Three.js](https://threejs.org), MIT licence (`vendor/THREE-LICENSE`)

## Support

Questions or bugs: [support@aflah.xyz](mailto:support@aflah.xyz)

## Licence and copyright

Copyright © 2026 Mohammed Aflah ([aflah.xyz](https://aflah.xyz)). Released under the [MIT Licence](LICENSE). Third-party parts keep their own licences.
