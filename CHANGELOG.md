# Changelog

All notable changes to this project are written down here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No numbered version has been released yet, so the earlier entries are grouped by the date of their commits.

## [Unreleased]

### Fixed

- A surface that came within one point of the low side of the volume was left open on that side. `src/surface.js` now closes it. The four example tumours come out the same as before. The glass brain gains a few triangles at its lowest slice

### Added

- Tests for the convolution against a plain version of it, for scaling, for the box that the network reads, for the choice of class and for overlap (`test/network.test.js`)
- Tests for blurring and for surfaces (`test/surface.test.js`)
- Tests that check the figures in `README.md` and `docs/PAPER.md` against the model and the four example patients (`test/texts.test.js`)
- Tests for reading the scans file and for the learning rate (`test/training.test.js`)
- A test that the page has every element the script looks up (`test/page.test.js`)
- `CHANGELOG.md`, `CONTRIBUTING.md` and `SECURITY.md`

### Changed

- The files table in the documentation names the `test/` folder, not one test file

## 2026-12-31

### Changed

- The project has its own look and new pictures
- The limits in the README were brought in line with the recorded results: BRATS_169 and the inactive core are now described with their counts

## 2026-12-30

### Added

- A research paper about the project, `docs/PAPER.md`, linked from the documentation
- Documentation pages inside the site, built from `README.md` and `docs/` by `site/build.mjs`

### Changed

- The site was rebuilt as a tool with its documentation inside
- The results table has a header from the start
- The code check is told which pages are generated

## 2026-12-29

### Added

- 3D brain tumour segmentation with a small U-Net trained on MRI scans: the network in plain JavaScript, the page, the training code, the trained model and four example patients
- Tests on every push
- The project's own address, brain.aflah.xyz

### Changed

- The code was formatted with Prettier

### Fixed

- The training page checks the TensorFlow.js file against its hash
- Loading errors on the page are caught
