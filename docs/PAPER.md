# A 62,172-parameter 3D U-Net for brain tumour outlines at 3 mm, trained and run in a web browser

Mohammed Aflah, 2026. Technical report, not peer reviewed.

## Abstract

This report describes a small three-dimensional U-Net that outlines brain tumours in four kinds of MRI scan. The question is how much of the task is left when the network is small enough to train in a browser tab on a laptop and to run there in plain JavaScript. The network has 62,172 parameters. It works on scans shrunk to 3 mm per point. It was trained on 84 patients, chosen with 12 patients and scored on 24 other patients from Task 01 of the Medical Segmentation Decathlon. The mean Dice score was 0.838 for the whole tumour, 0.677 for the tumour core and 0.647 for the active part. The medians were 0.870, 0.795 and 0.773, and the worst patients scored 0.572, 0.029 and 0. The network finds the tumour in most patients but separates the inactive core badly. No simple baseline was measured and the test group is small. The work is a careful application of known methods, not a new method, and it is not a medical device.

## Introduction

Outlining a brain tumour by hand on MRI is slow, and experts differ. Automatic outlining is a well studied problem, and the strongest published systems use large networks, full resolution scans and strong graphics cards.

This project asks a smaller question. What can a network do if every part of the work, training included, must fit in a web browser on an ordinary laptop?

What is different here is the setting, not the algorithm:

- Training runs in a browser page with TensorFlow.js on the graphics card of a laptop.
- The finished network runs in 169 lines of plain JavaScript without a machine learning library, and the tests compare it with the scores that were recorded after training.
- The reader can see the errors of the network point by point next to the outline of the doctors, on four example patients that include the worst whole tumour result.

The layers, the loss terms, the learning rate schedule and the data all come from earlier work.

## Related work

The U-Net joins a path that shrinks the picture to a path that enlarges it again, with links between equal sizes [1]. The 3D U-Net extends this to volumes [2], and V-Net introduced a loss based on the Dice overlap for volumes [3]. nnU-Net showed that a plain U-Net with carefully chosen settings is a strong general method [4]. This project keeps the plain shape and makes it very small.

The BRATS benchmark defined the usual regions (whole tumour, core, active tumour) and compared many methods on them [5]. The scans used here reached this project through the Medical Segmentation Decathlon [6, 7].

The scoring follows the overlap measure of Dice [8]. A later consensus paper on validation warns that overlap measures behave badly for small structures and for empty references [9]. Both cases occur here and are discussed below.

## Data

| Item | Value |
|---|---|
| Source | Medical Segmentation Decathlon, Task 01, from the BraTS challenge |
| Licence | CC BY-SA 4.0 |
| Patients used | 120, picked by a shuffle with fixed seed 7 |
| Training, validation, test | 84, 12, 24 |
| Scan types | FLAIR, T1, T1 with contrast, T2 |
| Stored size | 80 x 80 x 52 points of 3 mm, one byte per point |
| Size read by the network | 56 x 64 x 52 points |

`training/prepare.py` reads only the needed files out of the archive of 7,608,266,240 bytes. It never stores the whole archive.

**Preparation.** Each scan type is scaled by the mean and spread of its own non-zero points, cut to the range from -3 to 5, averaged over blocks of 3 x 3 x 3 points and stored as one byte. The label of a block is the most frequent label inside it.

**Labels.** 0 is healthy, 1 is swelling, 2 is inactive core and 3 is active tumour. Three regions are scored: whole tumour (1, 2 and 3), core (2 and 3) and active tumour (3).

**Split.** After the shuffle the first 24 patients are the test group, the next 12 are the validation group and the rest are for training. No patient is in two groups. The test names are listed in `model/model.json`. The split was not balanced for tumour size or hospital.

## Method

**Network.** Ten convolutions in a U shape with two size reductions:

| Layer | Channels in, out | Kernel | Step |
|---|---|---|---|
| a | 4, 8 | 3 | 1 |
| b | 8, 16 | 3 | 2 |
| c | 16, 16 | 3 | 1 |
| d | 16, 32 | 3 | 2 |
| e | 32, 32 | 3 | 1 |
| f | 32, 16 | 1 | 1 |
| g | 16, 16 | 3 | 1 |
| h | 16, 8 | 1 | 1 |
| i | 8, 8 | 3 | 1 |
| o | 8, 4 | 1 | 1 |

Every layer except the last is followed by instance normalisation without learned scale [10] and by a ReLU. Enlarging repeats each point twice along each axis. The links between equal sizes add values and do not stack channels:

```
p = a(x)
q = c(b(p))
s = e(d(q))
r = g(q + enlarge(f(s)))
scores = o(i(p + enlarge(h(r))))
```

The weights start from normal random numbers with variance 2 / inputs [11], and the seed is fixed.

**Loss.** Let p be the softmax output, t the true class as 0 or 1, and w = (0.3, 1, 1.5, 1.5) the class weights. The loss is weighted cross entropy plus a soft Dice term, averaged over the three regions R:

```
CE   = - sum(w_c * t_c * log p_c) / sum(w_c * t_c)
D_R  = (2 * sum(p_R * t_R) + 1) / (sum(p_R) + sum(t_R) + 1)
loss = CE + (1/3) * sum over R of (1 - D_R)
```

Here p_R and t_R are the sums over the classes that belong to region R.

**Training.** 22 passes over 84 patients, one patient per step, so 1,848 steps. The optimiser is Adam [12] with the weights shrunk by 0.0001 times the learning rate before each step, in the manner of decoupled weight decay [13]. The learning rate rises from 0.00024 to 0.006 during the first 30 percent of the steps and then falls almost to zero along a cosine, a one-cycle schedule [14]. Gradients are scaled down together when their total length is above 1.

**Variation of the training scans.** Mirror image along the first axis with probability 0.5 and along the second with 0.2, a shift of up to 3 points along each axis, a random factor from 0.85 to 1.15 and a random offset from -0.15 to 0.15 per scan type.

**Choice of the model.** After each pass the mean Dice score of the three regions is computed on the 12 validation patients. The weights of the best pass are kept. The test patients are scored once, after training, with the JavaScript network that the page uses.

## Experiments

There is one training run. The measure for each patient and region is

```
Dice = 2 * |A and B| / (|A| + |B|)
```

where A is the outline of the network and B is the outline of the doctors. A patient is left out of a region only when both outlines are empty. When only the reference is empty, the score is 0. Volume is the number of points times 0.027 cubic centimetres.

The mean, median and worst value over the test patients were recorded, and also both whole tumour volumes of every test patient. The single Dice scores were stored only for the four example patients, so this report cannot give a standard deviation or a confidence interval for the means.

The counts per class for the example patients in the next chapter were computed for this report. They come from running the published weights on the four published scans with `src/network.js`. No new training was done.

## Results

**Overlap on the 24 test patients**

| Region | Mean Dice | Median | Worst | Patients |
|---|---|---|---|---|
| Whole tumour | 0.838 | 0.870 | 0.572 | 24 |
| Core | 0.677 | 0.795 | 0.029 | 24 |
| Active tumour | 0.647 | 0.773 | 0 | 24 |

The validation score, averaged over the three regions, was 0.736. The same average on the test patients is 0.721. The best pass was pass 22 of 22, the last one.

**Volume of the whole tumour.** Computed from the 24 pairs in `model/model.json`, the mean absolute error is 17.5 cubic centimetres and the median is 11.2. The reference volumes run from 6.9 to 219.5 cubic centimetres. The network gave a larger volume than the doctors in 14 patients and a smaller one in 10. The median relative error is 14 percent. The two smallest tumours have the largest relative errors, 80 and 72 percent.

**The four example patients**

| Patient | Whole | Core | Active | Inactive core points in the reference | Of these marked active |
|---|---|---|---|---|---|
| BRATS_147 | 0.860 | 0.886 | 0.808 | 358 | 205 |
| BRATS_361 | 0.916 | 0.883 | 0.848 | 467 | 243 |
| BRATS_169 | 0.762 | 0.029 | 0 | 1,571 | 18 |
| BRATS_373 | 0.572 | 0.767 | 0.587 | 74 | 43 |

![Overlap and volume on the 24 test patients, as the site shows them](pictures/accuracy.png)

**Failures.** In three of the four example patients more than half of the inactive core is marked as active tumour. In BRATS_169 the reference has a large inactive core and no active tumour at all. The network calls most of that core swelling (1,064 of 1,571 points) and marks 108 points as active that are not. That explains both the core score of 0.029 and the active score of 0. BRATS_373 has the smallest tumour of the test group. The network marks almost twice its volume, and its whole tumour score is the worst of all.

## Discussion

The network is useful for finding where the tumour is. The median whole tumour score of 0.870 at 3 mm shows that much of the large shape survives strong shrinking and a very small network. Telling the parts of the tumour apart is much weaker. The means of the core and the active part lie more than 0.1 below their medians, so a few patients fail badly while most do fairly well.

The core score hides a weakness. It counts inactive and active points together, so inactive core marked as active costs nothing there. Scored alone, the inactive core reaches a Dice score between 0.01 and 0.22 in the four example patients.

The best validation score came in the last pass. This suggests that training may have stopped before the network was finished, and more passes could help. This was not tested.

These scores must not be set beside published BraTS results. Those are measured at full resolution on other patients.

## Limits

- One training run with one seed. The change between runs was not measured.
- 24 test patients, without confidence intervals.
- No comparison with a simple baseline, for example a brightness threshold on FLAIR, and none with a larger network. How much the network adds over a simple rule is therefore unknown.
- Both outlines were compared at 3 mm. Errors against the original 1 mm outlines were not measured.
- Every patient in the data has a tumour. The behaviour on healthy brains is unknown.
- The hospital, the scanner, age and sex were not examined.
- Scores of the 20 test patients that are not examples were not stored one by one.

## Ethics and safe use

This is a teaching project. It is not a medical device, and it must not be used for any decision about a real person. An outline that looks sharp in 3D can still be wrong, so the site shows the missed and wrongly marked points and includes the worst whole tumour case.

The scans are public research data that were shared for reuse. The example scans and the trained weights are passed on under the licence of the data, CC BY-SA 4.0. The page shows only the four example patients and accepts no scans from visitors, so it collects no health data.

## Reproducing this work

To check the published model, run `npm test` with Node.js 22. The tests run the network on the four example patients, and compare raw scores, overlaps and volumes with the recorded values.

To train again:

1. `pip install -r training/requirements.txt`
2. `python training/prepare.py scans.npz` fetches 120 patients and writes the shrunk scans.
3. `npx serve .`, then open `/training/`, choose `scans.npz` and start. It takes about 25 minutes on a laptop with built-in graphics.
4. Put the downloaded files into `model/` and `samples/`, and run `npm test`.

All settings are in `training/net.js` and `training/train.js`. The library is TensorFlow.js 4.22.0, checked by its hash. Graphics cards round differently, so a new run can give slightly different numbers. Two things are not fixed: the version of NumPy is not pinned, and the loss and validation score of each pass are printed during training but were not saved in the repository.

## References

1. O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. 2015. https://arxiv.org/abs/1505.04597
2. Ö. Çiçek, A. Abdulkadir, S. S. Lienkamp, T. Brox, O. Ronneberger. 3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation. 2016. https://arxiv.org/abs/1606.06650
3. F. Milletari, N. Navab, S.-A. Ahmadi. V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation. 2016. https://arxiv.org/abs/1606.04797
4. F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods 18, 203-211. Published online 2020. https://doi.org/10.1038/s41592-020-01008-z
5. B. H. Menze et al. The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). IEEE Transactions on Medical Imaging 34(10), 1993-2024, 2015. https://doi.org/10.1109/TMI.2014.2377694
6. M. Antonelli et al. The Medical Segmentation Decathlon. Nature Communications 13, 4128, 2022. https://doi.org/10.1038/s41467-022-30695-9
7. A. L. Simpson et al. A large annotated medical image dataset for the development and evaluation of segmentation algorithms. 2019. https://arxiv.org/abs/1902.09063
8. L. R. Dice. Measures of the Amount of Ecologic Association Between Species. Ecology 26(3), 297-302, 1945. https://doi.org/10.2307/1932409
9. L. Maier-Hein et al. Metrics reloaded: recommendations for image analysis validation. Nature Methods 21, 195-212, 2024. https://doi.org/10.1038/s41592-023-02151-z
10. D. Ulyanov, A. Vedaldi, V. Lempitsky. Instance Normalization: The Missing Ingredient for Fast Stylization. 2016. https://arxiv.org/abs/1607.08022
11. K. He, X. Zhang, S. Ren, J. Sun. Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification. 2015. https://arxiv.org/abs/1502.01852
12. D. P. Kingma, J. Ba. Adam: A Method for Stochastic Optimization. 2014. https://arxiv.org/abs/1412.6980
13. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. 2017. https://arxiv.org/abs/1711.05101
14. L. N. Smith, N. Topin. Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates. 2017. https://arxiv.org/abs/1708.07120
