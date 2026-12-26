# Results

All results are **simulated**. Every number comes from a script in this repository and is saved as JSON in `results/`.
All stages are done. A 2-page summary is in [technical_note.pdf](technical_note/technical_note.pdf).

| Stage | Pass mark | Result | Passed? |
|---|---|---|---|
| 1. Reconstruction without scatter | Water within 1%, rods within 2% | Largest error 0.021% | Yes |
| 2. GEANT4 against NIST | Within 2%, statistical error below 0.5% | Largest difference 0.72%, largest statistical error 0.17% | Yes |
| 3. Shortcut for the scatter | RMS image change below 5 HU | RMS 1.8 HU with scatter left in, 3.5 HU with scatter removed | Yes |
| 4. Simple corrections | Runs on all test phantoms, errors reported | RMS error 174 HU without correction, 36 HU with a constant, 21 HU with a kernel | Yes |
| 5. Small neural network | Beats the kernel by more than the uncertainty, or it is dropped | RMS error 11 HU against 22 HU; gain 11.5 HU, 95% interval 7.6 to 15.5 | Yes, kept |
| 6. Final comparison | HU error, uniformity and CNR with uncertainties, plus failure cases | 10 test phantoms: network best, RMS error 11 HU against 23 HU for the kernel. 5 phantoms unlike the training set: the network fails on 3 | Yes |
| 7. Fresh install | Repeats the main table | All 4,828 numbers of the Stage 6 comparison are identical | Yes |

## Stage 0: tool check

These numbers show that the tools work. They are not research results.

| Check | Result |
|---|---|
| Spectrum (SpekPy), 125 kVp | Mean energy 64.4 keV, first half-value layer 7.97 mm Al |
| Reconstruction (RTK) of a uniform sphere | Error -0.005% in the centre, +0.014% near the edge |
| Unscattered beam through 20 cm of water, GEANT4 divided by Beer-Lambert | 1.01 ± 0.04 (1 million photons), 0.99 ± 0.03 (2 million) |
| Scatter-to-primary ratio in the middle of the detector, 20 cm water cylinder | 0.76 ± 0.04 by photon count, 0.64 by energy |
| PyTorch on a made-up blur task | Test error fell from 0.0565 to 0.0011 in 300 steps |

The scatter-to-primary ratio is a first look from one short run. Stage 3 measures it properly.

Files: [tool_check.json](../results/stage0/tool_check.json), [pytorch_check.json](../results/stage0/pytorch_check.json).

## Stage 1: reconstruction without scatter

**Question.** If there is no scatter, do we get the right attenuation back?

**Method.** The phantom is a 20 cm water cylinder with a bone, a fat and a lung rod, each 2.8 cm wide. The scan has 360 projections, no scatter and no noise. RTK reconstructs it with FDK.

![Stage 1 figure](../results/stage1/stage1_reconstruction.png)

*Simulated. Left: reconstructed slice. Middle: error at 60 keV and the pass limits. Right: HU from the centre to the edge of a plain water cylinder at 125 kVp.*

**Result at one energy (60 keV). Passed.**

| Material | Input (per mm) | Reconstructed (per mm) | Error | Limit |
|---|---|---|---|---|
| Water | 0.02059 | 0.02059 | +0.021% | 1% |
| Fat | 0.01875 | 0.01875 | -0.012% | 2% |
| Lung | 0.00534 | 0.00534 | +0.008% | 2% |
| Bone | 0.06045 | 0.06045 | +0.002% | 2% |

**Result with the full 125 kVp spectrum.** No pass mark was set for this part.

- Low-energy photons are absorbed first, so the beam gets harder on its way. This darkens the middle of the image. It is called cupping.
- Without correction, a plain water cylinder shows 2.5% cupping. There is no scatter here, so this is beam hardening alone.
- The water correction brings it to -0.1%.

| Material | HU at 60 keV | HU at 125 kVp, water-corrected |
|---|---|---|
| Water | 0 | 0 |
| Fat | -89 | -78 |
| Lung | -741 | -740 |
| Bone | 1936 | 1466 |

Bone differs because its attenuation changes with energy in another way than water does. The correction fits only water. Both bone values are right for their beam. So the reference image in later stages must be the scatter-free 125 kVp image, not the 60 keV values.

**Assumption checked: the anode angle.** We assume 14 degrees. If the real angle were between 8 and 20 degrees, water behind 20 cm of water would read between -4.5 and +2.6 HU instead of 0.

**What this does not show.** The scan data are exact and free of noise, so small errors are expected. This stage tests the geometry, the scaling and the reconstruction. It does not test the physics.

Files: [stage1.json](../results/stage1/stage1.json), [anode_angle.json](../results/stage1/anode_angle.json). Scripts: `stage1_reconstruction.py`, `stage1_check_anode_angle.py`.

## Stage 2: GEANT4 against NIST

**Question.** Does GEANT4 remove the right number of photons from the beam?

**Method.** A thin beam of one energy crosses 10 cm of water. The fraction T that passes without interacting gives the attenuation: μ = -ln(T) / thickness. There are 1 million photons per energy, in 4 runs with different seeds. The physics list is `G4EmStandardPhysics_option4`. The reference is the NIST table for water. It includes coherent scattering, as our count does.

![Stage 2 figure](../results/stage2/stage2_narrow_beam.png)

*Simulated. Left: mass attenuation of water. Right: difference from NIST with one standard error; the grey band is the pass range.*

**Result. Passed at all 7 energies.** Mass attenuation is in cm²/g. Errors are one standard error from counting.

| Energy (keV) | NIST | GEANT4, unscattered photons | Difference from NIST | GEANT4, all photons, wide detector |
|---|---|---|---|---|
| 30 | 0.3756 | 0.3783 | +0.72% ± 0.17% | 0.2941 |
| 40 | 0.2683 | 0.2679 | -0.15% ± 0.14% | 0.1770 |
| 50 | 0.2269 | 0.2266 | -0.15% ± 0.13% | 0.1306 |
| 60 | 0.2059 | 0.2057 | -0.09% ± 0.13% | 0.1074 |
| 80 | 0.1837 | 0.1836 | -0.05% ± 0.12% | 0.0851 |
| 100 | 0.1707 | 0.1704 | -0.19% ± 0.12% | 0.0736 |
| 150 | 0.1505 | 0.1504 | -0.06% ± 0.12% | 0.0597 |

**The 30 keV point.** Its difference is about 4 times its statistical error. So it was repeated in four ways:

| 30 keV, repeated with | Difference from NIST |
|---|---|
| New random seeds | +0.40% ± 0.17% |
| Half the water (5 cm) | +0.60% ± 0.13% |
| Livermore physics list | +0.68% ± 0.17% |
| Penelope physics list | +0.59% ± 0.17% |

Every repeat is above NIST, so this is not chance. The three physics lists agree within their errors. A likely reason is a small difference between the cross-section tables of GEANT4 and NIST. This was not tested. It matters little here: energies up to 35 keV give 1.9% of the detector signal in the open beam, and 0.1% behind 20 cm of water.

**A first look at the scatter problem.** The last column of the first table counts all photons on a wide detector. At 60 keV the water then seems to attenuate only 0.107 instead of 0.206 cm²/g. The extra photons are scatter.

**What this does not show.** It does not test the direction or the energy of scattered photons. It covers only water. Bone, fat and lung were not tested in GEANT4.

Files: [stage2.json](../results/stage2/stage2.json), [check_30kev.json](../results/stage2/check_30kev.json). Scripts: `stage2_narrow_beam.py`, `stage2_check_30kev.py`.

## Stage 3: scatter

**Questions.** How strong is the scatter? What does it do to the image? Can we simulate it at only 16 angles?

**Method.**

1. The primary (photons that did not interact) comes from exact ray tracing, as in Stage 1.
2. The scatter comes from GEANT4. Every photon that interacted before it reached the detector counts as scatter.
3. The scatter images have 1 cm pixels. They are smoothed (25 mm Gaussian) and interpolated to all 360 angles.
4. Primary and scatter are added. Then every scan gets the same water correction and the same reconstruction.

![Stage 3 figure](../results/stage3/stage3_scatter.png)

*Simulated, no quantum noise. Top: detector signal behind a 20 cm water cylinder, and one slice without and with scatter. Bottom: HU from the centre to the edge of the water cylinder, HU error of each material, and the test of the shortcut.*

### How strong is the scatter?

- Behind the middle of a 20 cm water cylinder, the scatter-to-primary ratio is 0.61 ± 0.01 (by energy). So 38% of the signal there is scatter.
- The scatter itself is weak and nearly flat: about 1.3% of the open beam. It matters in the middle because the primary is almost as weak there, about 2% of the open beam.
- With rods in the water, the ratio in the middle changes with the angle, from 0.48 to 0.97. It is highest when the bone rod is in the way and lowest when the lung rod is. The highest single pixel has 1.3.

### What does it do to the image?

**Plain water cylinder.** The centre reads -184 HU instead of 0. Cupping rises from -0.1% to 14.6%.

**Phantom with rods.** The RMS error inside the phantom is 149 HU.

| Region | HU without scatter | HU with scatter | Error (HU) |
|---|---|---|---|
| Water, centre | -1 | -186 | -185 |
| Water, 6 cm from the centre | 0 | -119 | -119 |
| Fat | -78 | -174 | -95 |
| Lung | -740 | -657 | +83 |
| Bone | 1466 | 776 | -690 |

Scatter also takes away contrast. Contrast here is the HU difference between a rod and the water at the same distance from the centre.

| Rod | Contrast without scatter (HU) | Contrast with scatter (HU) | Contrast lost |
|---|---|---|---|
| Fat | -79 | -55 | 30% |
| Lung | -740 | -539 | 27% |
| Bone | 1466 | 894 | 39% |

[Siewerdsen and Jaffray 2001](https://doi.org/10.1118/1.1339879) measured a ratio above 1 and nearly 20% cupping for an object as large as a pelvis. Our phantom is smaller, so lower values are expected. This is only a rough comparison.

### Does the shortcut work? Passed.

The shortcut uses 16 angles with 3 million photons each. The denser simulation uses 36 angles with 10 million each. The rule was fixed before the run: the RMS image change must be below 5 HU in both cases. RMS means root-mean-square: a typical size of the change over the whole phantom, not the largest one.

| Case | RMS change by the shortcut | Limit | RMS noise of the denser simulation | 99% of voxels change by less than | Largest change of one voxel |
|---|---|---|---|---|---|
| Scatter left in the scan | 1.8 HU | 5 HU | 0.8 HU | 5.5 HU | 8 HU |
| Scatter removed with the shortcut | 3.5 HU | 5 HU | 1.4 HU | 12.5 HU | 20 HU |

The pass mark is about the RMS change only. In single places the change is larger than 5 HU. These numbers include the noise of both simulations.

**Effect of the smoothing.** Both simulations use the same 25 mm smoothing, so this test cannot see an error from the smoothing itself. It was checked against 10 mm smoothing. The RMS change is 1.8 HU (scatter left in) and 2.1 HU (scatter removed), after the noise is taken out. Together with the shortcut this gives an RMS change of 2.6 and 4.1 HU. This is still below the limit.

This smoothing check was added after the run. It is not part of the pass mark.

**What this means for later stages.** The simulated scatter is itself uncertain. For the whole phantom, the shortcut and the smoothing together change the image by about 4 HU (RMS). For single voxels we know only the effect of the shortcut: up to 20 HU. The smoothing can add to that, but its effect on single voxels was not measured, because there it cannot be separated from the noise. So very small differences between corrections should not be taken too seriously.

### Check: does GEANT4 agree with ray tracing?

GEANT4 also counted the primary. Behind the phantom it gives 0.6% more primary than ray tracing (statistical error 0.02%). The two use different attenuation tables. That is the likely reason, but it was not tested. It does not enter the scan, because the primary comes from ray tracing. Both use the same rotation of the phantom: the chi-square per pixel is 0.99, and it would be 30 if the phantom were mirrored.

### What this does not show

- There is no quantum noise yet, so noise and contrast-to-noise ratio cannot be judged.
- The shortcut was tested on one phantom. A larger or less regular object may need more angles.
- Everything around the phantom is vacuum. There is no table, no grid and no bow-tie filter.
- The scatter was not compared with a measurement.
- No correction was tested in this stage. "Scatter removed" above uses the known scatter. No real correction has that.

Files: [stage3.json](../results/stage3/stage3.json), [scatter_views.npz](../results/stage3/scatter_views.npz) (the GEANT4 images). Scripts: `stage3_simulate.py` (needs GATE), `stage3_scatter.py` (does not).

## Stage 4: simple corrections

**Question.** How much of the damage can simple methods repair?

**The three methods.** A correction sees only the measured signal, never the true scatter.

| Method | What it does | Settings from the fit |
|---|---|---|
| No correction | Nothing | |
| Constant | Subtracts the same scatter value everywhere | 0.98% of the open beam |
| Kernel | Takes the scatter made along a ray as proportional to I x (-ln I), where I is the measured signal. Spreads it with a wide Gaussian and subtracts it. | Width 250 mm (standard deviation), strength 0.32 |

The kernel idea and its source term are from [Ohnesorge 1999](https://doi.org/10.1007/s003300050710) and patent [US 5,666,391](https://patents.google.com/patent/US5666391). The Gaussian shape and the fit are our own choice. No method may remove more than 90% of the signal, a limit taken from [Wang 2018](https://doi.org/10.1002/mp.12849).

**The phantoms.** 24 made-up water cylinders, 16 to 24 cm wide, with 2 to 5 rods. Every phantom has at least one bone rod.

**Rules, fixed before the run.** The settings are fitted on 16 training phantoms. The kernel width is chosen on 3 validation phantoms. The 5 test phantoms are used only for the final comparison. The reference is the scatter-free image with the same beam-hardening correction.

![Stage 4 figure](../results/stage4/stage4_corrections.png)

*Simulated, no quantum noise. Top: HU error of one test phantom (B bone, L lung, F fat). Bottom: true and estimated scatter in one view, RMS error of each test phantom on a logarithmic scale, and mean error by material.*

**Result. Pass mark met:** every method ran on all 5 test phantoms, and all errors are reported here.

| Method | RMS error, mean ± standard deviation of the 5 phantoms | Lowest to highest RMS error | Largest error of one voxel |
|---|---|---|---|
| No correction | 174 ± 40 HU | 113 to 223 HU | 989 HU |
| Constant | 36 ± 15 HU | 13 to 50 HU | 232 HU |
| Kernel | 21 ± 4 HU | 14 to 24 HU | 150 HU |

RMS means root-mean-square: a typical size of the error over the whole phantom, not the largest one.

| Test phantom | Rods | No correction (RMS HU) | Constant (RMS HU) | Kernel (RMS HU) | Noise of the true scatter (RMS HU) |
|---|---|---|---|---|---|
| 16.8 cm | 3 bone, 1 lung, 1 fat | 223 | 45 | 23 | 6 |
| 18.3 cm | 1 bone, 3 fat, 1 lung | 113 | 43 | 22 | 2 |
| 19.3 cm | 2 bone, 3 lung | 181 | 50 | 23 | 4 |
| 20.9 cm | 1 bone, 1 fat | 168 | 32 | 14 | 5 |
| 23.9 cm | 1 bone, 1 lung | 183 | 13 | 24 | 6 |

The last column is the image error that comes only from the limited number of GEANT4 photons. An error near this size cannot be told apart from noise.

| Mean HU error | No correction | Constant | Kernel |
|---|---|---|---|
| Water | -96 | -18 | -10 |
| Fat | -83 | -18 | -8 |
| Lung | +88 | +18 | +9 |
| Bone | -695 | -127 | -42 |

These are averages over the test phantoms. Errors with opposite signs partly cancel.

### What we learn

- **Both corrections help a lot.** The constant already removes most of the damage. On average it lowers the RMS error by 137 HU (95% interval 85 to 190).
- **The kernel is better than the constant on 4 of 5 phantoms.** On these 4 its RMS error is 22 HU lower on average. On the fifth it is 11 HU higher. Over all 5 phantoms the mean gain is 15 HU, but its 95% interval goes from -4 to 34 HU and includes zero. With 5 phantoms this is not proven.
- **Bone stays the hardest part.** After the kernel, its error is between -111 and +71 HU, depending on the phantom. Without correction it is between -914 and -516 HU.

### Where it fails

**The largest phantom (24 cm).** Here the constant is better than the kernel: 13 against 24 HU. With the kernel, bone reads 71 HU too high. So the kernel removes too much where the beam is weakest.

**The reason is not known.** One idea is the phantom size. Small phantoms (under 18 cm) send more scatter to the middle of the detector, 1.29% of the open beam. Large ones (22 cm or more) send 0.97%. Both corrections have one fixed strength for all sizes:

| Training and validation phantoms | Constant | Kernel |
|---|---|---|
| Estimated / true scatter behind the middle, small phantoms (under 18 cm) | 0.77 | 0.87 |
| Estimated / true scatter behind the middle, large phantoms (22 cm or more) | 1.01 | 1.05 |
| RMS line error over the whole detector, small phantoms | 0.048 | 0.033 |
| RMS line error over the whole detector, large phantoms | 0.053 | 0.043 |

But size alone does not explain the failure. Over the whole detector, the kernel has the smaller error in all 19 training and validation phantoms, also in the large ones. The numbers in the last two rows are RMS errors of the line integrals, -ln(signal). The error of the test phantoms above is measured in the image instead, so the two are not the same measure. We have not found out why the constant wins on this one phantom. Nothing was tuned after seeing the test phantoms.

### What this does not show

- There is no quantum noise yet, so contrast-to-noise ratio cannot be judged.
- 5 test phantoms are few. Stage 5 adds 5 more.
- All phantoms are round and made of the same four materials. The test phantoms come from the same recipe as the training phantoms.
- The true scatter comes from the 16-angle shortcut of Stage 3, with its own error.
- The kernel is a simple one. Better published kernels exist, for example [Sun and Star-Lack 2010](https://doi.org/10.1088/0031-9155/55/22/007).

Files: [stage4.json](../results/stage4/stage4.json), [phantoms.json](../results/stage4/phantoms.json), [scatter_views.npz](../results/stage4/scatter_views.npz). Scripts: `stage4_simulate.py` (needs GATE), `stage4_corrections.py` (does not).

## Stage 5: small neural network

**Question.** Does a small neural network do better than the kernel?

**The network.** A small U-Net with 118,625 weights. The input is the logarithm of the measured signal in one view, on 1 cm pixels. The output is the scatter in that view. The idea is not new: see [Maier 2019](https://doi.org/10.1002/mp.13274) and [Nomura 2019](https://doi.org/10.1002/mp.13583). The U-Net is from [Ronneberger 2015](https://doi.org/10.1007/978-3-319-24574-4_28).

**Quantum noise is new in this stage.** It follows a published thorax protocol, 125 kVp and 270 mAs per scan ([Arsenault 2025](https://doi.org/10.1002/acm2.70060), table 1). SpekPy turns this into about 749,000 photons per mm² of the detector in each projection, without a phantom. Every method gets the same noisy signal.

**Rules, fixed before the run.**

1. The network is trained on the 16 training phantoms of Stage 4. It minimises the same error as the fit of the kernel.
2. The 3 validation phantoms choose the moment to stop.
3. 5 networks are trained from different random starts. The score of a phantom is the mean of their 5 RMS errors, so no lucky network is picked.
4. The test set has 10 phantoms: the 5 of Stage 4 and 5 new ones from the same recipe.
5. The constant and the kernel keep their Stage 4 settings.
6. The network is kept only if the 95% interval of its gain over the kernel stays above zero.

**How the error is measured.** Each method estimates the scatter from the noisy signal. The estimate is subtracted from the noise-free signal. So the main error shows the scatter correction alone. The last column of the first table shows the error with the noise in the image.

![Stage 5 figure](../results/stage5/stage5_network.png)

*Simulated. Top: HU error of one test phantom (B bone, L lung), and the scatter in one view. Bottom: RMS error of each test phantom, gain of the network over the kernel, and the validation error during training. The errors are measured without the quantum noise in the image. Maps and scatter line: first network only.*

**Result. The network is kept.** Its RMS error is lower than that of the kernel on all 10 test phantoms. The mean gain is 11.5 HU, with a 95% interval of 7.6 to 15.5 HU.

| Method | RMS error, mean ± standard deviation of the 10 phantoms | Lowest to highest RMS error | Largest error of one voxel | Bone error, lowest to highest | RMS error with quantum noise in the image (network: first of the 5 only) |
|---|---|---|---|---|---|
| No correction | 170 ± 45 HU | 104 to 244 HU | 989 HU | -914 to -497 HU | 171 HU |
| Constant | 33 ± 12 HU | 13 to 50 HU | 232 HU | -203 to +63 HU | 41 HU |
| Kernel | 22 ± 6 HU | 14 to 35 HU | 180 HU | -127 to +71 HU | 32 HU |
| Network | 11 ± 8 HU | 5 to 32 HU | 166 HU | -57 to +99 HU | 25 HU |

| Test phantom | Rods | No correction | Constant | Kernel | Network | Noise of the true scatter |
|---|---|---|---|---|---|---|
| 16.0 cm (new) | 1 bone, 1 fat | 104 | 40 | 25 | 5 | 2 |
| 16.8 cm | 3 bone, 1 lung, 1 fat | 223 | 45 | 23 | 9 | 5 |
| 18.3 cm | 1 bone, 3 fat, 1 lung | 113 | 43 | 22 | 9 | 3 |
| 18.5 cm (new) | 2 bone | 125 | 39 | 22 | 8 | 3 |
| 19.3 cm | 2 bone, 3 lung | 181 | 50 | 23 | 6 | 4 |
| 20.4 cm (new) | 3 bone, 1 fat | 189 | 29 | 17 | 6 | 5 |
| 20.9 cm | 1 bone, 1 fat | 168 | 32 | 14 | 11 | 5 |
| 21.2 cm (new) | 3 bone, 1 lung | 244 | 29 | 35 | 32 | 8 |
| 22.4 cm (new) | 2 bone, 1 lung, 2 fat | 173 | 15 | 20 | 12 | 6 |
| 23.9 cm | 1 bone, 1 lung | 183 | 13 | 24 | 10 | 7 |

All numbers in this table are RMS errors in HU. For the network they are the mean of the 5 networks. The last column is the error that comes only from the limited number of GEANT4 photons.

### What we learn

- **The network can follow the shape of the scatter.** In the view shown in the figure, the true scatter has a flat top with a small dip. The network follows it. The kernel is one wide hump.
- **All 5 networks beat the kernel on average.** Their mean errors are 10 to 12 HU. But single networks lose in 3 of 50 cases.
- **With noise in the image the gain is smaller:** 25 against 32 HU. No scatter correction can remove quantum noise. (First network only.)
- **The kernel is now better than the constant too.** Over 10 phantoms the mean gain is 11 HU, with a 95% interval of 1 to 21 HU. In Stage 4, with 5 phantoms, this was not proven. This comparison was not part of the rules above. The constant still wins on 3 of 10 phantoms.

### Where it fails

**The 21 cm phantom with three thick bone rods.** The network has 32 HU RMS error, hardly better than the kernel (35) and worse than the constant (29). Bone reads 99 HU too high. This phantom also has the largest error without correction (244 HU) and the largest noise of the true scatter. We have not found out why the network fails here. Stage 6 repeats this phantom.

### What this does not show

- The test phantoms come from the same recipe as the training phantoms: round, 16 to 24 cm, the same four materials. A network can fail on objects that look different. Stage 6 tests this.
- The kernel is a simple one with one fixed strength. A better kernel might come closer.
- 5 of the 10 test phantoms were already used in Stage 4. Nothing was tuned on them, but the network was designed after the Stage 4 results were known. The gain on the 5 new ones alone is 11 HU.
- There is no electronic noise, no grid and no detector blur.
- Nothing was tested on measured data.

Files: [stage5.json](../results/stage5/stage5.json), [networks.pt](../results/stage5/networks.pt), [scatter_views.npz](../results/stage5/scatter_views.npz) (the 5 new phantoms). Script: `stage5_network.py` (needs PyTorch, no GATE).

## Stage 6: final comparison

**Question.** Which method is best on phantoms it has never seen, and where does it fail?

**Rules, fixed before the run.**

1. Nothing is trained or tuned. All methods keep their settings from Stages 4 and 5.
2. Each of the 10 test phantoms has 3 GEANT4 scans with different random seeds and new quantum noise. The 3 scans are averaged first. So there are 10 independent values, not 30.
3. The main measure is the RMS HU error, without quantum noise in the image. The best method has the lowest mean, and the 95% interval of its gain over each other method stays above zero.
4. Uniformity and contrast-to-noise ratio (CNR) are extra measures.
5. 5 more phantoms are unlike the training set. They are reported one by one and are not in any average.
6. The network fails on a phantom if its RMS error is larger than that of the kernel or of the constant.
7. All network numbers are the mean of the 5 networks, also with quantum noise in the image. Largest voxel errors are the largest of all networks and scans.

The first scan of each test phantom is the one already used in Stage 5. The plan asked for 5 scans of each phantom. Part of that time was used for the 5 unlike phantoms instead. This was decided before the run.

![Stage 6 figure](../results/stage6/stage6_comparison.png)

*Simulated. Top: HU error in the 5 phantoms unlike the training set, without quantum noise. The colours end at ±100 HU. The network maps show the first network; the RMS values are the mean of all 5. Bottom: the 10 test phantoms (points: mean of 3 scans; black: mean of the phantoms and its 95% interval), and the RMS error of the 5 unlike phantoms. Uniformity error: water near the edge minus water in the middle, without its sign.*

### 10 test phantoms from the training recipe

**Result. The network is the best method here.** Its RMS error is lower than that of the kernel on all 10 phantoms. The mean gain over the kernel is 12.2 HU (95% interval 8.3 to 16.2). Over the constant it is 23.1 HU (11.3 to 35.0).

| Method | RMS error, mean ± standard deviation of the 10 phantoms | Lowest to highest RMS error | Largest error of one voxel | Uniformity error | RMS error with quantum noise in the image |
|---|---|---|---|---|---|
| No correction | 171 ± 45 HU | 104 to 244 HU | 989 HU | 100 ± 31 HU | 171 ± 45 HU |
| Constant | 34 ± 12 HU | 15 to 50 HU | 237 HU | 19 ± 12 HU | 42 ± 7 HU |
| Kernel | 23 ± 6 HU | 15 to 38 HU | 221 HU | 18 ± 15 HU | 33 ± 9 HU |
| Network | 11 ± 8 HU | 5 to 33 HU | 170 HU | 7 ± 5 HU | 26 ± 11 HU |

**Uniformity error:** water near the edge minus water in the middle, minus the same number in the scatter-free image, without its sign. 0 is perfect. The sign tells the direction: plus means that the middle is too dark, minus that it is too bright. With the sign, the means are +100 HU (no correction), +9 HU (constant), -12 HU (kernel) and +0.4 HU (network). So the kernel leaves the middle a little too bright on average. The network is better than the kernel by 11 HU (3 to 19). The kernel is not proven better than the constant here: 1 HU (-13 to 15).

**Repeated scans change little.** The RMS error of one phantom varies by 1.4 HU (kernel) and 0.7 HU (network) between its 3 scans (standard deviation). The differences between phantoms are much larger. Single networks are worse than the kernel in 6 of 150 cases.

### Contrast and noise

| Method | Contrast of the rods, compared with the scatter-free scan | Noise in water | CNR, compared with the scatter-free scan |
|---|---|---|---|
| No correction | 66% | 13 HU | 85 ± 6% |
| Constant | 94% | 21 HU | 77 ± 8% |
| Kernel | 98% | 22 HU | 76 ± 8% |
| Network | 100% | 22 HU | 75 ± 8% |

The scatter-free scan has the same dose setting and 17 HU of noise. All numbers are means of the 10 phantoms. Contrast comes from the image without quantum noise. Noise is the added quantum noise alone, so streaks do not count as noise.

- **The corrections bring the contrast back, but not the CNR.** Subtracting the scatter does not remove its quantum noise. So the noise rises.
- **The image without correction has the highest CNR of the four.** It is 10 percentage points above the network (6 to 14). In theory, perfect scatter removal leaves the CNR unchanged ([Rührnschopf 2011](https://doi.org/10.1118/1.3599033)). Here it falls. We have not checked why.
- **The network has no proven CNR advantage over the kernel:** the kernel is 0.2 percentage points higher (-0.5 to 1.0).

### 5 phantoms unlike the training set

| Phantom | What is different | No correction | Constant | Kernel | Network | Largest error of one voxel, network | Best method | Network fails? |
|---|---|---|---|---|---|---|---|---|
| Small | 12 cm wide. Training: 16 to 24 cm | 84 | 33 | 25 | 5 | 43 | Network | No |
| Large | 26 cm wide | 192 | 87 | 82 | 86 | 956 | Kernel | Yes |
| Shifted | The body is 3 cm off centre | 138 | 47 | 25 | 10 | 74 | Network | No |
| Skull | A 6 mm bone ring. Training: solid rods only | 118 | 5 | 14 | 18 | 75 | Constant | Yes |
| Chest | Two lungs, 8.4 cm wide. Training: rods of at most 4 cm | 173 | 75 | 22 | 54 | 362 | Kernel | Yes |

All errors are in HU, from one GEANT4 scan each. The four method columns are RMS errors.

**Result. The network fails on 3 of 5.** It is best on the small and on the shifted phantom. On the chest phantom the kernel has 22 HU and the network 54. On the skull phantom even the constant (5 HU) beats the network (18). On both phantoms every single one of the 5 networks is worse than the kernel. On the large phantom all three corrections are poor (82 to 87 HU). There the network loses only narrowly, and the 5 networks differ a lot (62 to 110 HU). The network is always better than no correction.

**One of the 10 test phantoms fails too.** It is the 21 cm phantom with three thick bone rods from Stage 5. The network has 32, 33 and 33 HU in the 3 scans, and the constant 29, 32 and 32 HU. The network loses narrowly, but its large error comes back in every scan. So it does not come from the random noise of one GEANT4 scan. The kernel is worse here (38 HU on average).

### What happens in the failures

This check was added after the results were known. It describes the failures. It does not prove their reason.

| Phantom | Scatter found by the constant | By the kernel | By the network | Highest scatter-to-primary ratio | Lowest signal, of the open beam |
|---|---|---|---|---|---|
| Small | 63% | 72% | 95% | 0.3 | 6.81% |
| Large | 117% | 116% | 118% | 2.9 | 1.07% |
| Shifted | 72% | 85% | 95% | 1.0 | 2.67% |
| Skull | 98% | 94% | 110% | 0.5 | 3.01% |
| Chest | 66% | 92% | 80% | 3.2 | 1.80% |
| 21 cm test phantom, 3 bone rods | 105% | 105% | 106% | 3.5 | 1.18% |

100% means the right amount of scatter. The first three columns are for the middle 6 x 10 cm of the detector, over all views (network: mean of 5). The last two columns are for the full width of the detector (middle 6 cm of its height). In all 6 phantoms the highest scatter-to-primary ratio lies in the middle 10 cm.

- **Chest:** the network finds too little scatter, so the image stays too dark between the lungs.
- **Skull:** the network finds too much scatter.
- **Large:** all three methods find too much scatter. The lowest signal is 1.07% of the open beam. No training phantom goes below 1.21%.
- **21 cm with three bone rods:** all three methods find 5 to 6% too much. That is a small error, but the scatter there is up to 3.5 times the primary. For example, 6% of a scatter that is 3.5 times the primary is 21% of the primary.

### What this does not show

- There is only one phantom of each unlike kind. The result shows that the network can fail, not how often.
- The unlike phantoms are still simple cylinders. A patient is more different.
- The kernel also loses on some phantoms. Neither method is safe on every shape.
- The 10 test phantoms are the ones of Stage 5. This stage repeats that comparison with new scans and more measures. It is not a new set of phantoms.
- The interval of a difference covers the 10 phantoms from this recipe only.
- There is no electronic noise, no grid and no detector blur. Nothing was tested on measured data.

**Check of the simulation.** For the 5 new shapes, the primary signal from GEANT4 and from ray tracing agrees within 0.1% on average, except for the large phantom: 1.5%. There the difference is mainly at the steep edge of the phantom, in the outermost 1 cm of the detector. In that column GEANT4 gives 62.1% of the open beam and ray tracing 60.6%. With finer ray-tracing pixels (0.5 mm instead of 2.5 mm) ray tracing gives 62.3%.

Files: [stage6.json](../results/stage6/stage6.json), [failures.json](../results/stage6/failures.json), [simulation_check.json](../results/stage6/simulation_check.json), [scatter_views.npz](../results/stage6/scatter_views.npz), [pictures.npz](../results/stage6/pictures.npz) (error images of the middle slice). Scripts: `stage6_simulate.py` (needs GATE), `stage6_comparison.py` and `stage6_check_failures.py` (need PyTorch), `stage6_check_simulation.py` (needs neither).

## Stage 7: does a fresh install repeat the main table?

**Rule, fixed in the plan.** A fresh install must repeat the main table.

**What was done.** The project was cloned into an empty folder. All packages, with GATE and PyTorch, were installed new in one environment. The GEANT4 data were downloaded again. Then all tests and the full comparison of Stage 6 were run.

**Result: passed.**

- The main table is the same. All 4,828 numbers in `stage6.json` are identical to the published ones ([repeat_check.json](../results/stage7/repeat_check.json)).
- All 33 tests of that version pass in this one environment. Before, GATE and PyTorch had only been tested in separate environments.
- `tests/test_documents.py` now checks that the README and the technical note show the saved numbers. At first it covered only Stage 6. Since 25 December 2026 it covers all stages.

**What this does not show**

- The repeat used the saved GEANT4 images and the saved networks. The long simulations and the training were not repeated. Only the short GEANT4 runs inside the tests were done.
- It ran on the same kind of computer (Linux x86-64). Another processor or other package versions can change the last digits. macOS and Windows have not been tested.

Script: `stage7_check_repeat.py`. The picture at the top of the README and in the technical note: `stage7_summary_figure.py`. It only draws saved images.
