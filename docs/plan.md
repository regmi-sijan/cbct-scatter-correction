# Plan: X-ray scatter in simulated cone-beam CT

*Written before Stage 1. The scan settings and pass marks have not been changed since. One thing was changed before the Stage 4 run: the kernel width is chosen on the 3 validation phantoms, not on the training phantoms (see [results.md](results.md)). Two things were added before the Stage 5 run: quantum noise and 5 more test phantoms. One thing was changed before the Stage 6 run: 3 scans of each test phantom instead of 5, and 5 phantoms unlike the training set (see [roadmap.md](roadmap.md)). Status and results: [README](../README.md) and [results.md](results.md). Later ideas: [roadmap.md](roadmap.md). All stages were finished on 25 December 2026.*

**Question.** How much does scatter damage CBCT images, and how well can simple corrections and one small neural network repair them?
**Why simulation.** The true scatter is known, so each correction is tested against the truth. Everything here is simulated.

## Scan settings

| Setting | Value | Source |
|---|---|---|
| Source to axis / detector | 100 cm / 150 cm | Eldib 2023; Yan 2012 (Varian TrueBeam) |
| Tube voltage | 125 kVp (not 120) | Eldib 2023 |
| Filter | 2.7 mm Al + 0.89 mm Ti | Yan 2012 (Al assumed); Bayat 2023 |
| Detector, centred | 40 x 30 cm | Yan 2012 |
| Projections | 360 over a full turn | our choice (Eldib used 450) |
| Left out | bow-tie filter, anti-scatter grid, detector blur and lag | simplification |

A centred detector sees objects up to 26.4 cm wide. Phantoms are therefore 16 to 24 cm wide. A pelvis would need a shifted detector.

## Stages and pass marks

| Stage | Work | Pass mark |
|---|---|---|
| 1 | FDK without scatter: water cylinder with bone, fat and lung inserts. First one energy, then the full spectrum with a water beam-hardening correction. | Water within 1% and inserts within 2% of the input attenuation (one energy) |
| 2 | Narrow beam in water, GEANT4 against NIST, 30 to 150 keV | Within 2%; statistical error below 0.5% |
| 3 | Scatter from GEANT4 at 16 angles on 1 cm pixels, then smooth and interpolate | Against a denser reference: root-mean-square image change below 5 HU |
| 4 | No correction; constant subtraction; kernel. Settings fitted on training phantoms only. | Runs on all test phantoms; errors reported, good or bad |
| 5 | Small U-Net: projection in, scatter out. 16 training, 3 validation, 5 test phantoms; all views and flipped copies of a phantom stay in one group. | Beats the kernel by more than the uncertainty, or it is dropped |
| 6 | All methods on the same 5 unseen phantoms, 5 seeds each | HU error, uniformity and CNR with uncertainties, plus failure cases |
| 7 | README, figures, tests, 2-page technical note | Fresh install reproduces the main table |

## Three choices that matter

1. **The reference image is the scatter-free scan with the same beam-hardening correction.** Beam hardening also makes a dark centre ("cupping"). Without this reference we would blame scatter for it.
2. **The Stage 3 shortcut has published support.** Bootsma 2013 found that sampling scatter every 25 degrees and 5 cm is enough. We use 22.5 degrees (16 angles) and 1 cm. Wang 2018 used 48 angles for patients on a couch, so 16 may be too few for less simple objects; Stage 3 tests this. The 5 HU mark also follows Wang 2018, who could not see root-mean-square errors below 5 HU.
3. **This is not a new method.** Nomura 2019 already trained a network on GATE scatter and beat a kernel method. Our contribution is a small, open, repeatable comparison with uncertainties and failure cases.

## Computing time

GEANT4 needs about 2.6 to 3.5 hours for Stages 2 to 6 on 2 CPU cores, plus start-up time. Clean speed tests ranged from 196,241 to 268,936 photons per second. Stage 2 takes under a minute of this: 7 energies with 1 million photons each, for a statistical error near 0.12%. Each projection will be saved as it finishes, so a run can stop and restart.

## Main risks

- Scatter noise too high: use more photons for the test phantoms.
- Phantoms of 16 to 24 cm may show only small differences between methods. Bayat 2023 saw this in 20 cm phantoms on a real machine with a grid, and Wang 2018 found that a kernel method already did well for head scans. Ours has no grid, so scatter is stronger, but this must be checked in Stage 3.
- CNR may not improve. In theory, perfect scatter removal restores contrast but raises noise by the same factor (Rührnschopf 2011). We report CNR either way.
- 16 training phantoms may be too few. If the network fails, that is reported.
- The simulated detector is ideal, so results will not transfer directly to a real machine.

References and what each paper was used for: [reading_notes.md](reading_notes.md).
