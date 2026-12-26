# cbct-scatter-correction

**How much does scattered X-ray radiation damage cone-beam CT (CBCT) images, and how well can simple corrections and one small neural network repair them?**

All results are **simulated**. No patient data are used.

![Slices of two phantoms: without scatter, with scatter, after the kernel and after the network](docs/technical_note/summary.png)

*Simulated images without quantum noise. Top: the first test phantom. Bottom: a chest-like phantom that is unlike the training set. RMS means root-mean-square, a typical size of the error. The network images show the first of 5 networks; the numbers are the mean of all 5.*

## The answer

| Method | RMS error on 10 test phantoms | Largest error of one voxel | RMS error with quantum noise in the image |
|---|---|---|---|
| No correction | 171 HU | 989 HU | 171 HU |
| Constant subtraction | 34 HU | 237 HU | 42 HU |
| Kernel | 23 HU | 221 HU | 33 HU |
| **Small neural network** | **11 HU** | 170 HU | 26 HU |

- **On phantoms like the training set, the network is best.** It beats the kernel by 12.2 HU on average (95% interval 8.3 to 16.2), on all 10 phantoms.
- **On phantoms unlike the training set, it is not safe.** It lost to a simpler method on 3 of 5: skull, chest and, narrowly, a large phantom.
- **No correction improves the contrast-to-noise ratio.** The contrast comes back, but the noise rises too.

The RMS and voxel errors leave out quantum noise unless the column says otherwise. The voxel column gives the single worst voxel.

**Read more:** [2-page technical note (PDF)](docs/technical_note/technical_note.pdf), [all results and what they do not show](docs/results.md).

## Why this project

A CBCT scanner uses a wide beam and a large flat detector. Many photons change direction inside the patient and still reach the detector. This scatter adds a false signal. The image becomes darker in the middle, loses contrast, and shows wrong HU values (the CT number scale).

On a real scanner nobody knows the exact scatter. In a simulation we do. So every correction here can be tested against the truth.

## How it works

```mermaid
flowchart TD
    S["X-ray spectrum, 125 kVp<br/>SpekPy"] --> RT
    P["Made-up phantoms<br/>water, bone, fat, lung"] --> RT
    S --> G4
    P --> G4
    RT["Scatter-free projections<br/>exact ray tracing<br/>Stage 1"] --> MIX
    N["Attenuation check against NIST<br/>Stage 2"] -.-> G4
    G4["True scatter<br/>GEANT4 through GATE 10<br/>Stage 3"] --> MIX
    MIX["Scan with scatter<br/>Stage 3"] --> COR["Simple corrections<br/>none, constant, kernel<br/>Stage 4"]
    MIX --> NET["Small neural network<br/>Stage 5"]
    NET --> R1
    COR --> R1["Water beam-hardening correction<br/>and FDK reconstruction, RTK<br/>Stage 1"]
    RT --> R1
    R1 --> CMP["Compare each corrected image<br/>with the scatter-free image<br/>Stage 6"]
    classDef done fill:#D7F0E5,stroke:#00664B,color:#111111;
    class S,P,RT,N,R1,G4,MIX,COR,NET,CMP done;
```

More detail: [docs/workflow.md](docs/workflow.md).

## Stages

| Stage | Question | Status | Main result (simulated) |
|---|---|---|---|
| 0 | Do the tools work? | Done | GATE 10, RTK, SpekPy and PyTorch pass their checks |
| 1 | Is the reconstruction right without scatter? | Passed | Attenuation within 0.03% of the input for all four materials (limits: 1% and 2%) |
| 2 | Does GEANT4 remove the right number of photons in water? | Passed | Within 0.8% of NIST from 30 to 150 keV (limit: 2%) |
| 3 | How strong is the scatter, and what does it do to the image? | Passed | Behind the middle of a 20 cm water cylinder 38% of the signal is scatter, and the centre reads 184 HU too low. Simulating 16 angles passes the test: the root-mean-square (RMS) image change is 3.5 HU (limit: 5). Single voxels change by up to 20 HU |
| 4 | How well do simple corrections work? | Pass mark met | On 5 unseen phantoms the RMS error falls from 174 HU to 36 HU with a constant and 21 HU with a kernel. The kernel is better on 4 of 5 phantoms, but not on the largest |
| 5 | Does a small neural network do better? | Yes, kept | On 10 unseen phantoms the RMS error, without the quantum noise in the image, is 11 HU with the network and 22 HU with the kernel. Mean gain 11.5 HU (95% interval 7.6 to 15.5). It hardly helps on one phantom with three thick bone rods |
| 6 | Which method is best on unseen phantoms, and where does it fail? | Passed | On 10 test phantoms the network is best: its RMS error is 12.2 HU lower than that of the kernel (95% interval 8.3 to 16.2). No correction improves the contrast-to-noise ratio. On 5 phantoms unlike the training set, the network fails on 3: large, skull and chest |
| 7 | Does a fresh install repeat the main table? | Passed | In a fresh install, the comparison of Stage 6 gives the same table. All 4,828 saved numbers are identical. The saved GEANT4 images and the trained networks were used again, not made anew |

The pass marks were set before the runs. See [docs/plan.md](docs/plan.md).

## Key figures

**GEANT4 removes the right number of photons (Stage 2)**

![Stage 2: mass attenuation of water from GEANT4 and NIST](results/stage2/stage2_narrow_beam.png)

*Simulated, 1 million photons per energy. Blue: photons that never interacted, which is what NIST tabulates. Orange: all photons on a wide detector. Scatter makes the water look less attenuating than it is. This is the problem the project studies.*

**What scatter does to the image (Stage 3)**

![Stage 3: scatter signal, image damage and test of the shortcut](results/stage3/stage3_scatter.png)

*Simulated, no quantum noise. Top: behind the middle of a water cylinder the primary is almost as weak as the scatter. The slice with scatter is darker in the middle and less even. Bottom: scatter lowers water in the centre by about 185 HU and bone by 690 HU. With only 16 simulated angles, the RMS image change stays below the 5 HU limit.*

**The network against the kernel (Stage 5)**

![Stage 5: error maps, scatter, errors of the 10 test phantoms and gain of the network](results/stage5/stage5_network.png)

*Simulated. Each method estimates the scatter from a noisy scan. The errors are measured without the quantum noise in the image. Top: HU error of one test phantom (B bone, L lung), and the scatter in one view. Bottom: RMS error of the 10 test phantoms, gain over the kernel, and validation error during training. With the noise left in the image, the RMS error is 25 HU for the first network and 32 HU for the kernel.*

**All methods, and where they fail (Stage 6)**

![Stage 6: error maps of 5 unlike phantoms, and three measures for 10 test phantoms](results/stage6/stage6_comparison.png)

*Simulated. Top: HU error in 5 phantoms unlike the training set, without quantum noise. The colours end at ±100 HU. The network maps show the first of 5 networks; the RMS values are the mean of all 5. Bottom: 10 test phantoms from the training recipe (points: mean of 3 scans; black: mean and 95% interval), and the RMS error of the 5 unlike phantoms. Uniformity error: water near the edge minus water in the middle, without its sign.*

The figures of Stages 1 and 4 are in [docs/results.md](docs/results.md).

## Quick start

You need Python 3.13. This light install takes about 2 GB. It needs no GPU, no GATE and no PyTorch.

```bash
git clone https://github.com/regmi-sijan/cbct-scatter-correction.git
cd cbct-scatter-correction
python3.13 -m venv .venv
source .venv/bin/activate                   # Windows: .venv\Scripts\activate
pip install -r requirements-light.txt
python -m pytest tests                      # checks the install, under a minute
python scripts/example.py                   # corrects one phantom, about 1 minute
```

The example prints the error of each method and saves a picture in `example_output/`.

**More installs**

```bash
pip install torch==2.16.0                   # adds the neural network
pip install -r requirements.txt             # full install: also GATE, to simulate new scatter with GEANT4
```

**Full guide: [docs/install_and_use.md](docs/install_and_use.md).** It covers Mac, Windows and Linux, your own phantom, repeating every result, using the corrections in your own code, and common problems.

Tested on Linux only. Ready-made packages also exist for Macs with an Apple chip (macOS 15 or later) and for Windows, but they have not been tried.

## What is in this repository

```
README.md                  this page
PROGRESS.md                work log: what was done and what was learned
requirements-light.txt     packages without GATE and PyTorch
requirements.txt           all packages
CITATION.cff               how to cite this work
LICENSE                    MIT licence
docs/
  install_and_use.md       how to install and use the project, step by step
  technical_note/          2-page summary: PDF, its LaTeX source and picture
  results.md               results of every stage, with limits
  workflow.md              how the parts fit together: data flow, scripts, files, conventions
  plan.md                  the plan, the scan settings with sources, and the pass marks
  reading_notes.md         the papers used, what was taken from each, and credit
  roadmap.md               possible upgrades
src/cbct_scatter/          the code: settings, materials, phantoms, scan, GEANT4 runs, corrections
scripts/                   example.py to start with, and one script per stage or check
tests/                     automated tests, also for the results on this page
results/                   the numbers (JSON), figures and saved simulation data
```

## Limits

- This is research code. It is not for clinical use.
- Everything is simulated. The detector is ideal: no blur, no lag, no electronic noise. Quantum noise is included from Stage 5 on.
- There is no bow-tie filter and no anti-scatter grid. A real scanner often has both.
- The centred detector covers objects up to 26.4 cm wide. That is smaller than a pelvis.
- The phantoms are simple cylinders, not patients.
- The network is only reliable on phantoms like the ones it was trained on, and even there it fails narrowly on one phantom in 10.
- The idea of a network trained on simulated scatter is not new. [Nomura 2019](https://doi.org/10.1002/mp.13583) did this before. This project aims to be a small, open, repeatable comparison.

## Credit

Simulation: [GATE 10](https://doi.org/10.1088/1361-6560/ae237b), based on GEANT4. Reconstruction: [RTK](https://doi.org/10.1088/1742-6596/489/1/012079), with the [FDK method](https://doi.org/10.1364/JOSAA.1.000612). Spectrum: [SpekPy](https://doi.org/10.1002/mp.14945). Reference attenuation: [NIST tables](https://physics.nist.gov/PhysRefData/XrayMassCoef/tab4.html). All papers and what was taken from each: [docs/reading_notes.md](docs/reading_notes.md).

## Author and licence

[Sijan Regmi](https://github.com/regmi-sijan). Code and documents are under the [MIT licence](LICENSE). To cite this work, see [CITATION.cff](CITATION.cff).

This project was made with the help of an AI assistant (Claude, by Anthropic). It wrote most of the code and the text and ran the simulations. The author set the question and the rules, and approved each stage before the next one began.
