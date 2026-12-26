# Roadmap

All planned stages are done. This page lists ideas for later. Nothing in the lists below has been done yet. Finished stages are in [results.md](results.md).

## Physics checks

| Idea | Why | What it needs |
|---|---|---|
| Repeat Stage 2 for bone, fat and lung | Only water has been tested in GEANT4 | A small change to the Stage 2 script |
| Check the direction of scattered photons | NIST attenuation cannot test this, and scatter correction depends on it | A thin target and theory or published data to compare with |
| Find the reason for the 30 keV difference | It is small but real | The cross-section tables of both sources |

## A more realistic scanner

| Idea | Why | What it needs |
|---|---|---|
| Body-sized phantoms with a shifted detector | [Bayat 2023](https://doi.org/10.1002/mp.16681) saw small differences between methods in 20 cm phantoms and much larger ones in body-sized phantoms with bone | A second scan geometry and more photons |
| Anti-scatter grid and bow-tie filter | Real scanners often have both, and both change the scatter | New volumes in the simulation |
| Detector blur, lag and electronic noise | The present detector is ideal | A detector model with published values |

## Better corrections

| Idea | Why | What it needs |
|---|---|---|
| Train the network on more kinds of phantoms: rings, large lungs, shifted and larger bodies | In Stage 6 the network failed on 3 of 5 phantoms unlike the training set | New GEANT4 scans, and new test phantoms that are again unlike the new training set |
| Adaptive kernels, as in [Sun and Star-Lack 2010](https://doi.org/10.1088/0031-9155/55/22/007) | They follow the object better than one fixed kernel. In Stage 4 the fixed kernel gave too little scatter behind the middle of small phantoms and slightly too much behind large ones. | The full paper, and credit to it |
| Noise reduction after scatter removal | In theory, removing scatter also raises the noise ([Rührnschopf 2011](https://doi.org/10.1118/1.3599033)) | A noise model, and a test that detail is not lost |
| Warning when a scan is unlike the training set | The network gives an answer for every phantom, also where it fails | A test on phantoms where we know that it fails |

## New questions

| Idea | Why | What it needs |
|---|---|---|
| Breathing motion | It is a main problem in lung imaging. Ideas can come from the author's MRI project, [mri-radial-motion-recon](https://github.com/regmi-sijan/mri-radial-motion-recon). | A moving phantom and projections sorted by breathing phase |
| Test on public measured data | Simulation alone cannot prove that a method works on a real scanner | A public data set with a clear licence. No private patient data. |

## Software

| Idea | Why | What it needs |
|---|---|---|
| Run the tests on GitHub after every change | Errors show up at once | A GitHub Actions file. The GEANT4 test would be skipped there to save time. |
| Faster scatter simulation | Scatter needs many photons | GATE 10 offers a scatter-splitting method. It has not been tried here. |
| Test the install on macOS and Windows | Only Linux has been tested | Access to both systems and about 10 GB of free space |

## Changes to the plan, for the record

- **Phantom size:** 16 to 24 cm. Stage 3 showed clear damage at this size.
- **Quantum noise:** a published thorax protocol, 125 kVp and 270 mAs per scan (Stage 5).
- **Number of test phantoms:** 10 instead of 5, because 5 could not separate the kernel from the constant in Stage 4.
- **GEANT4 time in Stage 6:** 3 scans of each test phantom instead of 5, and 5 phantoms unlike the training set.
