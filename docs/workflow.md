# Workflow

This page shows how the parts fit together.

## 1. The main idea

1. Make a phantom. We know exactly what is inside it.
2. Compute the projections **without** scatter.
3. Simulate the **true scatter** for the same phantom.
4. Add the two. This is what a real detector would see.
5. Try to remove the scatter with each correction method.
6. Reconstruct every version in the same way.
7. Compare each image with the scatter-free image.

The reference image is the scatter-free scan with the same spectrum and the same beam-hardening correction. This matters, because beam hardening also makes the middle of the image dark. Without this reference we would blame scatter for it.

## 2. The steps

| Step | Input | What happens | Output | Code |
|---|---|---|---|---|
| Spectrum | 125 kVp, 2.7 mm Al, 0.89 mm Ti | SpekPy computes the photon energies. The detector adds up energy. | Energies and weights | `scan.tube_spectrum` |
| Phantom | Sizes and materials | Upright cylinders with rods inside | Exact path length of each ray in each material | `phantoms.py`, `materials.py` |
| Geometry | Distances 100 cm and 150 cm, 360 angles | RTK sets up the circular scan. Our rays use RTK's own matrices. | Source position and ray directions | `scan.make_geometry`, `scan.rays` |
| Scatter-free projections | Spectrum, phantom, geometry | Beer-Lambert law along every ray | Line integrals, -ln(I/I0) | `scan.project` |
| Water correction | Line integrals | Looks up the water thickness and returns the one-energy value | Corrected line integrals | `scan.water_correction` |
| Reconstruction | Line integrals | FDK in RTK | Attenuation per mm, then HU | `scan.fdk`, `scan.to_hu` |
| Physics check | Narrow beam in water | GEANT4 counts photons that never interacted | Attenuation, compared with NIST | `gate_runs.narrow_beam` |
| Scatter | Spectrum, phantom, geometry | GEANT4 at a few angles on a coarse detector, then smooth and interpolate | True scatter for every projection | `gate_runs.scan_view`, `scatter.full_scatter` |
| Simple corrections | Projections with scatter | None, constant subtraction, kernel | Corrected projections | `corrections.py`, `experiment.py` |
| Small neural network | Projections with scatter | Predicts the scatter in each view | Corrected projections | `network.py` |
| Quantum noise | Signal, dose setting | Adds the noise of the counted photons | Noisy signal | `scan.add_quantum_noise` |
| Comparison | Corrected and reference images | HU error, uniformity and contrast-to-noise ratio | Table with uncertainties, failure cases | `experiment.compare`, `cupping`, `contrast_and_noise` |

## 3. How GEANT4 separates primary and scatter

GATE 10 can mark photons that never interacted. We count them and all other photons in separate images. So every photon is sorted correctly. The counts still have statistical noise.

**Narrow beam (Stage 2).** A thin beam of one energy hits a wide slab of water in vacuum. A 1 cm detector stands 1 m behind the slab and counts the photons that never interacted. A 40 cm detector right behind the slab counts all photons.

**Full scan (Stage 3).** The simulation uses the axes of the gantry. The source and the detector stay still, and the phantom turns. The view directions come from RTK, so GEANT4 and the reconstruction use the same rotation. Everything around the phantom is vacuum, as in the ray tracing. Photons start on a small plate 60 mm behind the focal spot and all pass through the focal spot. This gives a point source that covers the detector evenly. The pattern comes from GATE's own CBCT example (test067).

## 4. Scripts and the files they write

| Command | Writes | Needs GATE | Time |
|---|---|---|---|
| `python scripts/example.py` | `example_output/`: errors and picture of one phantom | Only for `my_phantom` | about 1 minute on 2 cores |
| `python scripts/stage0_check_tools.py` | `results/stage0/tool_check.json` | Yes | not timed as a whole |
| `python scripts/stage0_check_pytorch.py` | `results/stage0/pytorch_check.json` | No, needs PyTorch | training took 3 s |
| `python scripts/stage1_reconstruction.py` | `results/stage1/stage1.json` and figure | No | 109 s on 4 cores |
| `python scripts/stage1_check_anode_angle.py` | `results/stage1/anode_angle.json` | No | not timed |
| `python scripts/stage2_narrow_beam.py` | `results/stage2/stage2.json` and figure | Yes | 67 s on 2 cores |
| `python scripts/stage2_check_30kev.py` | `results/stage2/check_30kev.json` | Yes | under 1 minute on 2 cores |
| `python scripts/stage3_simulate.py` | `results/stage3/scatter_views.npz` | Yes | 32 minutes on 2 cores. If it stops, start it again: it continues. |
| `python scripts/stage3_scatter.py` | `results/stage3/stage3.json` and figure | No | 75 s on 2 cores, 1.6 GB of memory |
| `python scripts/stage4_simulate.py` | `results/stage4/scatter_views.npz`, `phantoms.json` | Yes | about 70 minutes on 2 cores. If it stops, start it again: it continues. |
| `python scripts/stage4_corrections.py` | `results/stage4/stage4.json` and figure | No | 3 minutes on 2 cores |
| `python scripts/stage4_simulate.py extra` | `results/stage5/scatter_views.npz`, `phantoms.json` | Yes | 14 minutes on 2 cores |
| `python scripts/stage5_network.py` | `results/stage5/networks.pt`, `stage5.json` and figure | No, needs PyTorch | about 35 minutes on 2 cores |
| `python scripts/stage5_network.py test` | the same, with the saved networks | No, needs PyTorch | about 8 minutes on 2 cores |
| `python scripts/stage6_simulate.py` | `results/stage6/scatter_views.npz`, `phantoms.json` | Yes | 82 minutes on 2 cores. If it stops, start it again: it continues. |
| `python scripts/stage6_comparison.py` | `results/stage6/stage6.json`, `pictures.npz` and figure | No, needs PyTorch | about 45 minutes on 2 cores |
| `python scripts/stage6_comparison.py figure` | the figure, from the saved numbers | No | a few seconds |
| `python scripts/stage6_check_failures.py` | `results/stage6/failures.json` | No, needs PyTorch | about 2 minutes on 2 cores |
| `python scripts/stage6_check_simulation.py` | `results/stage6/simulation_check.json` | No | about 1 minute on 2 cores |
| `python scripts/stage7_check_repeat.py my_folder` | `results/stage7/repeat_check.json`. Compares a new `stage6.json` in `my_folder` with the published one. | No | a few seconds |
| `python scripts/stage7_summary_figure.py` | `docs/technical_note/summary.png`, from the saved numbers | No | a few seconds |
| `python -m pytest tests` | nothing | Four tests only (two others need PyTorch) | about 2 minutes on 2 cores |

Scripts for Stages 1 to 6 accept another output folder, for example `python scripts/stage2_narrow_beam.py my_results`. Use it to keep the published results unchanged. `stage3_scatter.py`, `stage4_corrections.py` and `stage5_network.py` read `scatter_views.npz` from the same folder.

`tests/test_documents.py` compares the numbers in the README and in the technical note with the saved results of Stages 1 to 7 and with the settings in the code. It also fails if a new table row or sentence with a number in digits is added to one of them. It does not check numbers written as words, the reference list, link addresses, the install facts in the README (disk space and time, measured by hand), or the other pages in `docs/`. The technical note is built with `pdflatex technical_note.tex` (twice) in `docs/technical_note/`.

## 5. Source files

| File | Holds |
|---|---|
| `config.py` | All scan settings with their published sources. Our own choices and assumptions (such as the anode angle) are marked. |
| `materials.py` | Compositions, densities and attenuation of water, fat, bone and lung |
| `nist.py` | NIST reference values used in the tests and in Stage 2 |
| `phantoms.py` | Cylinder phantoms, exact path lengths, the set of 24 phantoms, 5 extra test phantoms and 5 phantoms unlike the training set |
| `scan.py` | Spectrum, geometry, projections, water correction, FDK, HU |
| `gate_runs.py` | GEANT4 runs through GATE 10: narrow beam and full scan |
| `scatter.py` | Smoothing and interpolation of the scatter images |
| `corrections.py` | Constant and kernel correction, and their fit |
| `network.py` | Small U-Net, its training and its prediction |
| `experiment.py` | One scan of one phantom with scatter, and the measures: HU error, uniformity, contrast and noise |

## 6. Conventions

- **Axes.** They follow RTK. The rotation axis (patient axis) is y. An axial slice is x-z. Volumes are stored as (z, y, x).
- **Units.** Lengths in mm, energies in keV, attenuation in 1/mm. Mass attenuation is in cm2/g, as in the NIST tables.
- **HU.** 0 is water and -1000 is vacuum, at the 60 keV reference energy.
- **Random seeds.** Every GEANT4 run has a fixed seed, written in the script. The same seed gives the same photon counts.
- **Processes.** Each GEANT4 run gets its own Python process, because GEANT4 can run only once per process.
- **Signal.** Primary and scatter are photon energy per pixel, divided by the energy in the open beam.
- **Quantum noise.** From Stage 5 on. About 749,000 photons per mm² of the detector in each projection without a phantom. The detector adds up photon energy, so the spread of the photon energies is included.
- **Errors.** Stage 2 errors are one standard error from counting. The spread between the four runs is also saved, as a cross-check.

## 7. How a stage is finished

1. Write the pass mark first.
2. Time a small test before a long run.
3. Run the script. It saves the numbers as JSON.
4. Compare with the pass mark and say whether it passed.
5. Write down what the result does **not** show.
6. Update `PROGRESS.md` and `docs/results.md`.
