# Progress log

Short notes after each stage. Results are in [docs/results.md](docs/results.md). All numbers are simulated.

| Stage | Date | Status |
|---|---|---|
| 0. Plan and tool check | 24 Dec 2026 | Done |
| 1. Reconstruction without scatter | 24 Dec 2026 | Passed |
| 2. GEANT4 against NIST | 24 Dec 2026 | Passed |
| 3. Scatter | 24 to 25 Dec 2026 | Passed |
| 4. Simple corrections | 25 Dec 2026 | Pass mark met |
| 5. Small neural network | 25 Dec 2026 | Beats the kernel, kept |
| 6. Final comparison | 25 Dec 2026 | Passed: network best on 10 test phantoms, fails on 3 of 5 unlike phantoms |
| 7. Final report | 25 Dec 2026 | Passed: a fresh install repeats the main table |

## Stage 0

Lessons:

- GATE 10.1.2 fails with `sim.run(start_new_process=True)` when a FluenceActor is used (pickling error). Each simulation runs in its own Python process instead.
- GATE can mark photons that never scattered. This gives the primary and the scatter directly.
- Photon counts repeat exactly with the same seeds. Speed does not. Clean speed tests on 2 cores ranged from 196,241 to 268,936 photons per second. A third test (306,223) is not used, because another job overlapped with it.
- PyTorch was tested in its own environment. The installer finds no conflict with the other tools, but they have not been run together yet.

Corrected after review: the PyTorch check and the Stage 2 time estimate were missing and were added. Two papers were labelled as read more fully than they were. They were then read, and every label in `docs/reading_notes.md` was checked again.

## Stage 1

Lessons:

- The reference image for later stages must be the scatter-free 125 kVp image, not the 60 keV values.
- The input attenuation (xraydb) agrees with the NIST tables within 2% from 30 to 150 keV for all four materials.

Corrected after review: `config.py` said that the effect of the assumed anode angle had been checked before it was. The check was then run (`scripts/stage1_check_anode_angle.py`).

## Stage 2

Lessons:

- The 30 keV point is 0.4 to 0.7% above NIST in every run. The difference is real but small. The reason is not known.
- One run of all seven energies takes 67 s on 2 cores.

Corrected after review: an earlier version of this log said that GATE was missing on the second computer because its disk was full. The disk was almost full, but that was not the recorded reason. The package installer there could not install one of GATE's dependencies (`wget`, which is published only as source code). A plain `pip install` on that computer has not been tried.

## Stage 3

Lessons:

- 92 GEANT4 runs with 428 million photons took 31.6 minutes on 2 cores. Each view is saved, so a stopped run can continue.
- Before the long run, a noise test with made-up scatter showed that 3 million photons per angle are enough for the 5 HU test.
- The scatter is nearly flat. The damage comes from the primary being weak behind the middle of the phantom.
- The smoothing (25 mm) has its own effect of about 2 HU (RMS). The pass test cannot see it, so it was checked separately. This check was added after the run.
- The first version of the analysis ran out of memory on a computer with 4 GB. It now computes only the detector rows that the image needs. Every number stayed the same.
- GEANT4 gives 0.6% more primary behind the phantom than ray tracing. The reason was not tested. It does not enter the scan.

Corrected after review: the README gave the 3.5 HU of the shortcut test without saying that it is an RMS value. The largest change of a single voxel by the shortcut is 20 HU, without the effect of the smoothing. Both numbers are now given.

Corrected after an earlier review: `scripts/stage1_check_anode_angle.py` could not write to another folder, although `docs/workflow.md` said so. Now it can. Two files said that every scan setting has a published source. The anode angle and the number of projections are our own choices, and the files now say so.

## Stage 4

Lessons:

- 384 GEANT4 runs with 1.15 billion photons took about 77 minutes on 2 cores. The first 44 runs were slow: each run spent about 12 s loading RTK only to get the view direction. Now the direction is computed once. The photon counts are identical.
- Every phantom has at least one bone rod. This rule was added before any result was known, because in the first draft only one test phantom had bone.
- The best kernel is very wide (250 mm). It mostly adjusts the scatter level of each view, not its shape.
- The constant beats the kernel on the largest test phantom. The reason is not known. Nothing was tuned after seeing the test phantoms.
- Corrected after review: this log first gave the phantom size as the likely reason. But the kernel has the smaller line error in all 19 training and validation phantoms, also in the large ones. So size alone does not explain it.
- With 5 test phantoms, the advantage of the kernel over the constant is not proven.

## Stage 5

Lessons:

- The rule for keeping or dropping the network was written before the training. The network passed it on 10 test phantoms.
- Quantum noise hardly affects the input of the corrections. Averaged over a 1 cm pixel it is only about 0.1% behind the thickest parts. It matters in the image.
- The gain of the network is smaller when the quantum noise is left in the image.
- The network fails on one phantom with three thick bone rods. The reason is not known.
- Training 5 networks took 24 minutes on 2 cores, without a GPU.
- PyTorch 2.16.0 works together with RTK, SpekPy and xraydb in one environment. GATE was not part of that environment.

## Stage 6

Lessons:

- The measures and the rules were written before the run. Nothing was trained or tuned.
- The network wins on phantoms like the training set. On phantoms unlike it, it lost to a simpler method on 3 of 5. The average of 10 similar phantoms hides this.
- The corrections bring back the contrast, but not the contrast-to-noise ratio.
- The failure from Stage 5 (three thick bone rods) comes back in all 3 scans. So it is not random noise of one scan.
- 3 scans of the same phantom give almost the same error (standard deviation about 1 HU). Different phantoms teach more than repeated scans.
- `failures.json` was added after the results were known. It describes the failures and does not prove their reason.
- 400 GEANT4 runs took 82 minutes on 2 cores. The comparison took about 45 minutes.
- An old GEANT4 view, repeated with the changed code, gave identical counts. The first scans give the same RMS errors as Stage 5.
- Corrected after review: the axis of the uniformity error now shows that the sign is removed, and the GEANT4 check of the 5 new shapes now has its own script and JSON file.

## Stage 7

Lessons:

- A fresh install with GATE and PyTorch in one environment works on Linux. It takes about 10 GB with the GEANT4 data.
- The comparison of Stage 6 gives identical numbers in the fresh install. The saved GEANT4 images and networks were used again.
- The README now starts with the answer and one picture. It shows 5 figures. The figures of Stages 1 and 4 are only in `docs/results.md`.
- All cited DOIs were checked again at Crossref on 25 December 2026. None of the 19 papers there is marked as retracted. One preprint (COBRA2026) is not in Crossref. There only the existence of the DOI was checked.

## Made ready for GitHub (25 Dec 2026)

- New: `docs/install_and_use.md`, `scripts/example.py`, `requirements-light.txt`, `CITATION.cff`, and a note on AI help in the README.
- The light install, the light install with PyTorch, and the full install were each tested in an empty copy on Linux x86-64. The example ran in all of them.
- The example also ran with a new phantom, simulated from the start.
- Corrected after review: the technical note said that a test checks every number, but the test read only the Stage 6 results. The test now covers all stages. No published number changed.
- Corrected after a second review: the wider test still let through an added table row of whole numbers and any number after "Quick start" in the README. Now whole rows are compared, and the full README is read. In a trial, a false sentence and a false table row were added at every line of the README and of the note's main text, and the test noticed each one. The trial left out the note's reference list, which the test does not check. What it does not check is listed in `docs/workflow.md`.
- Corrected after a third review: `docs/plan.md` says that the Stage 4 settings are fitted on training phantoms only. In fact the kernel width was chosen on the 3 validation phantoms. The plan now lists this change. No result changed.

## If the work goes on

All planned stages are done. Ideas are in `docs/roadmap.md`. The most useful next step is to train the network on more kinds of phantoms and to test it on new unlike phantoms.
