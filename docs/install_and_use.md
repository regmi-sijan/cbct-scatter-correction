# Install and use

All data are simulated. This is research code. It is not for clinical use.

## 1. Which install do I need?

| I want to | Install | Disk space |
|---|---|---|
| Read the results | Nothing. Open the [README](../README.md), the [technical note](technical_note/technical_note.pdf) and [results.md](results.md). | 25 MB |
| Try the corrections, draw the figures, repeat Stages 1, 3 and 4 | **Light** | about 2 GB |
| Also use or train the network (Stages 5 and 6) | **Light + PyTorch** | about 3 GB with the CPU version |
| Also simulate new scatter with GEANT4 | **Full** | about 12 GB. Keep 15 GB free. |

No GPU is needed.

## 2. Will it run on my computer?

You need **Python 3.13**.

| System | Status |
|---|---|
| Linux, Intel or AMD (x86-64) | Tested: light and full install, all tests |
| Linux, ARM | Tested: the same light packages with Python 3.10 |
| Mac with Apple chip, macOS 15 or later | Ready-made packages exist for all parts. Not tested. |
| Mac with Intel chip | No ready-made package of `itk-rtk` 3.0.0 or PyTorch 2.16.0. Not tested. |
| Windows, 64 bit | Ready-made packages exist for all parts. Not tested. |

The package list was checked on PyPI on 25 December 2026.

What was run where:

| Tested on | What ran |
|---|---|
| Linux x86-64, 2 cores, Python 3.13, fresh install with GATE and PyTorch | The comparison of Stage 6 and all tests |
| Linux x86-64, 2 cores, Python 3.13, with GATE | Stages 0, 2, 3 and 4, GEANT4 runs of Stages 5 and 6 |
| Linux x86-64, 2 cores, Python 3.13, with PyTorch | Stages 5 and 6 |
| Linux ARM64, 4 cores, Python 3.10, without GATE | Stage 1, the Stage 3 and Stage 4 analyses, and the tests that need neither GATE nor PyTorch |

## 3. Install

**Step 1. Get the project.** Clone it, or press *Code* and *Download ZIP* on GitHub and unpack it.

```bash
git clone https://github.com/regmi-sijan/cbct-scatter-correction.git
cd cbct-scatter-correction
```

**Step 2. Make a separate Python environment for it.** So nothing else on your computer changes.

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Linux and Mac
.venv\Scripts\activate             # Windows, instead of the line above
```

With conda, use this instead: `conda create -n cbct python=3.13` and `conda activate cbct`. (Not tested.)

**Step 3. Install the packages.** Choose one.

```bash
# Light
pip install -r requirements-light.txt

# Light + PyTorch
pip install -r requirements-light.txt
pip install torch==2.16.0
#   On Linux this version is large (5 GB). The CPU version is enough:
#   pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu

# Full: with GATE (GEANT4) and PyTorch
pip install -r requirements.txt
```

**Step 4. Check it.**

```bash
python -m pytest tests
```

- Light: 36 tests pass and 6 are skipped. The skipped ones need GATE or PyTorch.
- Light + PyTorch: 38 tests pass and 4 are skipped.
- Full: all 42 tests pass. The first run downloads the GEANT4 data (2.2 GB) and takes longer.

## 4. Try it on one phantom

```bash
python scripts/example.py               # the saved chest phantom, about 1 minute
python scripts/example.py skull         # or small, large, shifted, skull, chest
```

This adds the saved GEANT4 scatter to a scan, runs every correction and prints the errors:

```
none      RMS error  173.2 HU, largest error of one voxel  898.5 HU
constant  RMS error   74.7 HU, largest error of one voxel  412.6 HU
kernel    RMS error   21.8 HU, largest error of one voxel   98.9 HU
network   RMS error   55.0 HU, largest error of one voxel  314.4 HU
```

The picture and the numbers are saved in `example_output/`. The numbers differ a little from Stage 6. The example has no quantum noise and uses only the first of the 5 networks.

**What to look at:** the RMS error is the typical size of the error in the image. Smaller is better. On the chest phantom the kernel wins, and on the small phantom the network wins.

## 5. Try your own phantom (needs GATE)

1. Open `scripts/example.py`.
2. Change `MY_PHANTOM`. The first cylinder is the body, the others are rods. All lengths are in mm.

   ```python
   MY_PHANTOM = Phantom(Cylinder("water", 100.0),
                        (Cylinder("bone", 12.0, 45.0, 0.0), Cylinder("lung", 25.0, -40.0, 20.0)))
   ```

3. Run `python scripts/example.py my_phantom`. It simulates 16 angles with 3 million photons each. This takes about 5 minutes on 2 cores.

Rules for a phantom:

- Materials: `"water"`, `"fat"`, `"bone"`, `"lung"`.
- The body must stay within 132 mm of the rotation axis.
- Rods must lie inside the body and must not touch.

If you change the phantom, the scatter is simulated again. If you run the same phantom twice, the saved scatter is used.

## 6. Repeat the results of the project

Each stage has its own script. This table lists the main ones. All scripts, what they write and how long they take are in [workflow.md](workflow.md).

| Command | What it does | Needs | Time on 2 cores |
|---|---|---|---|
| `python scripts/stage1_reconstruction.py` | Reconstruction without scatter | Light | 2 minutes |
| `python scripts/stage2_narrow_beam.py` | GEANT4 against NIST | GATE | 1 minute |
| `python scripts/stage3_scatter.py` | Damage by scatter | Light | 1 to 2 minutes |
| `python scripts/stage4_corrections.py` | Fits and tests the simple corrections | Light | 3 minutes |
| `python scripts/stage5_network.py test` | Tests the saved networks | PyTorch | 8 minutes |
| `python scripts/stage5_network.py` | Trains the 5 networks again and tests them | PyTorch | 35 minutes |
| `python scripts/stage6_comparison.py` | Final comparison of all methods | PyTorch | 45 minutes |
| `python scripts/stage6_comparison.py figure` | Draws the Stage 6 figure again | Light | a few seconds |

These scripts use the saved GEANT4 images in `results/`. The `simulate` scripts make those images again. They need GATE and take 14 to 82 minutes each.

**Keep the published results.** The scripts write over the files in `results/`. Give another folder to avoid this. Copy the saved scatter there first:

```bash
mkdir my_results
cp results/stage6/scatter_views.npz my_results/
python scripts/stage6_comparison.py my_results
python scripts/stage7_check_repeat.py my_results my_results     # compares it with the published numbers
```

## 7. Use the corrections in your own Python code

Run this from the project folder. The signal must be divided by the open beam.

```python
import json, sys
from pathlib import Path
import numpy as np

sys.path[:0] = ["src", "scripts"]
import stage4_corrections as s4
import stage5_network as s5                      # needs PyTorch
from cbct_scatter import corrections, network

signal = np.full((4, 30, 40), 0.05)              # your data: (views, 30 rows, 40 columns), pixels of 1 cm

settings = json.loads(Path("results/stage4/stage4.json").read_text())["settings"]
scatter = s4.estimate("kernel", signal, settings)
corrected = corrections.subtract(signal, scatter)

nets, _ = s5.load_all(Path("results/stage5"))
scatter = network.predict(nets[0], signal)       # the network instead of the kernel
corrected = corrections.subtract(signal, scatter)
```

**Be careful.** The settings and the network belong to this simulated scan: 125 kVp, 100 cm and 150 cm distances, a centred 40 x 30 cm detector, no grid and no bow-tie filter. They will not fit another scanner. The network also failed on 3 of 5 phantoms unlike its training set.

## 8. If something goes wrong

| Problem | What to do |
|---|---|
| `externally-managed-environment` | The environment is not active. Do step 2 again. |
| `No matching distribution found` | Check `python --version`. It should be 3.13. Then see the table in part 2. |
| `No module named 'opengate'` | GATE is missing. Use the full install, or a command that needs only the light install. |
| `No module named 'torch'` | PyTorch is missing. See step 3. |
| The first GATE run seems to hang | It downloads 2.2 GB of GEANT4 data. This happens only once. |
| A `simulate` script was stopped | Start it again. It continues where it stopped. |
| `python scripts/...` does not find a file | Run it from the project folder. |
