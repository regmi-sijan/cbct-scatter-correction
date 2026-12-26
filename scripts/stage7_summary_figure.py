"""Stage 7: one picture that sums up the project. Simulated data.

Run:  python scripts/stage7_summary_figure.py [output file]      (needs neither GATE nor PyTorch)
Reads results/stage6/stage6.json and pictures.npz. Writes docs/technical_note/summary.png.

Nothing is computed again here. Top row: the first of the 10 test phantoms (not a chosen one).
Bottom row: the chest phantom, which is unlike the training set and where the network fails.
The images are the middle slice without quantum noise: the scatter-free image plus the saved error.
For the first row the error is the mean of 3 scans. The network images show the first of the 5 networks,
the numbers are the mean of all 5.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import phantoms  # noqa: E402

COLUMNS = (("scatter_free", "Without scatter (truth)"), ("none", "With scatter"), ("kernel", "Kernel correction"), ("network", "Network correction"))


def main(path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path) if path else ROOT / "docs" / "technical_note" / "summary.png"
    result = json.loads((ROOT / "results" / "stage6" / "stage6.json").read_text())
    pictures = np.load(ROOT / "results" / "stage6" / "pictures.npz")
    errors = {row["name"]: row["mean"] for row in result["test_phantoms"] + result["unlike_phantoms"]}
    rows = (("test00", phantoms.phantom_set()["test"][0], "Like the\ntraining set"),
            ("unlike_chest", phantoms.unlike_phantoms()["chest"], "Unlike the\ntraining set"))
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), layout="constrained")
    for i, (line, (name, phantom, label)) in enumerate(zip(axes, rows)):
        free = pictures[f"{name}_scatter_free"].astype(float)
        half, reach = free.shape[0] / 2, phantom.body.radius + 6
        axis = np.arange(-half + 0.5, half)
        x, z = np.meshgrid(axis, axis)
        inside = np.hypot(x - phantom.body.x, z - phantom.body.z) <= phantom.body.radius - 1
        for ax, (key, title) in zip(line, COLUMNS):
            image = free if key == "scatter_free" else free + pictures[f"{name}_{key}"]
            im = ax.imshow(np.where(inside, image, np.nan), cmap="gray", vmin=-250, vmax=250, origin="lower", extent=[-half, half, -half, half])
            ax.set(xlim=(-reach, reach), ylim=(-reach, reach), xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            ax.set_xlabel("Reference" if key == "scatter_free" else f"RMS error {errors[name][key]['rms_hu']:.0f} HU")
            if i == 0:
                ax.set_title(title)
        line[0].set_ylabel(label)
    fig.colorbar(im, ax=axes, label="HU", shrink=0.7, aspect=30, ticks=[-250, 0, 250])
    fig.savefig(path, dpi=300)
    return fig


if __name__ == "__main__":
    main(*sys.argv[1:2])
