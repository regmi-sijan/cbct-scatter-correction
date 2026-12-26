"""Stage 4, part 2: no correction, constant subtraction and a kernel. Simulated data.

Run:  python scripts/stage4_corrections.py [folder]      (no GATE needed)
Reads scatter_views.npz (made by stage4_simulate.py) and writes stage4.json and
stage4_corrections.png in the same folder (default: results/stage4).

Rules, fixed before the run:
  1. The settings are fitted on the 16 training phantoms only. The fit makes the corrected
     line integrals as close as possible to the scatter-free ones.
  2. The kernel width is chosen on the 3 validation phantoms, from a fixed list.
  3. The 5 test phantoms are used once, at the end.
  4. The reference is the scatter-free image with the same beam-hardening correction.
Pass mark: every method runs on all test phantoms, and the errors are reported, good or bad.
No quantum noise is added yet.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import config as c, corrections as cor, experiment as ex, phantoms, scan, scatter  # noqa: E402

WIDTHS_MM = (20, 30, 40, 60, 80, 100, 130, 160, 200, 250, 300)
METHODS = ("none", "constant", "kernel")


def load_views(views, name):
    """GEANT4 scatter of one phantom, divided by the open beam: (angle, v, u) on 1 cm pixels."""
    return views[f"{name}_scatter_kev"] / float(views["open_kev"])


def fit(groups, views):
    """Fit both corrections. Uses training and validation phantoms only."""
    data = {}
    for group in ("train", "validation"):
        rows = []
        for k, phantom in enumerate(groups[group]):
            true = scatter.smooth(load_views(views, f"{group}{k:02d}"), ex.SIGMA_MM)
            primary = ex.coarse_primary(phantom, len(views["angles_deg"]))
            rows.append((primary, primary + true))
        data[group] = ([p for p, _ in rows], [m for _, m in rows])
    total = lambda shapes, a, group: cor.rms([cor.rms(cor.line_error(a * s, m, p))  # noqa: E731
                                              for s, m, p in zip(shapes, data[group][1], data[group][0])])
    table = []
    for width in WIDTHS_MM:
        shapes = {g: [cor.kernel_shape(m, width) for m in data[g][1]] for g in data}
        a = cor.fit_factor(shapes["train"], data["train"][1], data["train"][0])
        table.append(dict(width_mm=width, factor=a, train_line_error=total(shapes["train"], a, "train"),
                          validation_line_error=total(shapes["validation"], a, "validation")))
    best = min(table, key=lambda row: row["validation_line_error"])
    ones = {g: [np.ones_like(m) for m in data[g][1]] for g in data}
    level = cor.fit_factor(ones["train"], data["train"][1], data["train"][0])
    settings = dict(
        constant=dict(level_of_open_beam=level, train_line_error=total(ones["train"], level, "train"),
                      validation_line_error=total(ones["validation"], level, "validation")),
        kernel=dict(width_mm=best["width_mm"], factor=best["factor"], train_line_error=best["train_line_error"],
                    validation_line_error=best["validation_line_error"], tried=table),
        none=dict(train_line_error=total(ones["train"], 0.0, "train"),
                  validation_line_error=total(ones["validation"], 0.0, "validation")))
    return settings


def noise_of_the_truth(e, views, name, reference, seed):
    """Image error that comes only from the limited number of GEANT4 photons (RMS HU).

    New random noise of the right size is put on the simulated scatter images. It goes through
    the same smoothing and interpolation, and the resulting image change is measured.
    """
    energy, signal = scan.tube_spectrum()
    number = signal / energy
    spread = np.sqrt((number * energy**2).sum() * number.sum()) / (number * energy).sum()  # photons differ in energy
    counts = np.maximum(views[f"{name}_scatter_counts"], 1)
    noise = np.random.default_rng(seed).standard_normal(counts.shape) * load_views(views, name) * spread / np.sqrt(counts)
    every_angle = np.arange(c.N_PROJ) * 360.0 / c.N_PROJ
    full = scatter.interpolate_angles(scatter.smooth(noise, ex.SIGMA_MM), views["angles_deg"], every_angle)
    image = e.image(e.primary + scatter.to_detector(full, ex.DETECTOR, ex.COARSE_MM))
    return ex.compare(image, reference, e.phantom)["rms_hu"]


def estimate(method, measured, settings):
    if method == "none":
        return np.zeros_like(measured)
    if method == "constant":
        return np.full_like(measured, settings["constant"]["level_of_open_beam"])
    return settings["kernel"]["factor"] * cor.kernel_shape(measured, settings["kernel"]["width_mm"])


def test(groups, views, settings):
    rows, pictures = [], None
    for k, phantom in enumerate(groups["test"]):
        e = ex.Experiment(phantom, load_views(views, f"test{k:02d}"), views["angles_deg"])
        reference = e.image(e.primary)
        middle = slice(12, 18)
        spr = (e.scatter_coarse / e.primary_coarse)[:, middle]
        row, images, lines = {}, {}, {}
        for method in METHODS:
            guess = estimate(method, e.measured_coarse, settings)
            image = e.image(cor.subtract(e.measured, e.to_fine(guess)))
            row[method] = ex.compare(image, reference, phantom)
            row[method]["scatter_estimate_over_truth"] = float(guess[:, middle].sum() / e.scatter_coarse[:, middle].sum())
            images[method], lines[method] = image[:, ex.SIZE[1] // 2] - reference[:, ex.SIZE[1] // 2], guess[0, middle].mean(0)
        floor = noise_of_the_truth(e, views, f"test{k:02d}", reference, seed=70 + k)
        rows.append(dict(diameter_mm=2 * phantom.body.radius, rods=[q.material for q in phantom.inserts],
                         noise_of_true_scatter_rms_hu=floor,
                         highest_scatter_to_primary=float(spr.max()), errors=row))
        print(f"test phantom {k + 1}: " + ", ".join(f"{m} {row[m]['rms_hu']:.1f}" for m in METHODS) + f" HU RMS; noise of the true scatter {floor:.1f}", flush=True)
        if k == 2:  # the middle size, chosen before the run
            pictures = dict(reference=reference[:, ex.SIZE[1] // 2], errors=images, lines=lines,
                            truth=e.scatter_coarse[0, middle].mean(0), phantom=phantom)
    return rows, pictures


def level_by_size(groups, views, settings):
    """Does the phantom size explain the errors? Scatter level behind the middle, and RMS line error
    over the whole detector, for each training and validation phantom.

    The test phantoms are left out on purpose: they must not be used to explain or tune anything.
    """
    rows, box = [], (slice(None), slice(12, 18), slice(15, 25))  # middle 6 x 10 cm of the detector
    for group in ("train", "validation"):
        for k, phantom in enumerate(groups[group]):
            true = scatter.smooth(load_views(views, f"{group}{k:02d}"), ex.SIGMA_MM)
            primary = ex.coarse_primary(phantom, len(views["angles_deg"]))
            measured, level = primary + true, float(true[box].mean())
            guess = {m: estimate(m, measured, settings) for m in ("constant", "kernel")}
            rows.append(dict(group=group, diameter_mm=2 * phantom.body.radius, true_scatter_percent_of_open_beam=100 * level,
                             constant_over_truth=settings["constant"]["level_of_open_beam"] / level,
                             kernel_over_truth=float(guess["kernel"][box].mean()) / level,
                             rms_line_error={m: cor.rms(cor.line_error(guess[m], measured, primary)) for m in guess}))
    return sorted(rows, key=lambda row: row["diameter_mm"])


def paired_difference(rows, first, second):
    """RMS error of first minus second, phantom by phantom, with a 95% interval (Student's t)."""
    from scipy import stats

    d = np.array([r["errors"][first]["rms_hu"] - r["errors"][second]["rms_hu"] for r in rows])
    error = d.std(ddof=1) / np.sqrt(len(d))
    low, high = stats.t.interval(0.95, len(d) - 1, d.mean(), error)
    return dict(each_phantom_hu=[float(v) for v in d], mean_hu=float(d.mean()), standard_error_hu=float(error),
                interval_95_hu=[float(low), float(high)])


def summarise(rows):
    out = {}
    for method in METHODS:
        errors = [r["errors"][method] for r in rows]
        materials = sorted({m for e in errors for m in e["mean_error_hu_by_material"]})
        values = np.array([e["rms_hu"] for e in errors])
        out[method] = dict(
            rms_hu_mean_of_phantoms=float(values.mean()), rms_hu_standard_deviation=float(values.std(ddof=1)),
            rms_hu_lowest_and_highest=[float(values.min()), float(values.max())],
            largest_voxel_hu=float(max(e["largest_voxel_hu"] for e in errors)),
            mean_error_hu_by_material={m: float(np.mean([e["mean_error_hu_by_material"][m] for e in errors
                                                         if m in e["mean_error_hu_by_material"]])) for m in materials})
    return out


def figure(result, pictures, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    style = {"none": ("#D55E00", "s", "--", "No correction"), "constant": ("#6B6B6B", "^", ":", "Constant"),
             "kernel": ("#0072B2", "o", "-", "Kernel")}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.2), layout="constrained")
    half, radius = ex.SIZE[0] / 2, pictures["phantom"].body.radius
    x, z = (axis[:, 0] if axis.ndim == 3 else axis for axis in ex.grids())
    for ax, method in zip(axes[0], METHODS):
        shown = np.where(np.hypot(x, z) <= radius - 5, pictures["errors"][method], np.nan)
        im = ax.imshow(shown, cmap="RdBu_r", vmin=-300, vmax=300, origin="lower", extent=[-half, half, -half, half])
        for rod in pictures["phantom"].inserts:
            ax.add_patch(plt.Circle((rod.x, rod.z), rod.radius, fill=False, lw=0.6, color="black"))
            ax.text(rod.x, rod.z, rod.material[0].upper(), ha="center", va="center", fontsize=7,
                    color="white" if method == "none" and rod.material == "bone" else "black")
        ax.set(title=f"HU error: {style[method][3].lower()}", xlabel="x (mm)", xticks=[-100, 0, 100], yticks=[-100, 0, 100])
    axes[0, 0].set_ylabel("z (mm)")
    for ax in axes[0, 1:]:
        ax.set_yticklabels([])
    fig.colorbar(im, ax=axes[0], label="HU error", shrink=0.8, ticks=[-300, -150, 0, 150, 300])

    a, b, d = axes[1]
    u = np.arange(-195, 200, 10.0)
    a.plot(u, 100 * pictures["truth"], "-", color="black", lw=2.2, label="True scatter")
    for method in ("constant", "kernel"):
        color, _, dash, name = style[method]
        a.plot(u, 100 * pictures["lines"][method], dash, color=color, lw=1.8, label=name)
    a.set(title="Scatter, one view", xlabel="Detector position (mm)", ylabel="Scatter (% of open beam)",
          xticks=[-200, -100, 0, 100, 200], ylim=(0, 1.75 * 100 * max(pictures["truth"].max(), pictures["lines"]["kernel"].max())))
    a.legend(loc="upper center")

    rows = result["test_phantoms"]
    for method in METHODS:
        color, marker, dash, name = style[method]
        b.plot([row["diameter_mm"] / 10 for row in rows], [row["errors"][method]["rms_hu"] for row in rows], dash,
               marker=marker, color=color, lw=1.0, ms=5, label=name)
    b.plot([row["diameter_mm"] / 10 for row in rows], [row["noise_of_true_scatter_rms_hu"] for row in rows], "x", color="black",
           ms=4, label="Noise of the truth")
    b.set_yscale("log")
    b.set(title="Error of each test phantom", xlabel="Diameter (cm)", ylabel="RMS error (HU)", ylim=(1, 40000),
          xlim=(16, 24.6), xticks=[16, 18, 20, 22, 24], yticks=[1, 3, 10, 30, 100, 300], yticklabels=["1", "3", "10", "30", "100", "300"])
    b.minorticks_off()
    b.legend(loc="upper left")

    names = ("water", "fat", "lung", "bone")
    d.axvline(0, color="#6B6B6B", lw=0.8)
    for shift, method in zip((-0.2, 0, 0.2), METHODS):
        color, marker, _, name = style[method]
        d.plot([result["summary"][method]["mean_error_hu_by_material"][n] for n in names], np.arange(4) + shift, marker,
               color=color, ms=5, label=name)
    d.set(title="Mean error by material", xlabel="HU error", yticks=range(4), yticklabels=names, ylim=(3.5, -0.5))
    d.grid(axis="x", color="#E6E6E6", lw=0.6)
    d.set_axisbelow(True)
    d.margins(x=0.1)
    fig.suptitle("Simulated test phantoms: errors against the scatter-free image, no quantum noise", fontsize=9, x=0.01, ha="left")
    fig.savefig(path, dpi=300)
    return fig


def main(folder=None):
    folder = Path(folder) if folder else ROOT / "results" / "stage4"
    views = dict(np.load(folder / "scatter_views.npz"))
    groups = phantoms.phantom_set()
    settings = fit(groups, views)
    print(json.dumps(settings, indent=1), flush=True)
    rows, pictures = test(groups, views, settings)
    result = dict(label="SIMULATED: ray-traced primary, GEANT4 scatter, no quantum noise", settings=settings,
                  test_phantoms=rows, summary=summarise(rows),
                  differences=dict(none_minus_constant=paired_difference(rows, "none", "constant"),
                                   constant_minus_kernel=paired_difference(rows, "constant", "kernel")),
                  scatter_level_by_size=level_by_size(groups, views, settings),
                  passed=len(rows) == len(groups["test"]) and all(np.isfinite(r["errors"][m]["rms_hu"]) for r in rows for m in METHODS))
    (folder / "stage4.json").write_text(json.dumps(result, indent=2))
    figure(result, pictures, folder / "stage4_corrections.png")
    print(json.dumps(result["summary"], indent=1))
    return result, pictures


if __name__ == "__main__":
    main(*sys.argv[1:2])
