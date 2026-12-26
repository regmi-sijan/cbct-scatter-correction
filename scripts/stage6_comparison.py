"""Stage 6, part 2: every method on the same phantoms. Simulated data, with quantum noise.

Run:  python scripts/stage6_comparison.py [folder]          (needs PyTorch, no GATE)
      python scripts/stage6_comparison.py figure [folder]   (draws the figure again from the saved numbers)
Reads scatter_views.npz of Stages 4, 5 and 6, the settings of Stage 4 and the networks of Stage 5.
Writes stage6.json, pictures.npz and stage6_comparison.png (default folder: results/stage6).

Rules, fixed before the run:
  1. Nothing is trained or tuned here. All methods keep their settings from Stages 4 and 5.
  2. Each of the 10 test phantoms has 3 GEANT4 scans with different random seeds, and new quantum
     noise in each scan. The 3 scans of a phantom are averaged first. So there are 10 independent
     values, not 30. The 95% intervals (Student's t) are about differences between phantoms.
  3. The main measure is the RMS HU error, without quantum noise in the image, as in Stage 5.
     The best method has the lowest mean, and the 95% interval of its gain over each other method
     stays above zero.
  4. Uniformity and contrast-to-noise ratio (CNR) are extra measures, reported in the same way.
     Uniformity: water near the edge minus water in the middle, minus the same number in the
     scatter-free image. Its size (without the sign) is compared.
     CNR: in percent of the scatter-free scan with the same dose, average of all solid rods.
     Contrast from the image without quantum noise, noise from the added quantum noise alone.
  5. The 5 unlike phantoms are reported one by one. They are never averaged with the 10 others.
  6. A failure of the network: its RMS error is larger than that of the kernel or of the constant.
  7. Network numbers are the mean of all 5 networks, also with quantum noise in the image.
Pass mark (docs/plan.md): HU error, uniformity and CNR with uncertainties, plus the failure cases.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import stage4_corrections as s4  # noqa: E402
import stage5_network as s5  # noqa: E402
import stage6_simulate as sim  # noqa: E402
from cbct_scatter import corrections as cor, experiment as ex, phantoms, scan  # noqa: E402

METHODS = ("none", "constant", "kernel", "network")
MEASURES = ("rms_hu", "uneven_hu", "cnr_percent")


def scans_of(name, stages):
    """The GEANT4 scans of one phantom: (views file, name in this file)."""
    if name.startswith("unlike"):
        return [(stages[6], name)]
    return [(stages[4] if name.startswith("test") else stages[5], name)] + [(stages[6], f"{name}_run{run}") for run in (2, 3)]


def measure(image, noisy_image, reference, ideal, phantom):
    """All measures of one corrected image. ideal: rods of the scatter-free scan with the same dose."""
    result = ex.compare(image, reference, phantom)
    rods, noise = ex.contrast_and_noise(image, noisy_image, phantom)
    ratio = lambda rod: abs(rod["contrast_hu"]) / rod["noise_hu"]  # noqa: E731
    cup = ex.cupping(image, phantom) - ex.cupping(reference, phantom)
    return dict(rms_hu=result["rms_hu"], largest_voxel_hu=result["largest_voxel_hu"], cupping_hu=cup, uneven_hu=abs(cup),
                cnr_percent=float(np.mean([100 * ratio(a) / ratio(b) for a, b in zip(rods, ideal)])),
                contrast_percent=float(np.mean([100 * a["contrast_hu"] / b["contrast_hu"] for a, b in zip(rods, ideal)])),
                noise_hu=noise, rms_hu_with_quantum_noise=ex.compare(noisy_image, reference, phantom)["rms_hu"],
                mean_error_hu_by_material=result["mean_error_hu_by_material"],
                cnr_by_rod=[ratio(rod) for rod in rods], contrast_hu_by_rod=[rod["contrast_hu"] for rod in rods])


def average(items):
    """Mean of numbers, lists and dictionaries with the same shape."""
    if isinstance(items[0], dict):
        return {k: average([item[k] for item in items]) for k in items[0]}
    return np.mean(items, 0).tolist()


def one_phantom(name, phantom, scans, settings, nets, seed):
    """Every method on every scan of one phantom."""
    from cbct_scatter import network

    runs, total, e, reference = [], {}, None, None
    for k, (views, key) in enumerate(scans):
        scatter_views = s4.load_views(views, key)
        if e is None:
            e = ex.Experiment(phantom, scatter_views, views["angles_deg"])
            reference = e.image(e.primary)
        else:
            e.set_scatter(scatter_views, views["angles_deg"])
        rng = np.random.default_rng(seed + 1000 * k)  # the first scan gets the same noise as in Stage 5
        noisy_coarse = s5.coarse_noise(e.measured_coarse, rng)
        noisy = scan.add_quantum_noise(e.measured, ex.DETECTOR.pixel, rng)
        noisy_reference = e.image(scan.add_quantum_noise(e.primary, ex.DETECTOR.pixel, rng))
        ideal, ideal_noise = ex.contrast_and_noise(reference, noisy_reference, phantom)
        guesses = {m: [s4.estimate(m, noisy_coarse, settings)] for m in METHODS[:3]}
        guesses["network"] = [network.predict(net, noisy_coarse) for net in nets]
        run = dict(scatter_free=dict(noise_hu=ideal_noise, cnr_by_rod=[abs(r["contrast_hu"]) / r["noise_hu"] for r in ideal],
                                     contrast_hu_by_rod=[r["contrast_hu"] for r in ideal]))
        for method, members in guesses.items():
            each = []
            for j, guess in enumerate(members):
                fine = e.to_fine(guess)
                image, noisy_image = (e.image(cor.subtract(signal, fine)) for signal in (e.measured, noisy))
                each.append(measure(image, noisy_image, reference, ideal, phantom))
                total[method, j] = total.get((method, j), 0) + (image - reference) / len(scans)
            run[method] = average(each)
            run[method]["largest_voxel_hu"] = max(m["largest_voxel_hu"] for m in each)
            run[method]["rms_hu_of_each_network"] = [m["rms_hu"] for m in each]
        run["noise_of_true_scatter_rms_hu"] = s4.noise_of_the_truth(e, views, key, reference, seed=700 + seed + k)
        runs.append(run)
    middle, rows = ex.SIZE[1] // 2, slice(12, 18)
    picture = {f"{name}_{m}": np.rint(total[m, 0][:, middle]).astype(np.int16) for m in METHODS}
    picture[f"{name}_scatter_free"] = np.rint(reference[:, middle]).astype(np.int16)
    picture[f"{name}_scatter_truth"] = e.scatter_coarse[0, rows].mean(0).astype(np.float32)
    picture.update({f"{name}_scatter_{m}": guesses[m][0][0, rows].mean(0).astype(np.float32) for m in METHODS})
    averaged = {m: float(np.mean([np.sqrt((total[m, j][ex.Zones(phantom).body] ** 2).mean()) for j in range(len(guesses[m]))]))
                for m in METHODS}
    row = dict(name=name, diameter_mm=2 * phantom.body.radius,
               rods=[q.material + (" tube" if q.inner_radius else "") for q in phantom.inserts], runs=runs,
               mean={m: average([{k: v for k, v in run[m].items() if k != "largest_voxel_hu"} for run in runs]) for m in METHODS},
               rms_hu_of_the_averaged_error=averaged)
    for m in METHODS:
        row["mean"][m]["largest_voxel_hu"] = max(run[m]["largest_voxel_hu"] for run in runs)
        row["mean"][m]["rms_hu_standard_deviation_of_runs"] = float(np.std([run[m]["rms_hu"] for run in runs], ddof=1)) if len(runs) > 1 else None
    row["network_fails"] = bool(row["mean"]["network"]["rms_hu"] > min(row["mean"][m]["rms_hu"] for m in ("constant", "kernel")))
    return row, picture


def interval(values):
    from scipy import stats

    d = np.asarray(values, float)
    low, high = stats.t.interval(0.95, len(d) - 1, d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
    return dict(mean=float(d.mean()), interval_95=[float(low), float(high)], each_phantom=d.tolist())


def summarise(rows):
    """Mean of the phantoms for each method, and differences phantom by phantom."""
    value = lambda method, key: np.array([row["mean"][method][key] for row in rows])  # noqa: E731
    keys = MEASURES + ("cupping_hu", "contrast_percent", "noise_hu", "rms_hu_with_quantum_noise")
    methods = {m: {**{key: dict(mean=float(value(m, key).mean()), standard_deviation=float(value(m, key).std(ddof=1)),
                                lowest_and_highest=[float(value(m, key).min()), float(value(m, key).max())]) for key in keys},
                   "largest_voxel_hu": float(value(m, "largest_voxel_hu").max()),
                   "rms_hu_of_the_averaged_error": float(np.mean([row["rms_hu_of_the_averaged_error"][m] for row in rows])),
                   "standard_deviation_of_runs_hu": float(np.sqrt(np.mean([row["mean"][m]["rms_hu_standard_deviation_of_runs"] ** 2 for row in rows])))}
               for m in METHODS}
    pairs = [(a, b) for i, a in enumerate(METHODS) for b in METHODS[i + 1:]]
    gains = {key: {f"{a}_minus_{b}": interval(value(a, key) - value(b, key)) for a, b in pairs} for key in MEASURES}
    best = min(METHODS, key=lambda m: methods[m]["rms_hu"]["mean"])
    proven = all(interval(value(m, "rms_hu") - value(best, "rms_hu"))["interval_95"][0] > 0 for m in METHODS if m != best)
    free = dict(noise_hu=float(np.mean([run["scatter_free"]["noise_hu"] for row in rows for run in row["runs"]])))
    return dict(methods=methods, differences=gains, best_by_rms=best, best_is_proven=bool(proven), scatter_free=free)


def figure(result, pictures, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    style = {"none": ("#D55E00", "s", "No correction"), "constant": ("#6B6B6B", "^", "Constant"),
             "kernel": ("#0072B2", "o", "Kernel"), "network": ("#00664B", "D", "Network")}
    fig = plt.figure(figsize=(7.2, 6.9), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.05])

    maps, members = top.subplots(2, 5, sharex=True, sharey=True), phantoms.unlike_phantoms()
    for column, row in enumerate(result["unlike_phantoms"]):
        name = row["name"].removeprefix("unlike_")
        phantom = members[name]
        half = pictures[f"{row['name']}_kernel"].shape[0] / 2
        axis = np.arange(-half + 0.5, half)
        x, z = np.meshgrid(axis, axis)
        inside = np.hypot(x - phantom.body.x, z - phantom.body.z) <= phantom.body.radius - 5
        for ax, method in zip(maps[:, column], ("kernel", "network")):
            shown = np.where(inside, pictures[f"{row['name']}_{method}"], np.nan)
            im = ax.imshow(shown, cmap="RdBu_r", vmin=-100, vmax=100, origin="lower", extent=[-half, half, -half, half])
            for part in phantom.inserts:
                for radius in (part.radius, part.inner_radius):
                    ax.add_patch(plt.Circle((part.x, part.z), radius, fill=False, lw=0.5, color="black"))
            ax.set(xlim=(-135, 135), ylim=(-135, 135), xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            ax.set_xlabel(f"{row['mean'][method]['rms_hu']:.0f} HU RMS", fontsize=8)
        maps[0, column].set_title(name.capitalize(), loc="center")
    maps[0, 0].set_ylabel("Kernel")
    maps[1, 0].set_ylabel("Network")
    top.colorbar(im, ax=maps, label="HU error", shrink=0.6, aspect=25, ticks=[-100, -50, 0, 50, 100])
    top.suptitle("Simulated. 5 phantoms unlike the training set: HU error without quantum noise", fontsize=9, x=0.01, ha="left")

    panels = bottom.subplots(1, 4, width_ratios=[1, 1, 1, 1.35])
    texts = (("rms_hu", "RMS error", "RMS error (HU)"), ("uneven_hu", "Uniformity error", "|Edge minus middle| (HU)"),
             ("cnr_percent", "Contrast to noise", "CNR (% of scatter-free scan)"))
    for ax, (key, title, label) in zip(panels, texts):
        for i, method in enumerate(METHODS):
            color, marker, _ = style[method]
            values = np.array([row["mean"][method][key] for row in result["test_phantoms"]])
            spread = interval(values)
            ax.plot(i + np.linspace(-0.25, 0.25, len(values)), np.maximum(values, 0.1), marker, color=color, ms=3, alpha=0.5, mew=0)
            low, high = spread["interval_95"]
            ax.errorbar(i, spread["mean"], [[spread["mean"] - max(low, 0.1)], [high - spread["mean"]]], fmt="_", color="black", ms=14, lw=1.2, capsize=3)
        ax.set(title=title, ylabel=label, xticks=range(4), xlim=(-0.6, 3.6))
        ax.set_xticklabels(["None", "Constant", "Kernel", "Network"], rotation=45, ha="right")
    for ax, limits, ticks in ((panels[0], (4, 320), (5, 10, 30, 100, 300)), (panels[1], (1.6, 200), (2, 5, 10, 30, 100))):
        ax.set(yscale="log", ylim=limits, yticks=ticks, yticklabels=ticks)
        ax.minorticks_off()
    panels[2].set_ylim(bottom=0)
    last, names = panels[3], [row["name"].removeprefix("unlike_").capitalize() for row in result["unlike_phantoms"]]
    for method in METHODS:
        color, marker, text = style[method]
        last.plot(range(5), [row["mean"][method]["rms_hu"] for row in result["unlike_phantoms"]], marker, color=color, ms=5, label=text)
    last.set(title="Unlike phantoms", ylabel="RMS error (HU)", yscale="log", xticks=range(5), xlim=(-0.5, 4.5),
             ylim=(3.5, 260), yticks=(5, 10, 30, 100, 200), yticklabels=(5, 10, 30, 100, 200))
    last.minorticks_off()
    last.set_xticklabels(names, rotation=45, ha="right")
    bottom.legend(*last.get_legend_handles_labels(), loc="outside lower center", ncols=4)
    bottom.suptitle("Left: 10 test phantoms from the training recipe, mean of 3 scans each. Black: mean and 95% interval", fontsize=9, x=0.01, ha="left")
    fig.savefig(path, dpi=300)
    return fig


def main(*arguments):
    only_figure = arguments[:1] == ("figure",)
    folder = arguments[1:2] if only_figure else arguments[:1]
    folder = Path(folder[0]) if folder else ROOT / "results" / "stage6"
    if only_figure:
        return figure(json.loads((folder / "stage6.json").read_text()), np.load(folder / "pictures.npz"), folder / "stage6_comparison.png")
    stages = {4: ROOT / "results" / "stage4", 5: ROOT / "results" / "stage5", 6: folder}
    stages = {k: dict(np.load(path / "scatter_views.npz")) for k, path in stages.items()}
    settings = json.loads((ROOT / "results" / "stage4" / "stage4.json").read_text())["settings"]
    nets, _ = s5.load_all(ROOT / "results" / "stage5")
    chosen = [(f"unlike_{name}", p, 4500 + k) for k, (name, p) in enumerate(phantoms.unlike_phantoms().items())]
    chosen += [(name, p, 500 + k) for k, (name, p) in enumerate(sim.test_phantoms())]
    rows, pictures = [], {}
    for name, phantom, seed in chosen:
        start = time.time()
        row, picture = one_phantom(name, phantom, scans_of(name, stages), settings, nets, seed)
        rows.append(row)
        pictures.update(picture)
        print(f"{name}: " + ", ".join(f"{m} {row['mean'][m]['rms_hu']:.1f}" for m in METHODS)
              + f" HU RMS, network fails: {row['network_fails']}, {time.time() - start:.0f} s", flush=True)
    alike, unlike = ([r for r in rows if r["name"].startswith("unlike") == flag] for flag in (False, True))
    result = dict(label="SIMULATED: ray-traced primary, GEANT4 scatter, quantum noise", summary=summarise(alike),
                  test_phantoms=alike, unlike_phantoms=unlike)
    (folder / "stage6.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(folder / "pictures.npz", **pictures)
    figure(result, pictures, folder / "stage6_comparison.png")
    print(json.dumps(result["summary"], indent=1))
    return result


if __name__ == "__main__":
    main(*sys.argv[1:3])
