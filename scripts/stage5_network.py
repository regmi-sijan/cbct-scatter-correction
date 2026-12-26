"""Stage 5: does a small neural network beat the kernel? Simulated data, with quantum noise.

Run:  python scripts/stage5_network.py [folder]          (needs PyTorch, no GATE)
      python scripts/stage5_network.py test [folder]     (uses the saved networks, no training)
Reads results/stage4/scatter_views.npz and stage4.json (phantoms and settings of Stage 4), and
<folder>/scatter_views.npz (5 more test phantoms, made by "stage4_simulate.py extra").
Writes networks.pt, stage5.json and stage5_network.png (default folder: results/stage5).

Rules, fixed before the run:
  1. The network is trained on the 16 training phantoms of Stage 4 and minimises the same error
     as the fit of the kernel. All views and flipped copies of a phantom stay in one group.
  2. The 3 validation phantoms choose the moment to stop.
  3. 5 networks are trained from different random starts. The score of a phantom is the mean of
     the 5 RMS errors, so no lucky network is picked.
  4. The test set has 10 phantoms: 5 from Stage 4 and 5 new ones.
  5. The constant and the kernel keep their Stage 4 settings.
  6. Every method gets the same noisy signal.
Decision: the network is kept only if the 95% interval of its gain over the kernel stays above
zero. Otherwise it is dropped.

The main error is measured without quantum noise in the image: each method estimates the scatter
from the noisy signal, and this estimate is subtracted from the noise-free signal. So the error
shows the scatter correction alone. The error with noise in the image is reported too.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import stage4_corrections as s4  # noqa: E402
from cbct_scatter import config as c, corrections as cor, experiment as ex, phantoms, scan, scatter  # noqa: E402

TRAINING_VIEWS = 64   # per phantom, evenly spaced; the scatter between the 16 simulated angles is interpolated
SEEDS = (1, 2, 3, 4, 5)
METHODS = ("none", "constant", "kernel", "network")


def coarse_noise(signal, rng):
    return scan.add_quantum_noise(signal, ex.COARSE_MM, rng)


def dataset(group, members, views):
    """Primary and true scatter on 1 cm pixels for many views of every phantom of one group."""
    angles = np.arange(TRAINING_VIEWS) * 360.0 / TRAINING_VIEWS
    primary, true = [], []
    for k, phantom in enumerate(members):
        primary.append(ex.coarse_primary(phantom, TRAINING_VIEWS))
        smooth = scatter.smooth(s4.load_views(views, f"{group}{k:02d}"), ex.SIGMA_MM)
        true.append(np.maximum(scatter.interpolate_angles(smooth, views["angles_deg"], angles), 0.0))
    return np.concatenate(primary), np.concatenate(true)


def train_all(groups, views, folder, epochs=150):
    import torch

    from cbct_scatter import network

    training, validation = (dataset(g, groups[g], views) for g in ("train", "validation"))
    nets, log = [], []
    for seed in SEEDS:
        start = time.time()
        net, history = network.train(training, validation, coarse_noise, seed, epochs, report=lambda t: print(t, flush=True))
        log.append(dict(seed=seed, seconds=round(time.time() - start, 1), best_pass=int(np.argmin([h[1] for h in history])) + 1,
                        validation_line_error=float(min(h[1] for h in history)), history=history))
        nets.append(net)
    torch.save(dict(weights=[n.state_dict() for n in nets], log=log), folder / "networks.pt")
    return nets, log


def load_all(folder):
    import torch

    from cbct_scatter import network

    saved, nets = torch.load(folder / "networks.pt", weights_only=True), []
    for weights in saved["weights"]:
        net = network.SmallUNet()
        net.load_state_dict(weights)
        nets.append(net)
    return nets, saved["log"]


def test(cases, settings, nets):
    from cbct_scatter import network

    rows, pictures = [], None
    for k, (name, phantom, views) in enumerate(cases):
        e = ex.Experiment(phantom, s4.load_views(views, name), views["angles_deg"])
        rng = np.random.default_rng(500 + k)
        noisy_coarse = coarse_noise(e.measured_coarse, rng)
        noisy = scan.add_quantum_noise(e.measured, ex.DETECTOR.pixel, rng)
        reference, middle = e.image(e.primary), slice(12, 18)
        guesses = {m: [s4.estimate(m, noisy_coarse, settings)] for m in ("none", "constant", "kernel")}
        guesses["network"] = [network.predict(net, noisy_coarse) for net in nets]
        errors, images, lines = {}, {}, {}
        for method, members in guesses.items():
            results = []
            for j, guess in enumerate(members):
                fine = e.to_fine(guess)
                image = e.image(cor.subtract(e.measured, fine))
                results.append(ex.compare(image, reference, phantom))
                if j == 0:
                    with_noise = ex.compare(e.image(cor.subtract(noisy, fine)), reference, phantom)["rms_hu"]
                    images[method] = image[:, ex.SIZE[1] // 2] - reference[:, ex.SIZE[1] // 2]
                    lines[method] = guess[0, middle].mean(0)
            materials = results[0]["mean_error_hu_by_material"]
            errors[method] = dict(
                rms_hu=float(np.mean([r["rms_hu"] for r in results])), rms_hu_of_each_network=[r["rms_hu"] for r in results],
                percentile_99_hu=float(np.mean([r["percentile_99_hu"] for r in results])),
                largest_voxel_hu=float(max(r["largest_voxel_hu"] for r in results)),
                rms_hu_with_quantum_noise=float(with_noise),
                mean_error_hu_by_material={m: float(np.mean([r["mean_error_hu_by_material"][m] for r in results])) for m in materials})
        floor = s4.noise_of_the_truth(e, views, name, reference, seed=700 + k)
        rows.append(dict(name=name, diameter_mm=2 * phantom.body.radius, rods=[q.material for q in phantom.inserts],
                         noise_of_true_scatter_rms_hu=floor, errors=errors))
        print(f"{name}, {2 * phantom.body.radius:.0f} mm: " + ", ".join(f"{m} {errors[m]['rms_hu']:.1f}" for m in METHODS)
              + f" HU RMS; noise of the true scatter {floor:.1f}", flush=True)
        if name == "test02":  # the same phantom as in the Stage 4 figure
            pictures = dict(errors=images, lines=lines, truth=e.scatter_coarse[0, middle].mean(0), phantom=phantom)
    return rows, pictures


def summarise(rows):
    out = {}
    for method in METHODS:
        errors = [r["errors"][method] for r in rows]
        values = np.array([e["rms_hu"] for e in errors])
        out[method] = dict(rms_hu_mean_of_phantoms=float(values.mean()), rms_hu_standard_deviation=float(values.std(ddof=1)),
                           rms_hu_lowest_and_highest=[float(values.min()), float(values.max())],
                           largest_voxel_hu=float(max(e["largest_voxel_hu"] for e in errors)),
                           rms_hu_with_quantum_noise=float(np.mean([e["rms_hu_with_quantum_noise"] for e in errors])),
                           bone_error_hu_lowest_and_highest=[float(f(e["mean_error_hu_by_material"]["bone"] for e in errors))
                                                             for f in (min, max)])
    return out


def figure(result, pictures, kernel_validation_error, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    style = {"none": ("#D55E00", "s", "--", "No correction"), "constant": ("#6B6B6B", "^", ":", "Constant"),
             "kernel": ("#0072B2", "o", "-", "Kernel"), "network": ("#00664B", "D", "-.", "Network")}
    fig, ((a, b, d), (e, f, g)) = plt.subplots(2, 3, figsize=(7.2, 6.0), layout="constrained")

    half, radius = ex.SIZE[0] / 2, pictures["phantom"].body.radius
    x, z = (axis[:, 0] for axis in ex.grids())
    for ax, method in ((a, "kernel"), (b, "network")):
        shown = np.where(np.hypot(x, z) <= radius - 5, pictures["errors"][method], np.nan)
        im = ax.imshow(shown, cmap="RdBu_r", vmin=-100, vmax=100, origin="lower", extent=[-half, half, -half, half])
        for rod in pictures["phantom"].inserts:
            ax.add_patch(plt.Circle((rod.x, rod.z), rod.radius, fill=False, lw=0.6, color="black"))
            ax.text(rod.x, rod.z, rod.material[0].upper(), ha="center", va="center", fontsize=7)
        ax.set(title=f"HU error: {method}", xlabel="x (mm)", xticks=[-100, 0, 100], yticks=[-100, 0, 100])
    a.set_ylabel("z (mm)")
    b.set_yticklabels([])
    fig.colorbar(im, ax=[a, b], label="HU error", location="bottom", shrink=0.6, aspect=30, ticks=[-100, -50, 0, 50, 100])

    u = np.arange(-195, 200, 10.0)
    d.plot(u, 100 * pictures["truth"], "-", color="black", lw=2.6, label="True scatter")
    for method in ("constant", "kernel", "network"):
        color, _, dash, name = style[method]
        d.plot(u, 100 * pictures["lines"][method], dash, color=color, lw=1.6, label=name)
    d.set(title="Scatter, one view", xlabel="Detector position (mm)", ylabel="Scatter (% of open beam)",
          xticks=[-200, -100, 0, 100, 200], ylim=(0, 3.2), yticks=[0, 0.5, 1.0, 1.5])
    d.legend(loc="upper center")

    rows = sorted(result["test_phantoms"], key=lambda row: row["diameter_mm"])
    size = [row["diameter_mm"] / 10 for row in rows]
    for method in METHODS:
        color, marker, _, name = style[method]
        e.plot(size, [row["errors"][method]["rms_hu"] for row in rows], marker, color=color, ms=4.5, label=name)
    e.plot(size, [row["noise_of_true_scatter_rms_hu"] for row in rows], "x", color="black", ms=4, label="Noise of the truth")
    e.set_yscale("log")
    e.set(title="Error of each test phantom", xlabel="Diameter (cm)", ylabel="RMS error (HU)", ylim=(1, 400), xlim=(15.4, 24.6),
          xticks=[16, 18, 20, 22, 24], yticks=[1, 3, 10, 30, 100, 300], yticklabels=["1", "3", "10", "30", "100", "300"])
    e.minorticks_off()

    gain = result["differences"]["kernel_minus_network"]
    names = [row["name"] for row in result["test_phantoms"]]
    each = [gain["each_phantom_hu"][names.index(row["name"])] for row in rows]
    low, high = gain["interval_95_hu"]
    f.axhline(0, color="#6B6B6B", lw=0.8)
    f.axhspan(low, high, color="#D7F0E5", lw=0, label="95% interval of the mean")
    f.axhline(gain["mean_hu"], color="#00664B", lw=1.4, label="Mean")
    f.plot(size, each, "D", color="#00664B", ms=4.5, label="One phantom")
    top, bottom = max(each + [high]), min(each + [low, 0])
    f.set(title="Gain over the kernel", xlabel="Diameter (cm)", ylabel="Kernel - network (RMS HU)",
          xticks=[16, 18, 20, 22, 24], ylim=(bottom - 0.1 * (top - bottom), top + 1.0 * (top - bottom)))
    f.legend(loc="upper left")

    for k, run in enumerate(result["network"]["training"]):
        g.plot(np.arange(1, len(run["history"]) + 1), [h[1] for h in run["history"]], "-", color="#00664B", lw=0.7, alpha=0.7,
               label="5 networks" if k == 0 else None)
    g.axhline(kernel_validation_error, color="#0072B2", lw=1.4, ls="--", label="Kernel")
    g.set_yscale("log")
    g.set(title="Validation phantoms", xlabel="Pass over the training data", ylabel="RMS line error", ylim=(0.008, 0.3),
          yticks=[0.01, 0.03, 0.1], yticklabels=["0.01", "0.03", "0.1"])
    g.minorticks_off()
    g.legend(loc="upper right")
    fig.legend(*e.get_legend_handles_labels(), loc="outside lower center", ncols=5, columnspacing=1.2, handletextpad=0.4,
               title="Markers in the panel \"Error of each test phantom\"", title_fontsize=8)
    fig.suptitle("Simulated. Scatter estimated from noisy scans; errors measured without quantum noise in the image", fontsize=9, x=0.01, ha="left")
    fig.savefig(path, dpi=300)
    return fig


def main(*arguments):
    only_test = arguments[:1] == ("test",)
    folder = arguments[1:2] if only_test else arguments[:1]
    folder = Path(folder[0]) if folder else ROOT / "results" / "stage5"
    views = dict(np.load(ROOT / "results" / "stage4" / "scatter_views.npz"))
    extra = dict(np.load(folder / "scatter_views.npz"))
    settings = json.loads((ROOT / "results" / "stage4" / "stage4.json").read_text())["settings"]
    groups = phantoms.phantom_set()
    nets, log = load_all(folder) if only_test else train_all(groups, views, folder)
    cases = [(f"test{k:02d}", p, views) for k, p in enumerate(groups["test"])]
    cases += [(f"extra{k:02d}", p, extra) for k, p in enumerate(phantoms.extra_test_phantoms())]
    rows, pictures = test(cases, settings, nets)
    gain = s4.paired_difference(rows, "kernel", "network")
    each = np.array([r["errors"]["network"]["rms_hu_of_each_network"] for r in rows])  # (phantom, network)
    result = dict(
        label="SIMULATED: ray-traced primary, GEANT4 scatter, quantum noise",
        noise=dict(scan_mas=c.SCAN_MAS, photons_per_mm2_and_projection=scan.photons_per_mm2()),
        network=dict(parameters=int(sum(p.numel() for p in nets[0].parameters())), training_views=TRAINING_VIEWS * len(groups["train"]),
                     training=log, rms_hu_mean_of_each_network=[float(v) for v in each.mean(0)]),
        test_phantoms=rows, summary=summarise(rows),
        differences=dict(kernel_minus_network=gain, constant_minus_kernel=s4.paired_difference(rows, "constant", "kernel"),
                         constant_minus_network=s4.paired_difference(rows, "constant", "network")),
        network_kept=bool(gain["interval_95_hu"][0] > 0))
    (folder / "stage5.json").write_text(json.dumps(result, indent=2))
    figure(result, pictures, settings["kernel"]["validation_line_error"], folder / "stage5_network.png")
    print(json.dumps(dict(summary=result["summary"], differences=result["differences"], network_kept=result["network_kept"]), indent=1))
    return result, pictures


if __name__ == "__main__":
    main(*sys.argv[1:3])
