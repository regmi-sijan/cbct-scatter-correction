"""Stage 6, extra check: what do the corrections do in the phantoms where the network fails? Simulated data.

Run:  python scripts/stage6_check_failures.py [folder]      (needs PyTorch, no GATE)
Writes failures.json (default folder: results/stage6)

This check was added AFTER the results of stage6_comparison.py were known. It describes the
failures. It does not prove their reason, and nothing is tuned with it.

For the 5 unlike phantoms and for extra03, over all 360 views:
  scatter estimate divided by true scatter, for every method (network: mean and each of the 5 networks),
    in the middle 6 x 10 cm of the detector;
  the highest scatter-to-primary ratio, in the middle 6 x 10 cm and over the full detector width;
  the lowest signal over the full detector width (middle 6 cm of the height), compared with the
    lowest signal of every training phantom.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import stage4_corrections as s4  # noqa: E402
import stage5_network as s5  # noqa: E402
import stage6_comparison as s6  # noqa: E402
import stage6_simulate as sim  # noqa: E402
from cbct_scatter import config as c, experiment as ex, network, phantoms, scatter  # noqa: E402

BOX = (slice(None), slice(12, 18), slice(15, 25))


def coarse_scan(phantom, scatter_views, angles):
    """Primary and true scatter on 1 cm pixels for all 360 views."""
    every_angle = np.arange(c.N_PROJ) * 360.0 / c.N_PROJ
    true = scatter.interpolate_angles(scatter.smooth(scatter_views, ex.SIGMA_MM), angles, every_angle)
    return ex.coarse_primary(phantom, c.N_PROJ), np.maximum(true, 0.0)


def main(folder=None):
    folder = Path(folder) if folder else ROOT / "results" / "stage6"
    stages = {4: ROOT / "results" / "stage4", 5: ROOT / "results" / "stage5", 6: folder}
    stages = {k: dict(np.load(path / "scatter_views.npz")) for k, path in stages.items()}
    settings = json.loads((ROOT / "results" / "stage4" / "stage4.json").read_text())["settings"]
    nets, _ = s5.load_all(ROOT / "results" / "stage5")
    lowest = []
    for k, phantom in enumerate(phantoms.phantom_set()["train"]):
        primary, true = coarse_scan(phantom, s4.load_views(stages[4], f"train{k:02d}"), stages[4]["angles_deg"])
        lowest.append(100 * float((primary + true)[:, 12:18].min()))
    rows = []
    chosen = [(f"unlike_{name}", p) for name, p in phantoms.unlike_phantoms().items()]
    chosen += [(name, p) for name, p in sim.test_phantoms() if name == "extra03"]
    for i, (name, phantom) in enumerate(chosen):
        views, key = s6.scans_of(name, stages)[0]
        primary, true = coarse_scan(phantom, s4.load_views(views, key), views["angles_deg"])
        measured = s5.coarse_noise(primary + true, np.random.default_rng(9000 + i))
        ratio = lambda guess: float(guess[BOX].sum() / true[BOX].sum())  # noqa: E731
        each = [ratio(network.predict(net, measured)) for net in nets]
        rows.append(dict(name=name, estimate_over_truth=dict(
            constant=ratio(s4.estimate("constant", measured, settings)), kernel=ratio(s4.estimate("kernel", measured, settings)),
            network=float(np.mean(each)), each_network=each),
            true_scatter_percent_of_open_beam=100 * float(true[BOX].mean()), highest_scatter_to_primary=float((true / primary)[:, 12:18].max()),
            highest_scatter_to_primary_in_the_middle=float((true / primary)[BOX].max()),
            lowest_signal_percent_of_open_beam=100 * float((primary + true)[:, 12:18].min())))
        print(json.dumps(rows[-1]), flush=True)
    result = dict(label="SIMULATED. Added after the Stage 6 results were known.", phantoms=rows,
                  training_phantoms_lowest_signal_percent=dict(lowest=min(lowest), highest=max(lowest)))
    (folder / "failures.json").write_text(json.dumps(result, indent=1))
    print(result["training_phantoms_lowest_signal_percent"])


if __name__ == "__main__":
    main(*sys.argv[1:2])
