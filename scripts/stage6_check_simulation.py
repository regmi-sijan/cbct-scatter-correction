"""Stage 6, extra check: does GEANT4 agree with ray tracing in the 5 phantoms unlike the training set? Simulated data.

Run:  python scripts/stage6_check_simulation.py [folder]      (needs neither GATE nor PyTorch)
Reads scatter_views.npz and writes simulation_check.json (default folder: results/stage6)

The primary signal (photons that were not scattered) is known from both methods.
1. For every phantom, on the whole detector in 1 cm pixels and all 16 angles: the mean signal of
   GEANT4 divided by ray tracing, and the spread of (difference / statistical noise). 1 is perfect for both.
2. For the large phantom, in the middle 2 cm of the detector height: the mean signal in the outer
   columns, with ray-tracing pixels of 2.5 mm (used everywhere for 1 cm pixels), 1 mm and 0.5 mm.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import experiment as ex, phantoms, scan  # noqa: E402


def main(folder=None):
    folder = Path(folder) if folder else ROOT / "results" / "stage6"
    views = np.load(folder / "scatter_views.npz")
    n, open_kev, unlike = len(views["angles_deg"]), float(views["open_kev"]), phantoms.unlike_phantoms()
    energy, weight = scan.tube_spectrum()
    extra_noise = (weight * energy**2).sum() * weight.sum() / (weight * energy).sum() ** 2  # the detector adds up energy
    rows = {}
    for name, phantom in unlike.items():
        simulated, traced = views[f"unlike_{name}_primary_kev"] / open_kev, ex.coarse_primary(phantom, n)
        noise = simulated * np.sqrt(extra_noise / views[f"unlike_{name}_primary_counts"])
        rows[name] = dict(mean_geant4_over_ray_tracing=float(simulated.mean() / traced.mean()),
                          spread_of_difference_over_noise=float(((simulated - traced) / noise).std()))
        print(name, rows[name])
    outer, columns = [0, 1, 2, -3, -2, -1], {}
    columns["geant4"] = (views["unlike_large_primary_kev"] / open_kev)[:, 14:16].mean((0, 1))[outer]
    for pixel in (2.5, 1.0, 0.5):
        detector = scan.Detector(pixel=pixel, height=20.0)
        fine = np.exp(-scan.project(unlike["large"], scan.make_geometry(n), detector, energy, weight))
        columns[f"ray_tracing_{pixel}_mm"] = fine.mean((0, 1)).reshape(-1, int(round(ex.COARSE_MM / pixel))).mean(1)[outer]
    columns = {key: (100 * value).tolist() for key, value in columns.items()}
    print(json.dumps(columns, indent=1))
    result = dict(label="SIMULATED", phantoms=rows, large_phantom_outer_columns_percent_of_open_beam=columns)
    (folder / "simulation_check.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main(*sys.argv[1:2])
