"""Stage 3, part 1: simulate the scatter of a full scan with GEANT4. Simulated data.

Run:  python scripts/stage3_simulate.py [output folder]      (needs GATE)
Writes scatter_views.npz (default folder: results/stage3)

Three sets of views, all with different random seeds:
  reference : insert phantom, 36 angles, 10 million photons each (two halves of 5 million)
  shortcut  : insert phantom, 16 angles, 3 million photons each
  water     : plain water cylinder, 1 angle, 20 million photons. It looks the same from
              every side, so one angle is enough.
Every finished view is saved in <output folder>/tmp. If the run stops, start it again:
it continues where it stopped.
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import gate_runs, phantoms  # noqa: E402

REFERENCE_ANGLES, REFERENCE_PHOTONS = np.arange(36) * 10.0, 5_000_000  # per half
SHORTCUT_ANGLES, SHORTCUT_PHOTONS = np.arange(16) * 22.5, 3_000_000
IMAGES = ("primary_counts", "primary_kev", "scatter_counts", "scatter_kev")


def jobs(folder):
    insert, water = phantoms.insert_phantom(), phantoms.water_cylinder()
    rows = [("water", 0.0, k, water, 5_000_000, 6000 + k) for k in range(4)]
    rows += [("shortcut", a, 0, insert, SHORTCUT_PHOTONS, 5000 + i) for i, a in enumerate(SHORTCUT_ANGLES)]
    rows += [("reference", a, k, insert, REFERENCE_PHOTONS, 4000 + 100 * k + i)
             for i, a in enumerate(REFERENCE_ANGLES) for k in range(2)]
    return [(name, k, dict(phantom=p, angle_deg=a, photons=n, seed=seed, out=str(folder / f"{name}_{a:05.1f}_{k}.npz")))
            for name, a, k, p, n, seed in rows]


def main(out=None, workers=2):
    out = Path(out) if out else ROOT / "results" / "stage3"
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    start, table = time.time(), jobs(out / "tmp")
    views = gate_runs.run_jobs(gate_runs.scan_view, [job for _, _, job in table], workers)
    result = {}
    for name in ("reference", "shortcut", "water"):
        chosen = [(k, v) for (n, k, _), v in zip(table, views) if n == name]
        halves = sorted({k for k, _ in chosen})
        for key in IMAGES:  # shape: (half, angle, v, u)
            result[f"{name}_{key}"] = np.stack([[v[key] for k, v in chosen if k == h] for h in halves])
        result[f"{name}_angles_deg"] = np.array([float(v["angle_deg"]) for k, v in chosen if k == 0])
        result[f"{name}_open_kev"] = float(chosen[0][1]["open_kev"])  # per pixel and per half
        result[f"{name}_photons"] = int(sum(int(v["photons"]) for _, v in chosen))
    np.savez_compressed(out / "scatter_views.npz", **result)
    seconds = sum(float(v["seconds"]) for v in views)
    print(f"{len(views)} runs, {seconds / 60:.1f} min of GEANT4 time on one core, "
          f"{(time.time() - start) / 60:.1f} min in total for this call")


if __name__ == "__main__":
    main(*sys.argv[1:2])
