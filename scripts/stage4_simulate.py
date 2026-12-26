"""Stage 4, part 1: GEANT4 scatter for the phantoms of the comparison. Simulated data.

Run:  python scripts/stage4_simulate.py [output folder]      (needs GATE)
      python scripts/stage4_simulate.py extra [output folder]   (5 more test phantoms, for Stage 5)
Writes phantoms.json and scatter_views.npz (default folder: results/stage4, or results/stage5)

16 training, 3 validation and 5 test phantoms. Each has 16 angles with 3 million photons, the
shortcut that passed in Stage 3. Every view has its own random seed. Every finished view is
saved in <output folder>/tmp. If the run stops, start it again: it continues where it stopped.
"""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import gate_runs, phantoms, scan  # noqa: E402

ANGLES, PHOTONS = np.arange(16) * 22.5, 3_000_000


def simulate(chosen, first_seed, out, workers=2):
    """GEANT4 scatter for (name, phantom) pairs. Phantom i, angle j gets the seed first_seed + 100 i + j."""
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    (out / "phantoms.json").write_text(json.dumps({name: asdict(p) for name, p in chosen}, indent=1))
    start = time.time()
    frames = [scan.gantry_frame(a) for a in ANGLES]
    jobs = [dict(phantom=p, angle_deg=a, photons=PHOTONS, seed=first_seed + 100 * i + j, frame=frames[j],
                 out=str(out / "tmp" / f"{name}_{a:05.1f}.npz"))
            for i, (name, p) in enumerate(chosen) for j, a in enumerate(ANGLES)]
    views = gate_runs.run_jobs(gate_runs.scan_view, jobs, workers)
    result = dict(angles_deg=ANGLES, open_kev=float(views[0]["open_kev"]), photons_per_view=PHOTONS)
    for i, (name, _) in enumerate(chosen):  # shape: (angle, v, u)
        for key in ("primary_counts", "primary_kev", "scatter_counts", "scatter_kev"):
            result[f"{name}_{key}"] = np.stack([v[key] for v in views[i * len(ANGLES):(i + 1) * len(ANGLES)]])
    np.savez_compressed(out / "scatter_views.npz", **result)
    seconds = sum(float(v["seconds"]) for v in views)
    print(f"{len(views)} runs, {len(views) * PHOTONS:.3g} photons, {seconds / 60:.1f} min of GEANT4 time on one core, "
          f"{(time.time() - start) / 60:.1f} min in total for this call")


def main(*arguments):
    extra = arguments[:1] == ("extra",)
    folder = arguments[1:2] if extra else arguments[:1]
    out = Path(folder[0]) if folder else ROOT / "results" / ("stage5" if extra else "stage4")
    groups = {"extra": phantoms.extra_test_phantoms()} if extra else phantoms.phantom_set()
    chosen = [(f"{group}{k:02d}", p) for group, members in groups.items() for k, p in enumerate(members)]
    simulate(chosen, 20_000 if extra else 10_000, out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
