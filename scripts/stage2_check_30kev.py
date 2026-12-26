"""Stage 2, follow-up: is the 30 keV difference from NIST chance or real? Simulated data.

Run:  python scripts/stage2_check_30kev.py [output folder]      (needs GATE)
Writes check_30kev.json (default folder: results/stage2)

The main check at 30 keV is repeated with new random seeds, with half the water, and
with two other GEANT4 physics lists. If the difference stays, it is not chance.
It also reports how much of our 125 kVp beam lies near 30 keV.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import gate_runs, materials, nist, scan  # noqa: E402

CASES = [("same list, new seeds", 100.0, gate_runs.PHYSICS), ("same list, 5 cm of water", 50.0, gate_runs.PHYSICS),
         ("Livermore list", 100.0, "G4EmLivermorePhysics"), ("Penelope list", 100.0, "G4EmPenelopePhysics")]
RUNS, PHOTONS = 4, 250_000


def main(out=None):
    out = Path(out) if out else ROOT / "results" / "stage2"
    jobs = [dict(energy_kev=30, photons=PHOTONS, seed=3000 + 10 * i + k, thickness_mm=t, physics=p)
            for i, (_, t, p) in enumerate(CASES) for k in range(RUNS)]
    done = gate_runs.run_jobs(gate_runs.narrow_beam, jobs)
    reference, rows = nist.MU_RHO["water"][nist.KEV.index(30)], []
    for i, (name, t, physics) in enumerate(CASES):
        group = done[i * RUNS:(i + 1) * RUNS]
        n, cm = RUNS * PHOTONS, t / 10
        passed = sum(r["unscattered"] for r in group) / n
        value, error = -math.log(passed) / cm, math.sqrt((1 - passed) / (passed * n)) / cm
        rows.append(dict(case=name, physics_list=physics, water_cm=cm, photons=n, geant4_cm2_per_g=value,
                         difference_percent=100 * (value / reference - 1), difference_1sigma_percent=100 * error / reference))
    energy, signal = scan.tube_spectrum()  # signal = photons x energy, what the detector adds up
    behind = signal * np.exp(-200.0 * materials.attenuation("water", energy))
    share = {name: 100 * float(s[energy <= 35].sum() / s.sum())
             for name, s in (("open beam", signal), ("behind 20 cm of water", behind))}
    result = dict(label="SIMULATED (GEANT4 through GATE 10)", nist_cm2_per_g=reference, rows=rows,
                  percent_of_detector_signal_up_to_35_kev=share)
    (out / "check_30kev.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:2])
