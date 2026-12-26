"""How much does the assumed anode angle matter? All results are simulated.

Run:  python scripts/stage1_check_anode_angle.py [output folder]
Writes anode_angle.json (default folder: results/stage1)

The anode angle (14 degrees) is an assumption. Here the tube really has another angle,
but we still use the water correction made for 14 degrees. The error is the HU value we
would then read in water, for rays through 20 cm of water. No scatter, no noise.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import config as c, scan  # noqa: E402
from cbct_scatter.materials import attenuation  # noqa: E402

E_REF, WATER_MM = 60.0, 200.0


def main(folder=None, angles=(8, 10, 12, 14, 16, 18, 20)):
    assumed = c.ANODE_ANGLE_DEG
    correct = scan.water_correction(*scan.tube_spectrum(), E_REF)
    expected = WATER_MM * float(attenuation("water", E_REF)[0])
    rows = []
    for angle in angles:
        c.ANODE_ANGLE_DEG = float(angle)
        energy, weight = scan.tube_spectrum()  # weight = photon number x energy
        fluence = weight / energy
        measured = -np.log(np.exp(-WATER_MM * attenuation("water", energy)) @ weight)
        rows.append(dict(anode_angle_deg=angle, mean_energy_kev=float((fluence * energy).sum() / fluence.sum()),
                         water_error_hu=float(1000 * (correct(np.array([measured]))[0] / expected - 1))))
    c.ANODE_ANGLE_DEG = assumed
    result = dict(label="SIMULATED, no scatter, no noise", assumed_angle_deg=assumed, water_mm=WATER_MM, rows=rows)
    folder = Path(folder) if folder else ROOT / "results" / "stage1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "anode_angle.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:2])
