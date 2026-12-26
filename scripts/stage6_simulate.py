"""Stage 6, part 1: more GEANT4 scatter. Simulated data.

Run:  python scripts/stage6_simulate.py [output folder]      (needs GATE)
Writes phantoms.json and scatter_views.npz (default folder: results/stage6)

unlike_...      : 5 phantoms that do not look like the training phantoms, one GEANT4 scan each
..._run2, _run3 : two more scans of each of the 10 test phantoms, with new random seeds.
                  The first scan is the one of Stage 4 (test) and Stage 5 (extra).
Each scan has 16 angles with 3 million photons, as before. If the run stops, start it again:
it continues where it stopped.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import stage4_simulate as s4  # noqa: E402
from cbct_scatter import phantoms  # noqa: E402


def test_phantoms():
    """The 10 test phantoms of Stage 5."""
    return ([(f"test{k:02d}", p) for k, p in enumerate(phantoms.phantom_set()["test"])]
            + [(f"extra{k:02d}", p) for k, p in enumerate(phantoms.extra_test_phantoms())])


def cases():
    return ([(f"unlike_{name}", p) for name, p in phantoms.unlike_phantoms().items()]
            + [(f"{name}_run{run}", p) for run in (2, 3) for name, p in test_phantoms()])


def main(folder=None):
    s4.simulate(cases(), 30_000, Path(folder) if folder else ROOT / "results" / "stage6")


if __name__ == "__main__":
    main(*sys.argv[1:2])
