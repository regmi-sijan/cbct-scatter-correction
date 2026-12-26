"""Stage 7: does a new run give the published main table? Simulated data.

First copy the saved GEANT4 images and run the comparison again in a new folder:
      mkdir again && cp results/stage6/scatter_views.npz again/
      python scripts/stage6_comparison.py again          (needs PyTorch, about 45 minutes on 2 cores)
Then: python scripts/stage7_check_repeat.py again        (a few seconds)

Compares every number in again/stage6.json with results/stage6/stage6.json and writes
results/stage7/repeat_check.json. It does not repeat the GEANT4 simulation or the training.
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def numbers(item, path=""):
    """All numbers in nested lists and dictionaries, with their place."""
    if isinstance(item, dict):
        return [pair for key in item for pair in numbers(item[key], f"{path}/{key}")]
    if isinstance(item, list):
        return [pair for i, value in enumerate(item) for pair in numbers(value, f"{path}/{i}")]
    return [(path, float(item))] if isinstance(item, (int, float)) and not isinstance(item, bool) else []


def compare(published, repeated):
    a, b = numbers(published), numbers(repeated)
    assert [place for place, _ in a] == [place for place, _ in b], "the two files do not hold the same items"
    difference = np.abs(np.array([x for _, x in a]) - np.array([x for _, x in b]))
    table = {m: [round(r["summary"]["methods"][m]["rms_hu"]["mean"], 2) for r in (published, repeated)] for m in published["summary"]["methods"]}
    return dict(numbers_compared=len(a), largest_difference=float(difference.max()), place_of_largest_difference=a[int(difference.argmax())][0],
                mean_rms_hu_published_and_repeated=table, main_table_repeated=all(abs(x - y) < 0.05 for x, y in table.values()))


def main(folder, out=None):
    out = Path(out) if out else ROOT / "results" / "stage7"
    out.mkdir(parents=True, exist_ok=True)
    published, repeated = (json.loads((Path(p) / "stage6.json").read_text()) for p in (ROOT / "results" / "stage6", folder))
    result = dict(label="SIMULATED", **compare(published, repeated), system=f"{platform.system()} {platform.machine()}, Python {platform.python_version()}")
    (out / "repeat_check.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main(*sys.argv[1:3])
