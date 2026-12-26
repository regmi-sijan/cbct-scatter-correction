"""Tests for Stage 2. The GEANT4 test is skipped where GATE is not installed."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import stage2_narrow_beam as s2  # noqa: E402
from cbct_scatter import gate_runs, nist  # noqa: E402


def test_attenuation_formula():
    value, error = s2.mu_over_rho(count=100_000 * math.exp(-2), photons=100_000)
    assert value == pytest.approx(0.2)
    assert error == pytest.approx(math.sqrt((1 - math.exp(-2)) / (math.exp(-2) * 100_000)) / 10)


def test_geant4_water_at_60_kev():
    pytest.importorskip("opengate")
    r = gate_runs.run_jobs(gate_runs.narrow_beam, [dict(energy_kev=60, photons=100_000, seed=7)])[0]
    value, error = s2.mu_over_rho(r["unscattered"], r["photons"])
    assert abs(value - nist.MU_RHO["water"][3]) < 0.02 * value + 3 * error
    assert r["unscattered"] <= r["small"] < r["wide"]
