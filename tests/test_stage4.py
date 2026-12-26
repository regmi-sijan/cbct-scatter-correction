"""Tests for Stage 4."""
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import config as c, corrections as cor, experiment as ex, phantoms  # noqa: E402


def test_phantom_set_is_fixed_and_valid():
    groups = phantoms.phantom_set()
    assert groups == phantoms.phantom_set()
    assert [len(groups[g]) for g in ("train", "validation", "test")] == [16, 3, 5]
    everything = [p for members in groups.values() for p in members]
    assert len(set(everything)) == 24  # no phantom is used twice
    for p in everything:
        assert 80 <= p.body.radius <= 120 < c.field_of_view_radius_mm()
        assert "bone" in p.materials()
        assert all(np.hypot(r.x, r.z) + r.radius <= p.body.radius - 4.99 for r in p.inserts)
        assert all(np.hypot(a.x - b.x, a.z - b.z) > a.radius + b.radius for a, b in itertools.combinations(p.inserts, 2))


def made_up_scan(factor, width):
    """Primary of a small phantom, plus scatter that follows the kernel exactly."""
    primary = ex.coarse_primary(phantoms.water_cylinder(), 2)
    measured = primary.copy()
    for _ in range(60):  # the kernel uses the measured signal, so repeat until nothing changes
        measured = primary + factor * cor.kernel_shape(measured, width)
    return primary, measured


def test_fit_finds_the_right_factor_and_removes_the_scatter():
    primary, measured = made_up_scan(0.2, 80.0)
    shape = cor.kernel_shape(measured, 80.0)
    a = cor.fit_factor([shape], [measured], [primary])
    assert abs(a / 0.2 - 1) < 1e-3
    assert cor.rms(cor.line_error(a * shape, measured, primary)) < 1e-3
    assert cor.rms(cor.line_error(0 * shape, measured, primary)) > 0.05


def test_correction_never_removes_more_than_90_percent():
    measured = np.array([1.0, 0.1, 0.01])
    left = cor.subtract(measured, np.array([-1.0, 0.05, 5.0]))
    assert np.allclose(left, [1.0, 0.05, 0.001])


def test_kernel_spreads_scatter_without_losing_it():
    measured = np.ones((1, 30, 40))
    measured[0, 15, 20] = np.exp(-1.0)
    assert np.isclose(cor.kernel_shape(measured, 20.0).sum(), np.exp(-1.0), rtol=1e-3)


def test_compare_reports_a_known_error():
    phantom = phantoms.insert_phantom()
    x, _ = ex.grids()
    result = ex.compare(np.full(x.shape, 10.0), np.zeros(x.shape), phantom)
    assert np.isclose(result["rms_hu"], 10.0) and np.isclose(result["largest_voxel_hu"], 10.0)
    assert set(result["mean_error_hu_by_material"]) == {"water", "fat", "lung", "bone"}
