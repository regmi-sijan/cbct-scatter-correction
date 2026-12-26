"""Tests for Stage 6. The GEANT4 test is skipped where GATE is not installed."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import config as c, experiment as ex, gate_runs, phantoms  # noqa: E402

UNLIKE = phantoms.unlike_phantoms()


def test_unlike_phantoms_are_valid():
    for p in UNLIKE.values():
        assert np.hypot(p.body.x, p.body.z) + p.body.radius < c.field_of_view_radius_mm()
        assert all(np.hypot(q.x - p.body.x, q.z - p.body.z) + q.radius <= p.body.radius - 4.99 for q in p.inserts)
        for a, b in itertools.combinations(p.inserts, 2):
            apart = np.hypot(a.x - b.x, a.z - b.z)
            assert apart > a.radius + b.radius or apart + b.radius < a.inner_radius


def test_a_tube_has_the_right_wall():
    tube = phantoms.Cylinder("bone", 84.0, inner_radius=78.0)
    source, ahead = np.array([0.0, 0.0, -1000.0]), np.array([[0.0, 0.0, 1.0]])
    assert phantoms.chord(tube, source, ahead) == pytest.approx(12.0)  # two walls of 6 mm
    beside = np.array([80.0, 0.0, -1000.0])
    assert phantoms.chord(tube, beside, ahead) == pytest.approx(2 * np.sqrt(84.0**2 - 80.0**2))


def test_measures_find_known_values():
    for name in ("shifted", "skull", "chest"):
        phantom = UNLIKE[name]
        zones = ex.Zones(phantom)
        cup = 10.0 * (zones.r / phantom.body.radius) ** 2
        flat = np.zeros_like(cup)
        assert ex.cupping(flat, phantom) == 0 and 4.0 < ex.cupping(cup, phantom) < 9.0
        image = flat.copy()
        for part in phantom.inserts:
            image[zones.distance(part) <= part.radius] = 50.0
        noise = np.random.default_rng(1).normal(0, 5.0, image.shape)
        rods, everywhere = ex.contrast_and_noise(image, image + noise, phantom)
        assert len(rods) == sum(part.inner_radius == 0 for part in phantom.inserts)
        if name != "skull":  # the simple picture above also fills the hole of the skull
            assert all(rod["contrast_hu"] == pytest.approx(50.0) for rod in rods)
        assert all(rod["noise_hu"] == pytest.approx(5.0, rel=0.05) for rod in rods)
        assert everywhere == pytest.approx(5.0, rel=0.01)


@pytest.mark.parametrize("name", ["shifted", "skull"])
def test_geant4_and_ray_tracing_agree_on_the_new_shapes(name):
    pytest.importorskip("opengate")
    view = gate_runs.run_jobs(gate_runs.scan_view, [dict(phantom=UNLIKE[name], angle_deg=90.0, photons=300_000, seed=6)])[0]
    simulated, traced = view["primary_kev"] / view["open_kev"], ex.coarse_primary(UNLIKE[name], 4)[1]
    columns = simulated.mean(0), traced.mean(0)
    assert simulated.mean() == pytest.approx(traced.mean(), rel=0.02)
    assert np.abs(columns[0] - columns[1]).max() < 0.05  # a shift the wrong way gives a much larger difference


def test_averages_and_intervals():
    sys.path.insert(0, str(ROOT / "scripts"))
    import stage6_comparison as s6

    assert s6.average([dict(a=1.0, b=[1.0, 3.0]), dict(a=3.0, b=[3.0, 5.0])]) == dict(a=2.0, b=[2.0, 4.0])
    result = s6.interval([1.0, 2.0, 3.0])
    assert result["mean"] == pytest.approx(2.0)
    assert result["interval_95"] == pytest.approx([2.0 - 2.4841, 2.0 + 2.4841], abs=1e-3)  # t = 4.3027, 2 degrees of freedom
