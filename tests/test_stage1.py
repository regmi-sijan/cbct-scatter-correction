"""Tests for Stage 1. Run from the project folder:  python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cbct_scatter import nist, phantoms, scan  # noqa: E402
from cbct_scatter.materials import attenuation, mass_attenuation  # noqa: E402

@pytest.mark.parametrize("material", nist.MU_RHO)
def test_attenuation_agrees_with_nist(material):
    assert mass_attenuation(material, nist.KEV) == pytest.approx(nist.MU_RHO[material], rel=0.02)


def test_path_length_agrees_with_stepping_along_the_ray():
    rod = phantoms.Cylinder("bone", 14.0, x=60.0, z=-10.0, half_length=40.0)
    rng, source = np.random.default_rng(1), np.array([0.0, 0.0, 1000.0])
    target = np.stack([rng.uniform(40, 80, 200), rng.uniform(-60, 60, 200), np.zeros(200)], -1)
    direction = target - source
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    t = np.arange(850, 1150, 0.02)
    points = source + t[None, :, None] * direction[:, None, :]
    inside = ((points[..., 0] - 60) ** 2 + (points[..., 2] + 10) ** 2 < 14**2) & (np.abs(points[..., 1]) < 40)
    exact = phantoms.chord(rod, source, direction)
    assert (exact > 0).sum() > 50 and (exact == 0).sum() > 20
    assert exact == pytest.approx(inside.sum(1) * 0.02, abs=0.05)


def test_water_correction_is_exact_for_water():
    energy, weight = scan.tube_spectrum()
    thickness = np.array([0.0, 10.0, 100.0, 200.0, 300.0])
    measured = -np.log(np.exp(-np.outer(thickness, attenuation("water", energy))) @ weight)
    expected = thickness * attenuation("water", 60.0)[0]
    assert scan.water_correction(energy, weight, 60.0)(measured) == pytest.approx(expected, abs=1e-4)


def test_small_reconstruction_has_right_values_in_right_places():
    geometry, det = scan.make_geometry(120), scan.Detector(pixel=2.0, height=80.0)
    phantom = phantoms.insert_phantom()
    volume = scan.fdk(scan.project(phantom, geometry, det, [60.0], [1.0]), geometry, det, size=(224, 3, 224))
    middle, axis = volume[:, 1, :], scan.voxel_axes((224,))[0]
    for rod in phantom.inserts:
        zz, xx = np.meshgrid(axis, axis, indexing="ij")
        value = middle[(xx - rod.x) ** 2 + (zz - rod.z) ** 2 < 8**2].mean()
        assert value == pytest.approx(attenuation(rod.material, 60.0)[0], rel=0.04)
