"""Tests for Stage 3. The GEANT4 test is skipped where GATE is not installed."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import config as c, gate_runs, phantoms, scan, scatter  # noqa: E402


def test_gantry_frame_puts_a_rod_where_ray_tracing_sees_it():
    rod = phantoms.Cylinder("bone", 5.0, x=60.0, z=-20.0)
    geometry, detector = scan.make_geometry(12), scan.Detector(pixel=1.0, height=10.0)
    for i, angle in enumerate(np.degrees(geometry.GetGantryAngles())):
        frame = scan.gantry_frame(angle)
        assert frame @ frame.T == pytest.approx(np.eye(3), abs=1e-9)
        u, v, depth = frame @ [rod.x, 0.0, rod.z]
        length = phantoms.chord(rod, *scan.rays(geometry, i, detector))[5]
        seen = (length * detector.u).sum() / length.sum()
        assert seen == pytest.approx(u * c.SDD_MM / (c.SAD_MM + depth), abs=0.5)
        assert v == pytest.approx(0.0, abs=1e-9)


def test_smoothing_and_interpolation_keep_a_smooth_pattern():
    angles, wanted = np.arange(16) * 22.5, np.arange(360.0)
    pattern = lambda a: 1 + 0.3 * np.cos(np.radians(a)) + 0.1 * np.sin(2 * np.radians(a))  # noqa: E731
    images = pattern(angles)[:, None, None] * np.ones((16, 30, 40))
    detector = scan.Detector(pixel=5.0)
    result = scatter.full_scatter(images, angles, wanted, detector, sigma_mm=25.0)
    assert result.shape == (360, 60, 80)
    assert np.abs(result / pattern(wanted)[:, None, None] - 1).max() < 2e-3


def test_fine_pixels_are_in_the_right_place():
    detector = scan.Detector(pixel=2.0)
    coarse = scan.Detector(pixel=10.0)
    image = 1.0 + 0.002 * coarse.u[None, :] - 0.001 * coarse.v[:, None]
    fine = scatter.to_detector(image[None], detector)[0]
    expected = 1.0 + 0.002 * detector.u[None, :] - 0.001 * detector.v[:, None]
    assert fine[10:-10, 10:-10] == pytest.approx(expected[10:-10, 10:-10], rel=1e-2)


def test_geant4_primary_agrees_with_ray_tracing():
    pytest.importorskip("opengate")
    phantom = phantoms.insert_phantom()
    view = gate_runs.run_jobs(gate_runs.scan_view, [dict(phantom=phantom, angle_deg=0.0, photons=300_000, seed=5)])[0]
    energy, weight = scan.tube_spectrum()
    traced = np.exp(-scan.project(phantom, scan.make_geometry(1), scan.Detector(), energy, weight)[0])
    traced = traced.reshape(30, 10, 40, 10).mean((1, 3))
    simulated = view["primary_kev"] / view["open_kev"]
    assert simulated.mean() == pytest.approx(traced.mean(), rel=0.02)
    assert view["scatter_counts"].sum() > 0
