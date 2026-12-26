"""Tests for Stage 5. The network tests are skipped where PyTorch is not installed."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import corrections as cor, phantoms, scan  # noqa: E402


def test_noise_has_the_right_size_and_no_bias():
    signal = np.full((400, 400), 0.02)
    noisy = scan.add_quantum_noise(signal, 1.0, np.random.default_rng(1))
    photons = 0.02 * scan.photons_per_mm2()
    assert noisy.mean() == pytest.approx(0.02, rel=1e-3)
    assert noisy.std() / 0.02 == pytest.approx(np.sqrt(1.095 / photons), rel=0.02)  # 1.095 = <E^2> / <E>^2


def test_extra_phantoms_are_new():
    old = {p for members in phantoms.phantom_set().values() for p in members}
    extra = phantoms.extra_test_phantoms()
    assert extra == phantoms.extra_test_phantoms() and len(extra) == 5
    assert not old & set(extra)


def test_network_uses_the_same_error_as_the_kernel():
    torch = pytest.importorskip("torch")
    from cbct_scatter import network

    rng = np.random.default_rng(2)
    primary, true, guess = (rng.uniform(a, b, (3, 30, 40)) for a, b in ((0.01, 1.0), (0.005, 0.015), (0.0, 0.05)))
    ours = network.line_error(*(torch.tensor(x) for x in (guess, primary + true, primary))).numpy()
    assert ours == pytest.approx(cor.line_error(guess, primary + true, primary))


def test_network_can_learn_and_repeats_itself():
    pytest.importorskip("torch")
    from cbct_scatter import network

    ramp = np.linspace(0.05, 1.0, 40)[None, None, :] * np.ones((32, 30, 1))
    primary = ramp * np.random.default_rng(3).uniform(0.5, 1.0, (32, 1, 1))
    data = (primary, 0.02 * primary.mean((1, 2), keepdims=True) * np.ones_like(primary))
    quiet = lambda signal, rng: signal  # noqa: E731
    first, history = network.train(data, data, quiet, seed=4, epochs=30)
    second, _ = network.train(data, data, quiet, seed=4, epochs=30)
    assert min(h[1] for h in history) < 0.3 * history[0][1]
    measured = primary + data[1]
    assert network.predict(first, measured).shape == (32, 30, 40)
    assert network.predict(first, measured) == pytest.approx(network.predict(second, measured), rel=1e-4)
