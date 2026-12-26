"""Example: try the corrections on one phantom. Simulated data, without quantum noise.

    python scripts/example.py               the saved chest phantom (no GATE needed, about 1 minute)
    python scripts/example.py skull         another saved phantom: small, large, shifted, skull or chest
    python scripts/example.py my_phantom    MY_PHANTOM below, simulated now (needs GATE, about 5 minutes on 2 cores)

Prints the RMS error of every method and writes example_output/<name>.png and <name>.json.
The network is used only if PyTorch is installed. It is the first of the 5 networks.
"""
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import stage4_corrections as s4  # noqa: E402
import stage4_simulate as simulation  # noqa: E402
from cbct_scatter import config, corrections, experiment as ex, phantoms  # noqa: E402
from cbct_scatter.phantoms import Cylinder, Phantom  # noqa: E402

# Change this phantom as you like. All lengths are in mm.
# Cylinder(material, radius, x, z): material is "water", "fat", "bone" or "lung"; x and z give its place.
# The first cylinder is the body. The rods must lie inside it and must not touch.
MY_PHANTOM = Phantom(Cylinder("water", 100.0), (Cylinder("bone", 12.0, 45.0, 0.0), Cylinder("lung", 25.0, -40.0, 20.0)))
OUT = ROOT / "example_output"


def check(phantom):
    """Stop with a clear message if the phantom cannot be scanned."""
    widest = config.field_of_view_radius_mm()
    if np.hypot(phantom.body.x, phantom.body.z) + phantom.body.radius > widest:
        raise SystemExit(f"The body must stay within {widest:.0f} mm of the axis. Make it smaller or move it to the middle.")
    for i, rod in enumerate(phantom.inserts):
        if np.hypot(rod.x - phantom.body.x, rod.z - phantom.body.z) + rod.radius >= phantom.body.radius:
            raise SystemExit(f"Rod {i + 1} ({rod.material}) is not fully inside the body.")
        for other in phantom.inserts[:i]:
            apart = np.hypot(rod.x - other.x, rod.z - other.z)
            if apart < rod.radius + other.radius and apart + min(rod.radius, other.radius) > max(rod.inner_radius, other.inner_radius):
                raise SystemExit(f"Rod {i + 1} ({rod.material}) touches another rod.")


def forget_old_scatter(folder, key, phantom):
    """Delete saved scatter that belongs to another phantom. Scatter of the same phantom is kept and used again."""
    saved = folder / "phantoms.json"
    if folder.exists() and not (saved.exists() and json.loads(saved.read_text()) == json.loads(json.dumps({key: asdict(phantom)}))):
        shutil.rmtree(folder)


def scatter_estimates(signal, settings):
    """Every correction sees only the measured signal, on 1 cm pixels, divided by the open beam."""
    guesses = {m: s4.estimate(m, signal, settings) for m in ("none", "constant", "kernel")}
    try:
        import stage5_network as s5
        from cbct_scatter import network

        nets, _ = s5.load_all(ROOT / "results" / "stage5")
        guesses["network"] = network.predict(nets[0], signal)
    except ImportError:
        print("PyTorch is not installed, so the network is left out.")
    return guesses


def main(name="chest", out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if name == "my_phantom":
        phantom, key = MY_PHANTOM, name
        check(phantom)
        forget_old_scatter(out / "my_phantom_scatter", key, phantom)
        simulation.simulate([(key, phantom)], 90_000, out / "my_phantom_scatter")
        views = np.load(out / "my_phantom_scatter" / "scatter_views.npz")
    elif name in phantoms.unlike_phantoms():
        phantom, key = phantoms.unlike_phantoms()[name], f"unlike_{name}"
        views = np.load(ROOT / "results" / "stage6" / "scatter_views.npz")
    else:
        raise SystemExit(f"Unknown phantom: {name}. Choose {', '.join(phantoms.unlike_phantoms())} or my_phantom.")

    scan = ex.Experiment(phantom, s4.load_views(views, key), views["angles_deg"])  # projections with the true scatter
    settings = json.loads((ROOT / "results" / "stage4" / "stage4.json").read_text())["settings"]
    images = {"without scatter": scan.image(scan.primary)}
    errors = {}
    for method, guess in scatter_estimates(scan.measured_coarse, settings).items():
        images[method] = scan.image(corrections.subtract(scan.measured, scan.to_fine(guess)))
        errors[method] = ex.compare(images[method], images["without scatter"], phantom)
        print(f"{method:9s} RMS error {errors[method]['rms_hu']:6.1f} HU, largest error of one voxel {errors[method]['largest_voxel_hu']:6.1f} HU")
    (out / f"{name}.json").write_text(json.dumps(dict(label="SIMULATED, no quantum noise", errors=errors), indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(images), figsize=(2.3 * len(images), 2.7), layout="constrained")
    for ax, (method, image) in zip(axes, images.items()):
        shown = ax.imshow(image[:, image.shape[1] // 2], cmap="gray", vmin=-250, vmax=250, origin="lower")
        ax.set(title=method if method != "none" else "no correction", xticks=[], yticks=[])
        ax.set_xlabel(f"RMS error {errors[method]['rms_hu']:.0f} HU" if method in errors else "reference")
    fig.colorbar(shown, ax=axes, label="HU", shrink=0.8)
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"Picture: {out / name}.png")
    return errors


if __name__ == "__main__":
    main(*sys.argv[1:3])
