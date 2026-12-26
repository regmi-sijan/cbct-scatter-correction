"""Stage 1: reconstruct phantoms without scatter. All results are simulated.

Run:  python scripts/stage1_reconstruction.py [output folder]
Writes stage1.json and stage1_reconstruction.png (default folder: results/stage1)

Part 1 (the pass mark): one photon energy, 60 keV. The reconstructed attenuation of
        water must be within 1% of the input, and of each insert within 2%.
Part 2 (no pass mark): the full 125 kVp spectrum. Shows beam hardening, and that the
        water correction removes it from a plain water cylinder.
No noise and no scatter are included.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import config as c, phantoms, scan  # noqa: E402
from cbct_scatter.materials import attenuation  # noqa: E402

E_REF = 60.0
SLAB = 10.0  # use slices within 10 mm of the central plane


def region(volume, inside):
    zz, yy, xx = np.meshgrid(*scan.voxel_axes(volume.shape), indexing="ij")
    return volume[inside(xx, zz) & (np.abs(yy) <= SLAB)]


def disc(x, z, r):
    return lambda xx, zz: (xx - x) ** 2 + (zz - z) ** 2 <= r**2


def ring(r1, r2):
    return lambda xx, zz: (np.hypot(xx, zz) >= r1) & (np.hypot(xx, zz) <= r2)


def measure_inserts(volume, phantom):
    """Mean attenuation in the inner 70% of each insert, and in water between the inserts."""
    rows = {}
    for rod in phantom.inserts:
        values = region(volume, disc(rod.x, rod.z, 0.7 * rod.radius))
        rows[rod.material] = (float(values.mean()), float(values.std()))
    angles = np.radians([60.0, 180.0, 300.0])
    water = [region(volume, disc(60 * np.cos(a), 60 * np.sin(a), 10)) for a in angles] + [region(volume, disc(0, 0, 10))]
    water = np.concatenate(water)
    rows["water"] = (float(water.mean()), float(water.std()))
    return rows


def cupping(volume):
    """Siewerdsen and Jaffray 2001, Eq. 2b: 100 * (edge - centre) / edge, in percent."""
    centre, edge = region(volume, ring(0, 10)).mean(), region(volume, ring(90, 95)).mean()
    return float(100 * (edge - centre) / edge)


def radial_profile(volume, r_max=99):
    edges = np.arange(0, r_max + 1, 3.0)
    return 0.5 * (edges[1:] + edges[:-1]), np.array(
        [region(volume, ring(a, b)).mean() for a, b in zip(edges[:-1], edges[1:])])


def run():
    t0 = time.time()
    geometry, det = scan.make_geometry(), scan.Detector()
    water, inserts = phantoms.water_cylinder(), phantoms.insert_phantom()
    energy, weight = scan.tube_spectrum()
    correct = scan.water_correction(energy, weight, E_REF)
    mu_water = float(attenuation("water", E_REF)[0])
    reconstruct = lambda p: scan.fdk(p, geometry, det)  # noqa: E731

    mono = reconstruct(scan.project(inserts, geometry, det, [E_REF], [1.0]))
    t_mono = time.time() - t0
    table, passed = {}, True
    for name, (mean, spread) in measure_inserts(mono, inserts).items():
        true = float(attenuation(name, E_REF)[0])
        error, limit = 100 * (mean / true - 1), 1.0 if name == "water" else 2.0
        table[name] = dict(true_per_mm=true, reconstructed_per_mm=mean, spread_in_region_per_mm=spread,
                           error_percent=error, limit_percent=limit, passed=bool(abs(error) <= limit))
        passed &= table[name]["passed"]

    raw_w = scan.project(water, geometry, det, energy, weight)
    vol_raw, vol_cor = reconstruct(raw_w), reconstruct(correct(raw_w))
    del raw_w
    r, prof_raw = radial_profile(vol_raw)
    _, prof_cor = radial_profile(vol_cor)
    # uncorrected image: scale to HU with its own mean water value, as only the shape matters
    raw_mean = float(region(vol_raw, ring(0, 95)).mean())
    poly_inserts = reconstruct(correct(scan.project(inserts, geometry, det, energy, weight)))
    hu = lambda m, w: float(scan.to_hu(m, w))  # noqa: E731
    result = dict(
        label="SIMULATED, no scatter, no noise",
        settings=dict(energy_keV=E_REF, kvp=c.KVP, projections=c.N_PROJ, detector_pixel_mm=det.pixel, voxel_mm=1.0),
        one_energy=table, passed=passed,
        spectrum=dict(
            cupping_percent_uncorrected=cupping(vol_raw), cupping_percent_water_corrected=cupping(vol_cor),
            water_error_percent_corrected=100 * (float(region(vol_cor, ring(0, 95)).mean()) / mu_water - 1),
            insert_phantom_hu_corrected={k: hu(v[0], mu_water) for k, v in measure_inserts(poly_inserts, inserts).items()},
            insert_hu_at_60kev={k: hu(v["true_per_mm"], mu_water) for k, v in table.items()}),
        seconds=dict(one_energy=round(t_mono, 1), total=round(time.time() - t0, 1)))
    images = dict(mono=scan.to_hu(mono[:, mono.shape[1] // 2, :], mu_water), r=r,
                  raw=scan.to_hu(prof_raw, raw_mean), cor=scan.to_hu(prof_cor, mu_water))
    return result, images


def figure(result, images, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(7.2, 2.7), layout="constrained", width_ratios=[1.15, 1, 1])
    half = images["mono"].shape[0] / 2
    im = a.imshow(images["mono"], cmap="gray", vmin=-1000, vmax=1000, origin="lower", extent=[-half, half, -half, half])
    for rod in phantoms.insert_phantom().inserts:
        a.text(rod.x, rod.z, rod.material, ha="center", va="center", fontsize=8, color="black" if rod.material == "bone" else "white")
    a.set(title="Slice at 60 keV", xlabel="x (mm)", ylabel="z (mm)", xticks=[-100, 0, 100], yticks=[-100, 0, 100])
    fig.colorbar(im, ax=a, label="HU", shrink=0.75, ticks=[-1000, -500, 0, 500, 1000])

    names = ["water", "fat", "lung", "bone"]
    for i, n in enumerate(names):
        row = result["one_energy"][n]
        b.plot([i - 0.32, i + 0.32], [row["limit_percent"]] * 2, color="#6B6B6B", lw=1.2, label="Pass limit" if i == 0 else None)
        b.plot([i - 0.32, i + 0.32], [-row["limit_percent"]] * 2, color="#6B6B6B", lw=1.2)
        b.plot(i, row["error_percent"], "o", color="#0072B2", ms=6, label="Reconstruction" if i == 0 else None)
    b.axhline(0, color="#BBBBBB", lw=0.8, zorder=0)
    b.set(title="Error in attenuation, 60 keV", ylabel="Error (%)", xticks=range(4), xticklabels=names,
          ylim=(-2.6, 3.9), yticks=[-2, -1, 0, 1, 2], xlim=(-0.6, 3.6))
    b.legend(loc="upper left")

    d.plot(images["r"], images["raw"], "-", color="#D55E00", lw=1.8, label="No correction")
    d.plot(images["r"], images["cor"], "--", color="#0072B2", lw=1.8, label="Water correction")
    top = max(images["raw"].max(), images["cor"].max())
    low = min(images["raw"].min(), images["cor"].min())
    d.set(title="Water cylinder, 125 kVp", xlabel="Radius (mm)", ylabel="HU",
          ylim=(low - 0.08 * (top - low), top + 0.45 * (top - low)), xlim=(-3, 103), xticks=[0, 25, 50, 75, 100])
    d.legend(loc="upper left")
    fig.savefig(path, dpi=300)
    return fig


def main(out=None):
    out = Path(out) if out else ROOT / "results" / "stage1"
    out.mkdir(parents=True, exist_ok=True)
    result, images = run()
    (out / "stage1.json").write_text(json.dumps(result, indent=2))
    fig = figure(result, images, out / "stage1_reconstruction.png")
    print(json.dumps(result, indent=2))
    return result, images, fig


if __name__ == "__main__":
    main(*sys.argv[1:2])
