"""Stage 3, part 2: how strong is the scatter, what does it do to the image, and does the
shortcut work? All results are simulated.

Run:  python scripts/stage3_scatter.py [folder]      (no GATE needed)
Reads scatter_views.npz (made by stage3_simulate.py) and writes stage3.json and
stage3_scatter.png in the same folder (default: results/stage3).

The scan: exact scatter-free projections from ray tracing (Stage 1) plus scatter from GEANT4.
Both are divided by the signal of the open beam. No quantum noise is added yet.

The shortcut: 16 angles with 3 million photons, instead of 36 angles with 10 million.
Pass mark, fixed before the run: the root-mean-square (RMS) image change against the denser
simulation is below 5 HU, in both of these cases:
  scatter left in : images of the two scans with scatter are compared
  scatter removed : the denser scatter is in the scan and the shortcut scatter is subtracted;
                    the result is compared with the scatter-free image
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import config as c, phantoms, scan, scatter  # noqa: E402
from cbct_scatter.materials import attenuation  # noqa: E402

E_REF = 60.0        # reference energy of the water correction
SIGMA_MM = 25.0     # smoothing of the scatter images on the detector
LIMIT_HU = 5.0
SHARP_MM = 10.0     # weaker smoothing, used only to check the effect of SIGMA_MM
BODY_MM = 95.0      # compare images inside this radius (the phantom has 100 mm)
DETECTOR = scan.Detector(pixel=1.0, height=60.0)  # the 16 mm slab needs only the middle rows; saves memory
SIZE = (224, 16, 224)
ANGLES = np.arange(c.N_PROJ) * 360.0 / c.N_PROJ


class Scan:
    """Ray-traced primary of one phantom, and reconstruction of primary + something."""

    def __init__(self, phantom):
        self.phantom, self.geometry = phantom, scan.make_geometry()
        self.energy, self.weight = scan.tube_spectrum()
        self.primary = np.exp(-scan.project(phantom, self.geometry, DETECTOR, self.energy, self.weight))
        self.correct = scan.water_correction(self.energy, self.weight, E_REF)

    def image(self, extra=0.0):
        """HU image of the scan when 'extra' signal is added to the primary."""
        line = -np.log(np.maximum(self.primary + extra, 1e-6))
        volume = scan.fdk(self.correct(line), self.geometry, DETECTOR, size=SIZE)
        return scan.to_hu(volume, float(attenuation("water", E_REF)[0]))


def grids():
    z, y, x = np.meshgrid(*scan.voxel_axes((SIZE[2], SIZE[1], SIZE[0])), indexing="ij")
    return x, z, np.hypot(x, z)


def rms(difference):
    return float(np.sqrt((difference[grids()[2] <= BODY_MM] ** 2).mean()))


def largest(difference):
    """Largest change of a single voxel, and the change that 99% of the voxels stay below."""
    size = np.abs(difference[grids()[2] <= BODY_MM])
    return dict(largest_voxel=float(size.max()), percentile_99=float(np.percentile(size, 99)))


def primary_on_coarse_pixels(phantom, views):
    """Ray-traced primary on the whole detector, averaged to the 1 cm pixels of the GEANT4 images."""
    energy, weight = scan.tube_spectrum()
    fine = np.exp(-scan.project(phantom, scan.make_geometry(views), scan.Detector(pixel=1.0), energy, weight))
    return fine.reshape(views, 30, 10, 40, 10).mean((2, 4))


def material_values(image, phantom):
    """Mean HU in the inner 70% of each rod, in the centre, and in water next to the rods."""
    x, z, _ = grids()
    values = {r.material: float(image[np.hypot(x - r.x, z - r.z) <= 0.7 * r.radius].mean()) for r in phantom.inserts}
    a = np.radians([60.0, 180.0, 300.0])
    between = np.any([np.hypot(x - 60 * np.cos(t), z - 60 * np.sin(t)) <= 10 for t in a], axis=0)
    values["water between the rods"] = float(image[between].mean())
    values["water in the centre"] = float(image[np.hypot(x, z) <= 10].mean())
    return values


def cupping(image):
    """Siewerdsen and Jaffray 2001, Eq. 2b: 100 * (edge - centre) / edge, in percent of attenuation."""
    r = grids()[2]
    centre, edge = (1000 + float(image[m].mean()) for m in (r <= 10, (r >= 90) & (r <= 95)))
    return 100 * (edge - centre) / edge


def profile(image):
    r, edges = grids()[2], np.arange(0, 100, 3.0)
    return 0.5 * (edges[1:] + edges[:-1]), np.array([image[(r >= a) & (r < b)].mean() for a, b in zip(edges[:-1], edges[1:])])


def analyse(views):
    get = lambda name: (views[f"{name}_scatter_kev"] / views[f"{name}_open_kev"], views[f"{name}_angles_deg"])  # noqa: E731
    expand = lambda images, angles: scatter.full_scatter(images, angles, ANGLES, DETECTOR, SIGMA_MM)  # noqa: E731
    middle = (slice(12, 18), slice(17, 23))  # central 6 x 6 cm of the detector
    out, keep = {}, {}

    # 1. Plain water cylinder: strength of the scatter and its effect
    water = Scan(phantoms.water_cylinder())
    images, _ = get("water")
    view = images.mean(0)[0]
    view = (view + view[:, ::-1] + view[::-1] + view[::-1, ::-1]) / 4  # the phantom is symmetric
    smooth_view = scatter.full_scatter(view[None], [0.0], [0.0], DETECTOR, SIGMA_MM)
    primary = primary_on_coarse_pixels(water.phantom, 1)[0]
    clean, dirty = water.image(), water.image(smooth_view)
    runs = [images[k, 0][middle].sum() / primary[middle].sum() for k in range(len(images))]
    spr_centre = float(np.mean(runs))
    out["water_cylinder"] = dict(
        scatter_to_primary_centre=spr_centre,
        scatter_to_primary_centre_standard_error=float(np.std(runs, ddof=1) / np.sqrt(len(runs))),
        scatter_fraction_centre=spr_centre / (1 + spr_centre),
        scatter_percent_of_open_beam_centre=float(100 * view[middle].mean()),
        centre_hu=dict(without_scatter=float(clean[grids()[2] <= 10].mean()), with_scatter=float(dirty[grids()[2] <= 10].mean())),
        mean_hu=dict(without_scatter=float(clean[grids()[2] <= BODY_MM].mean()), with_scatter=float(dirty[grids()[2] <= BODY_MM].mean())),
        cupping_percent=dict(without_scatter=cupping(clean), with_scatter=cupping(dirty)),
        rms_error_hu=rms(dirty - clean))
    keep.update(u=np.arange(-195, 200, 10.0), primary=primary[12:18].mean(0),
                scatter=scatter.smooth(view, SIGMA_MM)[12:18].mean(0), radius=profile(clean)[0], clean=profile(clean)[1], dirty=profile(dirty)[1])

    # 2. Phantom with rods: check of the primary, then the damage
    insert = Scan(phantoms.insert_phantom())
    images, angles = get("reference")
    traced = primary_on_coarse_pixels(insert.phantom, len(angles))  # the same, evenly spaced angles
    simulated = views["reference_primary_kev"].mean(0) / views["reference_open_kev"]
    counts = views["reference_primary_counts"].sum(0)
    shadow = traced < 0.5
    energy, signal = insert.energy, insert.weight
    number = signal / energy
    relative = np.sqrt((number * energy**2).sum() * number.sum()) / (number * energy).sum()  # spread of photon energy
    sigma = simulated * relative / np.sqrt(np.maximum(counts, 1))
    chi2 = lambda model: float((((simulated - model) / sigma)[shadow] ** 2).mean())  # noqa: E731
    out["primary_check"] = dict(
        geant4_over_ray_tracing_behind_the_phantom=float(simulated[shadow].sum() / traced[shadow].sum()),
        standard_error=float(relative / np.sqrt(counts[shadow].sum())),
        chi2_per_pixel=chi2(traced), chi2_per_pixel_if_the_phantom_were_mirrored=chi2(traced[..., ::-1]))

    dense = expand(images.mean(0), angles)
    clean, dirty = insert.image(), insert.image(dense)
    spr = scatter.smooth(images.mean(0), SIGMA_MM) / traced
    centre_by_angle = spr[(slice(None), *middle)].mean((1, 2))
    before, after = material_values(clean, insert.phantom), material_values(dirty, insert.phantom)
    contrast = {m: dict(without_scatter=before[m] - before["water between the rods"],
                        with_scatter=after[m] - after["water between the rods"]) for m in ("fat", "lung", "bone")}
    def in_the_way(angle):
        """Rod nearest to the middle of the detector in this view."""
        frame = scan.gantry_frame(angle)
        return min(insert.phantom.inserts, key=lambda r: abs(frame[0] @ [r.x, 0.0, r.z])).material

    low, high = angles[centre_by_angle.argmin()], angles[centre_by_angle.argmax()]
    out["insert_phantom"] = dict(
        lowest_ratio_at=dict(angle_deg=float(low), rod_nearest_the_middle=in_the_way(low)),
        highest_ratio_at=dict(angle_deg=float(high), rod_nearest_the_middle=in_the_way(high)),
        scatter_to_primary_centre_lowest_and_highest_angle=[float(centre_by_angle.min()), float(centre_by_angle.max())],
        scatter_to_primary_highest_pixel=float(spr.max()),
        hu_without_scatter=before, hu_with_scatter=after, contrast_to_water_hu=contrast, rms_error_hu=rms(dirty - clean))
    keep.update(image_clean=clean[:, SIZE[1] // 2], image_dirty=dirty[:, SIZE[1] // 2])

    # 3. The shortcut against the denser simulation
    short_images, short_angles = get("shortcut")
    short = expand(short_images[0], short_angles)
    halves = [expand(images[k], angles) for k in range(2)]
    change_left_in, change_when_removed = insert.image(short) - dirty, insert.image(dense - short) - clean
    left_in, removed = rms(change_left_in), rms(change_when_removed)
    # Statistical noise of the denser simulation: half the difference between its two halves.
    noise_in = rms(insert.image(halves[0]) - insert.image(halves[1])) / 2
    noise_removed = rms(insert.image((halves[0] - halves[1]) / 2) - clean)
    out["shortcut"] = dict(
        angles=len(short_angles), photons=int(views["shortcut_photons"]), denser_angles=len(angles),
        denser_photons=int(views["reference_photons"]), smoothing_mm=SIGMA_MM, limit_hu=LIMIT_HU,
        rms_change_hu=dict(scatter_left_in=left_in, scatter_removed=removed),
        local_change_hu=dict(scatter_left_in=largest(change_left_in), scatter_removed=largest(change_when_removed)),
        noise_of_denser_simulation_hu=dict(scatter_left_in=noise_in, scatter_removed=noise_removed),
        passed=bool(max(left_in, removed) < LIMIT_HU))

    # 4. Both simulations above use the same smoothing, so part 3 cannot see its effect. Compare
    # it with much weaker smoothing. The two halves have independent noise but the same real
    # effect. In the product of their difference images the noise averages out.
    sharp = [scatter.full_scatter(images[k], angles, ANGLES, DETECTOR, SHARP_MM) for k in range(2)]
    change_in = [insert.image(sharp[k]) - insert.image(halves[k]) for k in range(2)]
    change_removed = [insert.image(sharp[k] - halves[k]) - clean for k in range(2)]
    inside = grids()[2] <= BODY_MM
    without_noise = lambda d: float(np.sqrt(max((d[0][inside] * d[1][inside]).mean(), 0.0)))  # noqa: E731
    effect = dict(scatter_left_in=without_noise(change_in), scatter_removed=without_noise(change_removed))
    out["smoothing_check"] = dict(
        smoothing_mm=SIGMA_MM, compared_with_mm=SHARP_MM, rms_change_without_noise_hu=effect,
        together_with_shortcut_hu=dict(scatter_left_in=float(np.hypot(left_in, effect["scatter_left_in"])),
                                       scatter_removed=float(np.hypot(removed, effect["scatter_removed"]))))
    return out, keep


def figure(result, keep, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
    blue, orange, grey = "#0072B2", "#D55E00", "#6B6B6B"
    fig, ((a, b, d), (e, f, g)) = plt.subplots(2, 3, figsize=(7.2, 5.0), layout="constrained")

    a.semilogy(keep["u"], keep["primary"], "-", color=blue, lw=1.8, label="Primary")
    a.semilogy(keep["u"], keep["scatter"], "--", color=orange, lw=1.8, label="Scatter")
    a.set(title="Signal, water cylinder", xlabel="Detector position (mm)", ylabel="Signal / open beam",
          xlim=(-205, 205), ylim=(0.005, 6), xticks=[-200, -100, 0, 100, 200], yticks=[0.01, 0.1, 1],
          yticklabels=["0.01", "0.1", "1"])
    a.minorticks_off()
    a.legend(loc="upper center", ncols=2, columnspacing=1.0, handlelength=1.6)

    half = keep["image_clean"].shape[0] / 2
    for ax, name, title in ((b, "image_clean", "Slice without scatter"), (d, "image_dirty", "Slice with scatter")):
        im = ax.imshow(keep[name], cmap="gray", vmin=-400, vmax=400, origin="lower", extent=[-half, half, -half, half])
        ax.set(title=title, xlabel="x (mm)", xticks=[-100, 0, 100], yticks=[-100, 0, 100])
    for rod in phantoms.insert_phantom().inserts:
        b.text(rod.x, rod.z, rod.material, ha="center", va="center", fontsize=8,
               color="black" if rod.material == "bone" else "white")
    b.set_ylabel("z (mm)")
    d.set_yticklabels([])
    fig.colorbar(im, ax=d, label="HU", shrink=0.8, ticks=[-400, -200, 0, 200, 400])

    e.plot(keep["radius"], keep["clean"], "-", color=blue, lw=1.8, label="Without scatter")
    e.plot(keep["radius"], keep["dirty"], "--", color=orange, lw=1.8, label="With scatter")
    low = min(keep["clean"].min(), keep["dirty"].min())
    e.set(title="Water cylinder, HU", xlabel="Radius (mm)", ylabel="HU", xlim=(0, 100), ylim=(1.15 * low, -0.55 * low),
          xticks=[0, 25, 50, 75, 100])
    e.legend(loc="upper left")

    phantom = result["insert_phantom"]
    names = ["water in the centre", "water between the rods", "fat", "lung", "bone"]
    error = [phantom["hu_with_scatter"][n] - phantom["hu_without_scatter"][n] for n in names]
    f.axvline(0, color=grey, lw=0.8)
    f.plot(error, range(5), "o", color=orange, ms=6)
    f.set(title="HU error from scatter", xlabel="Error (HU)", yticks=range(5),
          yticklabels=["water,\ncentre", "water,\nr = 6 cm", "fat", "lung", "bone"], ylim=(4.5, -0.5))
    f.margins(x=0.12)
    f.grid(axis="x", color="#E6E6E6", lw=0.6)
    f.set_axisbelow(True)

    test = result["shortcut"]
    cases = ("scatter_left_in", "scatter_removed")
    g.axhline(test["limit_hu"], color=grey, lw=1.2, label="Limit")
    g.plot(range(2), [test["rms_change_hu"][k] for k in cases], "o", color=blue, ms=6, label="16 against 36 angles")
    g.plot(range(2), [test["noise_of_denser_simulation_hu"][k] for k in cases], "D", mfc="white", color=grey, ms=5,
           label="Noise of 36 angles")
    top = max(test["limit_hu"], *test["rms_change_hu"].values())
    g.set(title="Test of the shortcut", ylabel="RMS image change (HU)", xticks=range(2), xlim=(-0.5, 1.5),
          xticklabels=["scatter\nleft in", "scatter\nremoved"], ylim=(0, 1.75 * top))
    g.legend(loc="upper left")
    fig.suptitle("Simulated scan: ray-traced primary, GEANT4 scatter, no quantum noise", fontsize=9, x=0.01, ha="left")
    fig.savefig(path, dpi=300)
    return fig


def main(folder=None):
    folder = Path(folder) if folder else ROOT / "results" / "stage3"
    views = dict(np.load(folder / "scatter_views.npz"))
    out, keep = analyse(views)
    result = dict(label="SIMULATED: ray-traced primary, GEANT4 scatter, no quantum noise",
                  settings=dict(kvp=c.KVP, projections=c.N_PROJ, detector_pixel_mm=DETECTOR.pixel, voxel_mm=1.0,
                                scatter_pixel_mm=10.0), **out)
    (folder / "stage3.json").write_text(json.dumps(result, indent=2))
    figure(result, keep, folder / "stage3_scatter.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:2])
