"""Stage 0: check the simulation and reconstruction tools and time them.

All results are simulated. PyTorch has its own check: stage0_check_pytorch.py.

Run:  python scripts/stage0_check_tools.py
Writes results/stage0/tool_check.json

1. SpekPy : make the 125 kVp spectrum.
2. GATE   : shoot a cone beam at a 20 cm water cylinder. Count unscattered and
            scattered photons in the middle of the detector. Compare the
            unscattered count with the Beer-Lambert law. Time it.
3. RTK    : make exact projections of a sphere, reconstruct with FDK, and compare
            the middle of the sphere with the value we put in. Time it.
"""
import json
import os
import platform
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cbct_scatter import config as c  # noqa: E402

OUT = ROOT / "results" / "stage0"


def spectrum(kvp=c.KVP):
    import spekpy as sp

    s = sp.Spek(kvp=kvp, th=c.ANODE_ANGLE_DEG, dk=1.0)
    for material, thickness in c.FILTERS_MM:
        s.filter(material, thickness)
    energy_kev, weight = s.get_spectrum()
    return energy_kev, weight, dict(mean_energy_kev=float(s.get_emean()), hvl1_mm_al=float(s.get_hvl1()))


def gate_run(n_photons, seed, cylinder_diameter_mm=200.0):
    """One projection. The beam runs along +z. The cylinder axis is y (detector v).

    GEANT4 can run only once per process, and GATE 10.1.2 cannot send FluenceActor
    images back from its own sub-process (pickling error). So call this function in
    a fresh worker process (see run_parallel) and return plain numpy arrays.
    """
    import itk
    import opengate as gate
    from opengate.actors.filters import UnscatteredPrimaryFilter
    from scipy.spatial.transform import Rotation

    mm, kev = gate.g4_units.mm, gate.g4_units.keV
    work = OUT / "tmp" / f"seed{seed}"
    work.mkdir(parents=True, exist_ok=True)

    sim = gate.Simulation()
    sim.output_dir = str(work)
    sim.number_of_threads = 1
    sim.random_seed = seed
    sim.progress_bar = False
    sim.verbose_level = gate.logger.NONE
    sim.world.size = [2000 * mm, 2000 * mm, 4000 * mm]
    sim.world.material = "G4_AIR"
    sim.physics_manager.physics_list_name = "G4EmStandardPhysics_option4"
    sim.physics_manager.global_production_cuts.all = 10 * mm  # do not follow electrons

    phantom = sim.add_volume("Tubs", "phantom")
    phantom.rmin, phantom.rmax, phantom.dz = 0, cylinder_diameter_mm / 2 * mm, 100 * mm
    phantom.material = "G4_WATER"
    phantom.rotation = Rotation.from_euler("x", 90, degrees=True).as_matrix()

    detector = sim.add_volume("Box", "detector")
    detector.size = [c.DET_U_MM * mm, c.DET_V_MM * mm, 1 * mm]
    detector.translation = [0, 0, (c.SDD_MM - c.SAD_MM) * mm]
    detector.material = "G4_AIR"

    energy, weight, _ = spectrum()
    source = sim.add_source("GenericSource", "tube")
    source.particle = "gamma"
    # Pattern from GATE's own CBCT example (test067): photons start on a small plate
    # 60 mm behind the focal spot and all pass through the focal spot. This gives a
    # point source whose beam covers the detector evenly and exactly.
    back = 60.0
    source.position.type = "box"
    source.position.size = [c.DET_U_MM * back / c.SDD_MM * mm, c.DET_V_MM * back / c.SDD_MM * mm, 1e-6 * mm]
    source.position.translation = [0, 0, -(c.SAD_MM + back) * mm]
    source.direction.type = "focused"
    source.direction.focus_point = [0, 0, -c.SAD_MM * mm]
    source.energy.type = "spectrum_histogram"
    source.energy.spectrum_energy_bin_edges = np.append(energy - 0.5, energy[-1] + 0.5) * kev
    source.energy.spectrum_weights = weight
    source.number_of_primaries = int(n_photons)

    images = {}
    for name in ("unscattered", "scattered"):
        actor = sim.add_actor("FluenceActor", name)
        actor.attached_to = "detector"
        actor.size = [40, 30, 1]
        actor.spacing = [10 * mm, 10 * mm, 1 * mm]
        actor.output_filename = f"{name}.mhd"
        actor.energy.active = True
        actor.counts_uncertainty.active = True
        keep = UnscatteredPrimaryFilter()
        actor.filter = keep if name == "unscattered" else ~keep
        images[name] = actor
    stats = sim.add_actor("SimulationStatisticsActor", "stats")

    t0 = time.time()
    sim.run()
    wall = time.time() - t0
    read = lambda actor, item: itk.array_from_image(itk.imread(str(actor.get_output_path(item))))[0]  # noqa: E731
    out = {k: dict(counts=read(a, "counts"), energy=read(a, "energy"), rel_unc=read(a, "counts_uncertainty"))
           for k, a in images.items()}
    return out, wall, int(stats.counts.events)


def run_parallel(n_workers, photons_each, first_seed, **kwargs):
    """Run several GATE jobs at once, one fresh process each, and add the images."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    t0 = time.time()
    with ProcessPoolExecutor(n_workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        jobs = [pool.submit(gate_run, photons_each, first_seed + i, **kwargs) for i in range(n_workers)]
        parts = [j.result() for j in jobs]
    total = {k: {q: sum(p[0][k][q] for p in parts) for q in ("counts", "energy")} for k in ("unscattered", "scattered")}
    return total, time.time() - t0, sum(p[2] for p in parts), max(p[1] for p in parts)


def beer_lambert_transmission(cylinder_diameter_mm):
    """Expected unscattered fraction in the central 6 x 6 cm of the detector.

    Uses the same spectrum, water and air attenuation from xraydb (not GEANT4),
    and the exact path length through the cylinder for each 1 cm pixel.
    """
    import xraydb

    energy, weight, _ = spectrum()
    weight = weight / weight.sum()
    mu_water = xraydb.material_mu("H2O", energy * 1e3, density=1.0, kind="total") / 10  # per mm
    mu_air = xraydb.material_mu("air", energy * 1e3, density=0.0012048, kind="total") / 10
    radius, values = cylinder_diameter_mm / 2, []
    for u in np.arange(-25, 26, 10.0):
        for v in np.arange(-25, 26, 10.0):
            distance = np.sqrt(c.SDD_MM**2 + u**2 + v**2)
            dx, _, dz = np.array([u, v, c.SDD_MM]) / distance
            a, b, k = dx**2 + dz**2, -2 * c.SAD_MM * dz, c.SAD_MM**2 - radius**2
            path = np.sqrt(b * b - 4 * a * k) / a
            values.append(np.sum(weight * np.exp(-mu_water * path - mu_air * (distance - path))))
    return float(np.mean(values))


def gate_check():
    rows = []
    for diameter, workers, n in ((200.0, 1, 1e6), (200.0, 2, 1e6)):
        out, wall, events, run_s = run_parallel(workers, n, first_seed=1000 * workers, cylinder_diameter_mm=diameter)
        mid = (slice(12, 18), slice(17, 23))  # central 6 x 6 cm of the detector
        p, s = out["unscattered"]["counts"], out["scattered"]["counts"]
        P, S = p[mid].sum(), s[mid].sum()
        Ep, Es = out["unscattered"]["energy"][mid].sum(), out["scattered"]["energy"][mid].sum()
        expected = events * 36 / 1200 * beer_lambert_transmission(diameter)  # 36 of 1200 pixels
        rows.append(dict(cylinder_diameter_mm=diameter, workers=workers,
                         unscattered_over_beer_lambert=float(P / expected),
                         unscattered_over_beer_lambert_1sigma=float(np.sqrt(P) / expected),
                         photons=events, wall_s=round(wall, 1),
                         simulation_s=round(run_s, 1), photons_per_s=round(events / run_s),
                         centre_unscattered=int(P), centre_scattered=int(S),
                         spr_counts=float(S / P), spr_counts_1sigma=float(S / P * np.sqrt(1 / S + 1 / P)),
                         spr_energy=float(Es / Ep),
                         scatter_detected_per_emitted=float(s.sum() / events)))
        print(rows[-1], flush=True)
    return rows


def rtk_check(n_proj=c.N_PROJ, pixel_mm=2.0, voxel_mm=1.0, size=(256, 32, 256), radius=100.0, mu=0.02):
    """FDK of a uniform sphere (radius 100 mm, mu = 0.02 /mm, about water at 60 keV)."""
    import itk
    from itk import RTK as rtk

    F, F3 = itk.F, itk.Image[itk.F, 3]
    geometry = rtk.ThreeDCircularProjectionGeometry.New()
    for i in range(n_proj):
        geometry.AddProjection(c.SAD_MM, c.SDD_MM, 360.0 * i / n_proj)
    nu, nv = int(c.DET_U_MM / pixel_mm), int(c.DET_V_MM / pixel_mm)
    empty = rtk.ConstantImageSource[F3].New(
        Origin=[-(nu - 1) / 2 * pixel_mm, -(nv - 1) / 2 * pixel_mm, 0], Spacing=[pixel_mm, pixel_mm, 1],
        Size=[nu, nv, n_proj], Constant=0.0)
    t0 = time.time()
    sphere = rtk.RayEllipsoidIntersectionImageFilter[F3, F3].New(
        Input=empty.GetOutput(), Geometry=geometry, Density=mu, Axis=[radius] * 3, Center=[0, 0, 0])
    sphere.Update()
    t_proj = time.time() - t0
    volume = rtk.ConstantImageSource[F3].New(
        Origin=[-(n - 1) / 2 * voxel_mm for n in size], Spacing=[voxel_mm] * 3, Size=list(size), Constant=0.0)
    fdk = rtk.FDKConeBeamReconstructionFilter[F3, F3, F].New()
    fdk.SetInput(0, volume.GetOutput())
    fdk.SetInput(1, sphere.GetOutput())
    fdk.SetGeometry(geometry)
    t0 = time.time()
    fdk.Update()
    t_fdk = time.time() - t0
    v = itk.array_from_image(fdk.GetOutput())  # z, y (axis), x
    ax = lambda n: (np.arange(n) - (n - 1) / 2) * voxel_mm  # noqa: E731
    zz, yy, xx = np.meshgrid(ax(size[2]), ax(size[1]), ax(size[0]), indexing="ij")
    r = np.sqrt(xx**2 + yy**2 + zz**2)
    inner, edge = v[r < 20], v[(r > 80) & (r < 90)]
    row = dict(projections=n_proj, detector_pixels=[nu, nv], voxels=list(size), project_s=round(t_proj, 1),
               fdk_s=round(t_fdk, 1), true_mu_per_mm=mu, centre_mu=float(inner.mean()), edge_mu=float(edge.mean()),
               centre_error_percent=float(100 * (inner.mean() / mu - 1)),
               edge_error_percent=float(100 * (edge.mean() / mu - 1)))
    print(row, flush=True)
    return row


def time_budget(gate_rows):
    """Planned GEANT4 photons, divided by the speed measured above with 2 workers."""
    fast = gate_rows[-1]
    jobs = {"Stage 2 narrow beam: 7 NIST energies (30-150 keV), 1e6 photons each": 7 * 1e6,
            "Stage 3 reference: 1 phantom, 36 angles, 1e7 photons each": 36 * 1e7,
            "Stages 3-5 phantom set: 24 phantoms, 16 angles, 3e6 each": 24 * 16 * 3e6,
            "Stage 6 repeats: 5 test phantoms, 4 more seeds, 16 angles, 3e6 each": 5 * 4 * 16 * 3e6}
    budget = {k: round(n / fast["photons_per_s"] / 3600, 2) for k, n in jobs.items()}
    budget["total_hours"] = round(sum(jobs.values()) / fast["photons_per_s"] / 3600, 2)
    # Stage 2: relative error of mu when a fraction T of N photons passes a slab.
    passed, n = 0.2, 1e6
    budget["stage2_statistical_error_percent_at_20_percent_transmission"] = round(
        float(100 * np.sqrt((1 - passed) / (passed * n)) / -np.log(passed)), 2)
    per_pixel = 1 / np.sqrt(fast["scatter_detected_per_emitted"] * 3e6 / 1200)
    budget["scatter_noise_percent_per_1cm_pixel_at_3e6"] = round(float(100 * per_pixel), 1)
    budget["same_after_25mm_gaussian_smoothing_percent"] = round(float(100 * per_pixel / np.sqrt(4 * np.pi * 2.5**2)), 1)
    return budget


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(label="SIMULATED - tool check only, not a research result",
                  machine=dict(platform=platform.platform(), cpus=os.cpu_count(), python=platform.python_version()),
                  versions={p: version(p) for p in ("opengate", "opengate-core", "itk", "itk-rtk", "spekpy", "xraydb", "numpy")},
                  field_of_view_radius_mm=c.field_of_view_radius_mm())
    _, _, result["spectrum"] = spectrum()
    print(result["spectrum"], "FOV radius mm", result["field_of_view_radius_mm"], flush=True)
    result["rtk"] = rtk_check()
    result["gate"] = gate_check()
    result["time_budget"] = time_budget(result["gate"])
    print(result["time_budget"], flush=True)
    shutil.rmtree(OUT / "tmp", ignore_errors=True)
    (OUT / "tool_check.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
