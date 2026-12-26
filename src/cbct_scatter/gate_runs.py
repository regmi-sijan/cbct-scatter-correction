"""GEANT4 runs through GATE 10. Every run happens in its own fresh Python process.

GEANT4 can run only once per process, and GATE 10.1.2 cannot send FluenceActor images
back from its own sub-process. So we start the processes ourselves (run_jobs).
"""
import tempfile
import time

PHYSICS = "G4EmStandardPhysics_option4"  # the most detailed standard list; includes Rayleigh scattering


def run_jobs(function, jobs, workers=2):
    """Call function(**job) for every job, each in a new process. Keeps the order."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
        return [f.result() for f in [pool.submit(function, **job) for job in jobs]]


def narrow_beam(energy_kev, photons, seed, thickness_mm=100.0, material="G4_WATER", physics=PHYSICS):
    """A thin beam hits a wide slab in vacuum. Count the photons behind it.

    unscattered : photons that never interacted, at a small detector 1 m behind the slab
    small       : all photons that reach the same small detector (1 cm wide)
    wide        : all photons that leave the back of the slab (40 cm wide detector)
    """
    import itk
    import opengate as gate
    from opengate.actors.filters import GateFilterBuilder

    mm, kev = gate.g4_units.mm, gate.g4_units.keV
    with tempfile.TemporaryDirectory() as folder:
        sim = gate.Simulation()
        sim.output_dir = folder
        sim.random_seed = seed
        sim.number_of_threads = 1
        sim.progress_bar = False
        sim.verbose_level = gate.logger.NONE
        sim.world.size = [1000 * mm, 1000 * mm, 3000 * mm]
        sim.world.material = "G4_Galactic"
        sim.physics_manager.physics_list_name = physics
        sim.physics_manager.global_production_cuts.all = 10 * mm

        slab = sim.add_volume("Box", "slab")
        slab.size = [400 * mm, 400 * mm, thickness_mm * mm]
        slab.material = material
        for name, width, z in (("wide_plane", 400, thickness_mm / 2 + 1), ("small_plane", 10, thickness_mm / 2 + 1000)):
            plane = sim.add_volume("Box", name)
            plane.size = [width * mm, width * mm, 1 * mm]
            plane.translation = [0, 0, z * mm]
            plane.material = "G4_Galactic"

        source = sim.add_source("GenericSource", "beam")
        source.particle = "gamma"
        source.energy.type = "mono"
        source.energy.mono = energy_kev * kev
        source.position.type = "point"
        source.position.translation = [0, 0, -1000 * mm]
        source.direction.type = "momentum"
        source.direction.momentum = [0, 0, 1]
        source.number_of_primaries = int(photons)

        f, actors = GateFilterBuilder(), {}
        photon = f.ParticleName == "gamma"
        for name, plane, width, rule in (
                ("unscattered", "small_plane", 10, photon & (f.UnscatteredPrimaryFlag == True)),  # noqa: E712
                ("small", "small_plane", 10, photon), ("wide", "wide_plane", 400, photon)):
            actor = sim.add_actor("FluenceActor", name)
            actor.attached_to = plane
            actor.size, actor.spacing = [1, 1, 1], [width * mm, width * mm, 1 * mm]
            actor.output_filename = f"{name}.mhd"
            actor.filter = rule
            actors[name] = actor
        start = time.time()
        sim.run()
        counts = {n: int(round(float(itk.array_from_image(itk.imread(str(a.get_output_path("counts")))).sum())))
                  for n, a in actors.items()}
    return dict(energy_kev=energy_kev, photons=int(photons), seed=seed, physics=physics, thickness_mm=thickness_mm,
                seconds=time.time() - start, **counts)


def scan_view(phantom, angle_deg, photons, seed, out=None, pixel_mm=10.0, frame=None):
    """One projection of the full scan: primary and scatter, each in its own image.

    The simulation uses the gantry's own axes: x = detector u, y = detector v, z = beam.
    So the source and the detector stay still, and the phantom turns. Everything around the
    phantom is vacuum, as in the ray-traced projections.

    Returns images (v, u) of counts and of summed photon energy (keV), and open_kev: the
    energy that one pixel would get without a phantom. If out is given, the result is also
    saved there, and an existing file is loaded instead of running again.
    frame: scan.gantry_frame(angle_deg). Giving it saves about 12 s per run (loading RTK).
    """
    import os

    import numpy as np

    if out is not None and os.path.exists(out):
        return dict(np.load(out))

    import itk
    import opengate as gate
    from opengate.actors.filters import UnscatteredPrimaryFilter
    from scipy.spatial.transform import Rotation

    from . import config as c, scan
    from .materials import MATERIALS

    mm, kev, gcm3 = gate.g4_units.mm, gate.g4_units.keV, gate.g4_units.g_cm3
    energy, signal = scan.tube_spectrum()
    number = signal / energy  # photons per energy bin; the signal is photons x energy
    number = number / number.sum()
    frame = scan.gantry_frame(angle_deg) if frame is None else frame
    upright = Rotation.from_euler("x", 90, degrees=True).as_matrix()  # cylinder axis along v
    n_u, n_v = int(round(c.DET_U_MM / pixel_mm)), int(round(c.DET_V_MM / pixel_mm))

    with tempfile.TemporaryDirectory() as folder:
        sim = gate.Simulation()
        sim.output_dir = folder
        sim.random_seed = seed
        sim.number_of_threads = 1
        sim.progress_bar = False
        sim.verbose_level = gate.logger.NONE
        sim.world.size = [2000 * mm, 2000 * mm, 4000 * mm]
        sim.world.material = "G4_Galactic"
        sim.physics_manager.physics_list_name = PHYSICS
        sim.physics_manager.global_production_cuts.all = 10 * mm  # do not follow electrons
        for name in phantom.materials():
            density, parts = MATERIALS[name]
            sim.volume_manager.material_database.add_material_weights(
                f"phantom_{name}", list(parts), list(parts.values()), density * gcm3)

        def cylinder(name, part, mother=None):
            volume = sim.add_volume("Tubs", name)
            volume.rmin, volume.rmax, volume.dz = part.inner_radius * mm, part.radius * mm, part.half_length * mm
            volume.material = f"phantom_{part.material}"
            if mother is None:
                volume.rotation = upright
                volume.translation = list(frame @ [part.x, 0.0, part.z] * mm)
            else:
                volume.mother = mother  # position relative to the middle of the body
                volume.translation = list(upright.T @ (frame @ [part.x - phantom.body.x, 0.0, part.z - phantom.body.z]) * mm)

        cylinder("body", phantom.body)
        for k, rod in enumerate(phantom.inserts):
            cylinder(f"rod{k}", rod, mother="body")

        detector = sim.add_volume("Box", "detector")
        detector.size = [c.DET_U_MM * mm, c.DET_V_MM * mm, 1 * mm]
        detector.translation = [0, 0, (c.SDD_MM - c.SAD_MM) * mm]
        detector.material = "G4_Galactic"

        # Source pattern from GATE's own CBCT example (test067): photons start on a small
        # plate 60 mm behind the focal spot and all pass through the focal spot.
        back = 60.0
        source = sim.add_source("GenericSource", "tube")
        source.particle = "gamma"
        source.position.type = "box"
        source.position.size = [c.DET_U_MM * back / c.SDD_MM * mm, c.DET_V_MM * back / c.SDD_MM * mm, 1e-6 * mm]
        source.position.translation = [0, 0, -(c.SAD_MM + back) * mm]
        source.direction.type = "focused"
        source.direction.focus_point = [0, 0, -c.SAD_MM * mm]
        source.energy.type = "spectrum_histogram"
        source.energy.spectrum_energy_bin_edges = np.append(energy - 0.5, energy[-1] + 0.5) * kev
        source.energy.spectrum_weights = number
        source.number_of_primaries = int(photons)

        actors = {}
        for name in ("primary", "scatter"):
            actor = sim.add_actor("FluenceActor", name)
            actor.attached_to = "detector"
            actor.size, actor.spacing = [n_u, n_v, 1], [pixel_mm * mm, pixel_mm * mm, 1 * mm]
            actor.output_filename = f"{name}.mhd"
            actor.energy.active = True
            keep = UnscatteredPrimaryFilter()
            actor.filter = keep if name == "primary" else ~keep
            actors[name] = actor
        start = time.time()
        sim.run()
        seconds = time.time() - start
        read = lambda a, item: itk.array_from_image(itk.imread(str(a.get_output_path(item))))[0]  # noqa: E731
        result = dict(angle_deg=float(angle_deg), photons=int(photons), seed=int(seed), seconds=seconds,
                      open_kev=photons / (n_u * n_v) * float((number * energy).sum()))
        for name, actor in actors.items():
            result[f"{name}_counts"] = read(actor, "counts").astype(np.float32)
            result[f"{name}_kev"] = (read(actor, "energy") / kev).astype(np.float32)
    if out is not None:
        temporary = f"{out}.part.npz"
        np.savez_compressed(temporary, **result)
        os.replace(temporary, out)
    return result
