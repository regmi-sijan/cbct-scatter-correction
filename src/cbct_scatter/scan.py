"""Scatter-free scan of a phantom, water beam-hardening correction, and FDK."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config as c
from .materials import attenuation


@dataclass(frozen=True)
class Detector:
    pixel: float = 1.0
    width: float = c.DET_U_MM
    height: float = c.DET_V_MM

    @property
    def u(self):
        n = int(round(self.width / self.pixel))
        return (np.arange(n) - (n - 1) / 2) * self.pixel

    @property
    def v(self):
        n = int(round(self.height / self.pixel))
        return (np.arange(n) - (n - 1) / 2) * self.pixel


def tube_spectrum(kvp=c.KVP):
    """Energies (keV) and detector weights. The detector adds up photon energy."""
    import spekpy as sp

    s = sp.Spek(kvp=kvp, th=c.ANODE_ANGLE_DEG, dk=1.0)
    for material, thickness in c.FILTERS_MM:
        s.filter(material, thickness)
    energy, fluence = s.get_spectrum()
    weight = fluence * energy
    return energy, weight / weight.sum()


def photons_per_mm2():
    """Photons of the open beam on 1 mm2 of the detector in one projection (SpekPy, inverse square law)."""
    import spekpy as sp

    s = sp.Spek(kvp=c.KVP, th=c.ANODE_ANGLE_DEG, dk=1.0, z=c.SDD_MM / 10, mas=c.SCAN_MAS / c.N_PROJ)
    for material, thickness in c.FILTERS_MM:
        s.filter(material, thickness)
    return float(s.get_flu()) / 100.0  # SpekPy gives photons per cm2


@lru_cache
def _noise_factor(*settings):
    """k / N for 1 mm2, see add_quantum_noise. Kept in memory, because training calls it often."""
    energy, weight = tube_spectrum()
    number = weight / energy
    k = (number * energy**2).sum() * number.sum() / (number * energy).sum() ** 2
    return float(k) / photons_per_mm2()


def add_quantum_noise(signal, pixel_mm, rng):
    """Noise of the counted photons. signal: divided by the open beam.

    The detector adds up photon energy. So the variance is signal * k / N, where N is the number
    of photons in the open beam and k = <E^2> / <E>^2 = 1.1 comes from their spread in energy.
    k of the open beam is used everywhere. No electronic noise. Gaussian, because every pixel
    gets many photons.
    """
    factor = _noise_factor(c.KVP, c.ANODE_ANGLE_DEG, c.SCAN_MAS, c.N_PROJ, c.SDD_MM)
    variance = np.maximum(signal, 0.0) * factor / pixel_mm**2
    return (signal + rng.standard_normal(signal.shape) * np.sqrt(variance)).astype(signal.dtype)


def make_geometry(n_proj=c.N_PROJ):
    from itk import RTK as rtk

    geometry = rtk.ThreeDCircularProjectionGeometry.New()
    for i in range(n_proj):
        geometry.AddProjection(c.SAD_MM, c.SDD_MM, 360.0 * i / n_proj)
    return geometry


def gantry_frame(angle_deg):
    """Detector u axis, detector v axis and beam axis (rows), as unit vectors in patient axes.

    Taken from RTK's own geometry, so that GEANT4 and the reconstruction agree on the rotation.
    """
    import itk
    from itk import RTK as rtk

    geometry = rtk.ThreeDCircularProjectionGeometry.New()
    geometry.AddProjection(c.SAD_MM, c.SDD_MM, float(angle_deg))
    matrix = itk.array_from_matrix(geometry.GetProjectionCoordinatesToFixedSystemMatrix(0))
    beam = matrix[:3, 3] - np.array([geometry.GetSourcePosition(0)[k] for k in range(3)])
    return np.stack([matrix[:3, 0], matrix[:3, 1], beam / np.linalg.norm(beam)])


def rays(geometry, i, detector):
    """Source position and unit direction to every pixel, taken from RTK's own geometry."""
    import itk

    source = np.array([geometry.GetSourcePosition(i)[k] for k in range(3)])
    matrix = itk.array_from_matrix(geometry.GetProjectionCoordinatesToFixedSystemMatrix(i))
    vv, uu = np.meshgrid(detector.v, detector.u, indexing="ij")
    pixel = np.stack([uu, vv, np.zeros_like(uu), np.ones_like(uu)], -1) @ matrix.T
    direction = pixel[..., :3] - source
    return source, direction / np.linalg.norm(direction, axis=-1, keepdims=True)


def project(phantom, geometry, detector, energy, weight, threads=4):
    """Line integrals -ln(I/I0), shape (projection, v, u). One energy or a spectrum."""
    names = phantom.materials()
    mu = np.array([attenuation(m, energy) for m in names], np.float32)  # (material, energy)
    weight = np.asarray(weight, np.float32)
    n = len(geometry.GetGantryAngles())

    def one(i):
        lengths = phantom.path_lengths(*rays(geometry, i, detector))
        stack = np.stack([lengths[m] for m in names], -1).astype(np.float32)
        out = np.zeros(stack.shape[:2], np.float32)
        hit = stack.sum(-1) > 0
        if len(weight) == 1:
            out[hit] = stack[hit] @ mu[:, 0]
        else:
            out[hit] = -np.log(np.exp(-(stack[hit] @ mu)) @ weight)
        return out

    with ThreadPoolExecutor(threads) as pool:
        return np.stack(list(pool.map(one, range(n))))


def water_correction(energy, weight, reference_kev, max_mm=400.0):
    """Function that turns a measured line integral into the one-energy value for water.

    For each water thickness t we know the measured value p(t) with the full spectrum.
    So we can look up t from p, then return mu_water(reference) * t.
    """
    thickness = np.linspace(0, max_mm, 4001)
    p = -np.log(np.exp(-np.outer(thickness, attenuation("water", energy))) @ weight)
    mu_ref = float(attenuation("water", reference_kev)[0])
    return lambda measured: (mu_ref * np.interp(measured, p, thickness)).astype(np.float32)


def fdk(projections, geometry, detector, size=(224, 32, 224), voxel=1.0):
    """RTK FDK. Returns the volume as (z, y, x) in 1/mm, with y the patient axis."""
    import itk
    from itk import RTK as rtk

    F, F3 = itk.F, itk.Image[itk.F, 3]
    image = itk.image_from_array(np.ascontiguousarray(projections, np.float32))
    image.SetSpacing([detector.pixel, detector.pixel, 1.0])
    image.SetOrigin([float(detector.u[0]), float(detector.v[0]), 0.0])
    volume = rtk.ConstantImageSource[F3].New(
        Origin=[-(n - 1) / 2 * voxel for n in size], Spacing=[voxel] * 3, Size=list(size), Constant=0.0)
    f = rtk.FDKConeBeamReconstructionFilter[F3, F3, F].New()
    f.SetInput(0, volume.GetOutput())
    f.SetInput(1, image)
    f.SetGeometry(geometry)
    f.Update()
    return itk.array_from_image(f.GetOutput())


def voxel_axes(shape, voxel=1.0):
    return [(np.arange(n) - (n - 1) / 2) * voxel for n in shape]


def to_hu(mu, mu_water):
    return 1000.0 * (mu / mu_water - 1.0)
