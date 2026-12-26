"""One simulated scan of one phantom, with scatter, ready for any correction (Stages 4 to 6), and the measures."""
import numpy as np

from . import config as c, scan, scatter
from .materials import attenuation

E_REF = 60.0        # reference energy of the water correction
SIGMA_MM = 25.0     # smoothing of the GEANT4 scatter, as tested in Stage 3
COARSE_MM = 10.0
DETECTOR = scan.Detector(pixel=1.0, height=60.0)  # the 16 mm slab needs only the middle rows
SIZE = (248, 16, 248)                             # voxels of 1 mm; covers phantoms up to 24 cm


def volume_size(phantom):
    """SIZE, or a larger volume for a phantom that does not fit. The voxel centres stay the same."""
    reach = np.hypot(phantom.body.x, phantom.body.z) + phantom.body.radius
    n = SIZE[0] if reach <= SIZE[0] / 2 else 2 * int(np.ceil(reach + 2))
    return n, SIZE[1], n


def coarse_primary(phantom, views):
    """Ray-traced primary on the whole detector, averaged to 1 cm pixels, for evenly spaced views."""
    energy, weight = scan.tube_spectrum()
    fine = np.exp(-scan.project(phantom, scan.make_geometry(views), scan.Detector(pixel=2.5), energy, weight))
    n_v, n_u = (int(round(size / COARSE_MM)) for size in (c.DET_V_MM, c.DET_U_MM))
    return fine.reshape(views, n_v, 4, n_u, 4).mean((2, 4))


class Experiment:
    """Signals are divided by the open beam.

    primary, measured               : 1 mm pixels, the middle 6 cm of the detector, 360 views
    primary_coarse, measured_coarse : 1 cm pixels, whole detector, 360 views (input for the corrections)
    """

    def __init__(self, phantom, scatter_views, angles_deg):
        self.phantom, self.geometry = phantom, scan.make_geometry()
        energy, weight = scan.tube_spectrum()
        self.correct_beam_hardening = scan.water_correction(energy, weight, E_REF)
        self.primary = np.exp(-scan.project(phantom, self.geometry, DETECTOR, energy, weight))
        self.primary_coarse = coarse_primary(phantom, c.N_PROJ)
        self.set_scatter(scatter_views, angles_deg)

    def set_scatter(self, scatter_views, angles_deg):
        """Use the scatter of this GEANT4 scan. Can be called again for a repeated scan of the same phantom."""
        every_angle = np.arange(c.N_PROJ) * 360.0 / c.N_PROJ
        true = scatter.interpolate_angles(scatter.smooth(scatter_views, SIGMA_MM), angles_deg, every_angle)
        self.scatter_coarse = np.maximum(true, 0.0)
        self.measured_coarse = self.primary_coarse + self.scatter_coarse
        self.measured = self.primary + self.to_fine(self.scatter_coarse)

    @staticmethod
    def to_fine(coarse):
        return np.maximum(scatter.to_detector(coarse, DETECTOR, COARSE_MM), 0.0)

    def image(self, signal):
        """HU image (z, y, x) from a signal on the fine pixels."""
        line = -np.log(np.maximum(signal, 1e-6)).astype(np.float32)
        volume = scan.fdk(self.correct_beam_hardening(line), self.geometry, DETECTOR, size=volume_size(self.phantom))
        return scan.to_hu(volume, float(attenuation("water", E_REF)[0]))


def grids(size=SIZE):
    z, _, x = np.meshgrid(*scan.voxel_axes((size[2], size[1], size[0])), indexing="ij")
    return x, z


class Zones:
    """Which voxel belongs to what. The outer 5 mm of the body and 3 mm around each insert are left out."""

    def __init__(self, phantom):
        self.x, self.z = grids(volume_size(phantom))
        self.r = np.hypot(self.x - phantom.body.x, self.z - phantom.body.z)
        self.body = self.r <= phantom.body.radius - 5.0
        self.water, self.cores = self.body.copy(), []
        for part in phantom.inserts:
            distance = self.distance(part)
            if part.inner_radius > 0:
                middle, half = (part.radius + part.inner_radius) / 2, (part.radius - part.inner_radius) / 2
                self.cores.append(np.abs(distance - middle) <= 0.7 * half)
                self.water &= np.abs(distance - middle) > half + 3.0
            else:
                self.cores.append(distance <= 0.7 * part.radius)
                self.water &= distance > part.radius + 3.0

    def distance(self, part):
        return np.hypot(self.x - part.x, self.z - part.z)


def compare(image, reference, phantom):
    """HU error against the scatter-free image, inside the phantom without its outer 5 mm."""
    zones, error, by_material = Zones(phantom), image - reference, {}
    size = np.abs(error[zones.body])
    for part, core in zip(phantom.inserts, zones.cores):
        by_material.setdefault(part.material, []).append(float(error[core].mean()))
    by_material["water"] = [float(error[zones.water].mean())]
    return dict(rms_hu=float(np.sqrt((error[zones.body] ** 2).mean())), mean_hu=float(error[zones.body].mean()),
                percentile_99_hu=float(np.percentile(size, 99)), largest_voxel_hu=float(size.max()),
                mean_error_hu_by_material={m: float(np.mean(v)) for m, v in by_material.items()})


def cupping(image, phantom):
    """Uniformity: water near the edge (5 to 25 mm deep) minus water in the middle (inner half of the radius), HU.

    0 is even. A positive value means that the middle is too dark.
    """
    zones, radius = Zones(phantom), phantom.body.radius
    edge, middle = zones.water & (zones.r >= radius - 25.0), zones.water & (zones.r <= radius / 2)
    return float(image[edge].mean() - image[middle].mean())


def contrast_and_noise(image, noisy_image, phantom):
    """For every solid rod: contrast to the water 3 to 10 mm around it, and the noise there (both in HU).

    The contrast comes from the image without quantum noise. The noise is the spread of the
    difference (image with quantum noise - the same image without). So streaks and cupping
    do not count as noise. The contrast-to-noise ratio is |contrast| / noise.
    """
    zones, noise, rods = Zones(phantom), noisy_image - image, []
    for part, core in zip(phantom.inserts, zones.cores):
        if part.inner_radius > 0:
            continue
        ring = zones.water & (zones.distance(part) <= part.radius + 10.0)
        rods.append(dict(material=part.material, contrast_hu=float(image[core].mean() - image[ring].mean()),
                         noise_hu=float(noise[core | ring].std())))
    return rods, float(noise[zones.water].std())
