"""From a few coarse, noisy GEANT4 scatter images to smooth scatter for every projection.

Scatter changes slowly over the detector and over the scan angle. So it can be simulated at
a few angles on large pixels, then smoothed and interpolated. Bootsma et al. (2013),
doi:10.1118/1.4822484, support this with a Fourier analysis of simulated scatter.
"""
import numpy as np


def smooth(images, sigma_mm, pixel_mm=10.0):
    """Gaussian smoothing over the detector only. images: (..., v, u). 0 means no smoothing.

    Outside the detector there are no data. Dividing by the smoothed weight of a flat image
    of ones means that only real pixels count near the edges.
    """
    from scipy.ndimage import gaussian_filter

    images = np.asarray(images, float)
    if sigma_mm == 0:
        return images
    sigma = [0.0] * (images.ndim - 2) + [sigma_mm / pixel_mm] * 2
    flat = gaussian_filter(np.ones(images.shape[-2:]), sigma[-2:], mode="constant")
    return gaussian_filter(images, sigma, mode="constant") / flat


def interpolate_angles(images, angles_deg, wanted_deg):
    """Periodic cubic spline over the scan angle. images: (angle, v, u)."""
    from scipy.interpolate import CubicSpline

    order = np.argsort(angles_deg)
    x = np.asarray(angles_deg, float)[order]
    y = np.asarray(images, float)[order]
    spline = CubicSpline(np.append(x, x[0] + 360.0), np.concatenate([y, y[:1]]), bc_type="periodic")
    return spline(x[0] + (np.asarray(wanted_deg, float) - x[0]) % 360.0)


def to_detector(images, detector, pixel_mm=10.0):
    """Cubic interpolation from the coarse pixels to the pixels of the given detector."""
    from scipy.ndimage import map_coordinates, spline_filter

    n_v, n_u = images.shape[-2:]
    row = detector.v / pixel_mm + (n_v - 1) / 2  # pixel centres, counted in coarse pixels
    column = detector.u / pixel_mm + (n_u - 1) / 2
    grid = np.meshgrid(row, column, indexing="ij")
    return np.stack([map_coordinates(spline_filter(image, mode="nearest"), grid, prefilter=False, mode="nearest")
                     for image in images]).astype(np.float32)


def full_scatter(images, angles_deg, wanted_deg, detector, sigma_mm, pixel_mm=10.0):
    """The whole chain: smooth over the detector, interpolate the angle, go to fine pixels."""
    coarse = interpolate_angles(smooth(images, sigma_mm, pixel_mm), angles_deg, wanted_deg)
    return np.maximum(to_detector(coarse, detector, pixel_mm), 0.0)
