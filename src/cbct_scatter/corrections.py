"""Simple scatter corrections. They see only the measured signal, never the true scatter.

All signals are divided by the open beam, on 1 cm pixels, shape (view, v, u).

constant : the same scatter value everywhere.
kernel   : scatter made along a ray is taken as proportional to I * (-ln I), where I is the
           measured signal. This source is spread with a wide Gaussian. The idea and the
           source term are from Ohnesorge et al. (1999), doi:10.1007/s003300050710 (abstract
           read) and patent US 5,666,391 (same first author); see also Maier et al. (2019),
           doi:10.1002/mp.13274. The Gaussian shape and the fit below are our own choice.
"""
import numpy as np

PIXEL_MM = 10.0
LARGEST_SCATTER_FRACTION = 0.9  # never remove more than this; value from Wang 2018, doi:10.1002/mp.12849


def kernel_shape(measured, sigma_mm):
    """The source I * (-ln I), spread with a normalised Gaussian. No beam, no source outside the detector."""
    from scipy.ndimage import gaussian_filter

    measured = np.asarray(measured, float)
    source = measured * -np.log(np.clip(measured, 1e-6, 1.0))
    s = sigma_mm / PIXEL_MM
    return gaussian_filter(source, (0, s, s), mode="constant", truncate=5.0)


def subtract(measured, estimate):
    """Remove the estimated scatter, but at most 90% of the signal."""
    return measured - np.clip(estimate, 0.0, LARGEST_SCATTER_FRACTION * measured)


def line_error(estimate, measured, primary):
    """Error that goes into the image: difference of the line integrals, -ln(signal).

    0 means that the corrected signal equals the scatter-free signal in that pixel.
    """
    return -np.log(subtract(measured, estimate) / primary)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def fit_factor(shapes, measured, primary):
    """The factor a for which a * shape gives the smallest RMS line error. Lists: one item per phantom."""
    from scipy.optimize import minimize_scalar

    typical = np.mean([m.mean() for m in measured]) / np.mean([s.mean() for s in shapes])
    cost = lambda a: np.sqrt(np.mean([rms(line_error(a * s, m, p)) ** 2 for s, m, p in zip(shapes, measured, primary)]))  # noqa: E731
    return float(minimize_scalar(cost, bounds=(0.0, 2 * typical), method="bounded", options=dict(xatol=1e-6 * typical)).x)
