"""X-ray attenuation of the phantom materials.

Compositions (fraction by weight) and densities: NIST, table 2 of
https://physics.nist.gov/PhysRefData/XrayMassCoef/tab2.html (ICRU-44 tissues).
Lung uses the lung-tissue composition with a density of 0.26 g/cm3, because an
air-filled lung is much lighter than lung tissue (1.05 g/cm3).
Attenuation data: the xraydb package (Elam tables). They are independent of GEANT4.
"""
import numpy as np
import xraydb

MATERIALS = {
    "water": (1.00, {"H": 0.111898, "O": 0.888102}),
    "fat": (0.95, {"H": 0.114, "C": 0.598, "N": 0.007, "O": 0.278, "Na": 0.001, "S": 0.001, "Cl": 0.001}),
    "bone": (1.92, {"H": 0.034, "C": 0.155, "N": 0.042, "O": 0.435, "Na": 0.001, "Mg": 0.002,
                    "P": 0.103, "S": 0.003, "Ca": 0.225}),
    "lung": (0.26, {"H": 0.103, "C": 0.105, "N": 0.031, "O": 0.749, "Na": 0.002, "P": 0.002,
                    "S": 0.003, "Cl": 0.003, "K": 0.002}),
}


def mass_attenuation(material, energy_kev):
    """Total mass attenuation coefficient in cm2/g (scattering included)."""
    energy_ev = np.atleast_1d(np.asarray(energy_kev, float)) * 1e3
    _, parts = MATERIALS[material]
    return sum(f * xraydb.mu_elam(element, energy_ev, kind="total") for element, f in parts.items())


def attenuation(material, energy_kev):
    """Linear attenuation coefficient in 1/mm."""
    return MATERIALS[material][0] * mass_attenuation(material, energy_kev) / 10.0
