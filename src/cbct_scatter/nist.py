"""NIST mass attenuation coefficients (Hubbell and Seltzer), copied by hand.

Source: https://physics.nist.gov/PhysRefData/XrayMassCoef/tab4.html (pages water,
bone, adipose, lung). Units cm2/g. They are totals and include coherent scattering.
"""
KEV = [30, 40, 50, 60, 80, 100, 150]
MU_RHO = {
    "water": [0.3756, 0.2683, 0.2269, 0.2059, 0.1837, 0.1707, 0.1505],
    "bone": [1.331, 0.6655, 0.4242, 0.3148, 0.2229, 0.1855, 0.1480],
    "fat": [0.3063, 0.2396, 0.2123, 0.1974, 0.1800, 0.1688, 0.1500],
    "lung": [0.3815, 0.2699, 0.2270, 0.2053, 0.1826, 0.1695, 0.1493],
}
