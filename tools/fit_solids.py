"""Regenerate the solid heat-capacity fits in app/plant/thermo.py.  python -m tools.fit_solids

Cp = a + bT + c/T^2 + dT^2 + eT^3, fitted to tabulated H(T) - H(298.15 K). Hematite and magnetite: NIST-JANAF tables
Fe-030 and Fe-032. Wustite and iron: NIST WebBook Shomate forms (Chase 1998). Enthalpy, not Cp, is fitted, so the
magnetic peaks are carried in the integral even though the curve through them is smooth.
"""
import numpy as np

T0 = 298.15
HEM = {400: 11.443, 500: 24.058, 600: 37.713, 700: 52.259, 800: 67.658, 900: 83.894, 1000: 100.521, 1100: 115.58}
MAG = {400: 16.240, 500: 34.424, 600: 54.671, 700: 76.934, 800: 101.214, 900: 127.51, 1000: 147.594, 1100: 167.677, 1200: 187.760}


def shomate(t, a, b, c, d, e, f, h):
    t = t / 1000
    return a * t + b * t ** 2 / 2 + c * t ** 3 / 3 + d * t ** 4 / 4 - e / t + f - h


def feo(t):
    return shomate(t, 45.75120, 18.78553, -5.952201, 0.852779, -0.081265, -286.7429, -272.0441)


def iron(t):
    if t <= 700:
        return shomate(t, 18.42868, 24.64301, -8.913720, 9.664706, -0.012643, -6.573022, 0)
    if t <= 1042:
        return shomate(t, -57767.65, 137919.7, -122773.2, 38682.42, 3993.080, 24078.67, 0)
    if t <= 1100:
        return shomate(t, -325.8859, 28.92876, 0, 0, 411.9629, 745.8231, 0)
    return shomate(t, 23.97449, 8.367750, 0.000277, -0.000086, -0.000005, 0.268027, 7.788015) + 7.788015     # austenite


def fit(pts):
    t, h = np.array(list(pts), float), np.array(list(pts.values()), float)
    s = np.array([1, 1e-3, 1e5, 1e-6, 1e-9])
    a = np.stack([t - T0, (t ** 2 - T0 ** 2) / 2, -(1 / t - 1 / T0), (t ** 3 - T0 ** 3) / 3, (t ** 4 - T0 ** 4) / 4], 1) / 1000 * s
    w = 1 / np.maximum(h, 5)
    q = np.linalg.solve((a * w[:, None]).T @ (a * w[:, None]) + 1e-9 * np.eye(5), (a * w[:, None]).T @ (h * w)) * s
    return q, a / s @ q - h


if __name__ == "__main__":
    grid = np.arange(350.0, 1301.0, 50)
    for n, p in (("Fe2O3", HEM), ("Fe3O4", MAG), ("FeO", {t: feo(t) for t in grid}), ("Fe", {t: iron(t) for t in grid})):
        q, e = fit(p)
        print(n, "[" + ", ".join(f"{v:.6g}" for v in q) + "]", "largest error kJ/mol", round(np.abs(e).max(), 2))
