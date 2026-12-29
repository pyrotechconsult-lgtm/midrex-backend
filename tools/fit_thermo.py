"""Fit Cp = a + bT + c/T^2 to NIST Shomate gas data over 298-1300 K and check the source rows.

Each Shomate row is self-checked: H(298.15) must return zero and S(298.15) the tabulated entropy.
"""
import numpy as np

SHOMATE = {  # A..H, valid from, S298 tabulated
    "H2": ([33.066178, -11.363417, 11.432816, -2.772874, -0.158558, -9.980797, 172.707974, 0.0], 298, 130.68),
    "CO": ([25.56759, 6.096130, 4.054656, -2.671301, 0.131021, -118.0089, 227.3665, -110.5271], 298, 197.66),
    "H2O": ([30.09200, 6.832514, 6.793435, -2.534480, 0.082139, -250.8810, 223.3967, -241.8264], 298, 188.84),
    "CO2": ([24.99735, 55.18696, -33.69137, 7.948387, -0.136638, -403.6075, 228.2431, -393.5224], 298, 213.79),
    "CH4": ([-0.703029, 108.4773, -42.52157, 5.862788, 0.678565, -76.84376, 158.7163, -74.87310], 298, 186.25),
    "N2": ([28.98641, 1.853978, -9.647459, 16.63537, 0.000117, -8.671914, 226.4168, 0.0], 298, 191.61),
}
N2_HIGH = [19.50583, 19.88705, -8.598535, 1.369784, 0.527601, -4.935202, 212.3900, 0.0]


def cp(p, t):
    x = t / 1000
    return p[0] + p[1] * x + p[2] * x ** 2 + p[3] * x ** 3 + p[4] / x ** 2


def h(p, t):
    x = t / 1000
    return p[0] * x + p[1] * x ** 2 / 2 + p[2] * x ** 3 / 3 + p[3] * x ** 4 / 4 - p[4] / x + p[5] - p[7]


def s(p, t):
    x = t / 1000
    return p[0] * np.log(x) + p[1] * x + p[2] * x ** 2 / 2 + p[3] * x ** 3 / 3 - p[4] / (2 * x ** 2) + p[6]


if __name__ == "__main__":
    t = np.linspace(298.15, 1300, 200)
    for name, (p, _t, s0) in SHOMATE.items():
        c = cp(p, t)
        if name == "N2":
            c = np.where(t > 500, cp(N2_HIGH, t), c)
        x = np.column_stack([np.ones_like(t), t, 1 / t ** 2])
        a = np.linalg.lstsq(x, c, rcond=None)[0]
        fit_h = np.trapezoid(x @ a, t)
        print(f"{name:4s} H298 {h(p, 298.15):+.3f} S298 {s(p, 298.15):.2f} ({s0})  a={a[0]:.4f} b={a[1]:.7f} c={a[2]:.4e}"
              f"  rms Cp {np.sqrt(((x @ a - c) ** 2).mean()):.3f}  dH(1300) err {fit_h - np.trapezoid(c, t):+.1f} J/mol")
