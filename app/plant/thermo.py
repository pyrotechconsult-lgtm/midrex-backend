"""Species thermochemistry with one consistent formation + sensible enthalpy basis.

Cp = a + b T + c/T^2 [kJ/(kmol K)], 298.15 K reference. Gas constants are least-squares fits
to the NIST WebBook Shomate forms over 298-1300 K (tools/fit_thermo.py regenerates them).
Iron and oxide enthalpies are fitted to NIST-JANAF tables (tools/fit_solids.py); the magnetic and
alpha-gamma peaks are carried in the integral, not resolved. Outside 280-1300 K they extend linearly.
Enthalpy h is MJ/kmol, entropy kJ/(kmol K), temperature K.
"""
from __future__ import annotations

import numpy as np

R = 8.314462618          # kJ/(kmol K)
T0 = 298.15
FE, O, H, C, N = 55.845, 15.999, 1.008, 12.011, 14.007
WUSTITE_Y = 1.0         # stoichiometric FeO, the laboratory reporting basis (see MODEL_CARD)

GAS = ("H2", "CO", "H2O", "CO2", "CH4", "N2")
SOLID = ("Fe2O3", "Fe3O4", "FeO", "Fe", "Fe3C", "C", "H2O_l", "Gangue")
MW_G = np.array([2 * H, C + O, 2 * H + O, C + 2 * O, C + 4 * H, 2 * N])
MW_S = np.array([2 * FE + 3 * O, 3 * FE + 4 * O, WUSTITE_Y * FE + O, FE, 3 * FE + C, C, 2 * H + O, 60.084])

# element matrix rows Fe, O, H, C, N, Inert; columns GAS then SOLID
ELEMENTS = ("Fe", "O", "H", "C", "N", "Inert")
A_G = np.array([[0, 0, 0, 0, 0, 0], [0, 1, 1, 2, 0, 0], [2, 0, 2, 0, 4, 0],
                [0, 1, 0, 1, 1, 0], [0, 0, 0, 0, 0, 2], [0, 0, 0, 0, 0, 0]], float)
A_S = np.array([[2, 3, WUSTITE_Y, 1, 3, 0, 0, 0], [3, 4, 1, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 2, 0],
                [0, 0, 0, 0, 1, 1, 0, 0], [0] * 8, [0, 0, 0, 0, 0, 0, 0, 1]], float)

# formation enthalpy MJ/kmol, entropy kJ/kmol/K, Cp a, b, c
HF_G = np.array([0.0, -110.53, -241.83, -393.52, -74.87, 0.0])
S_G = np.array([130.68, 197.66, 188.84, 213.79, 186.25, 191.61])
CP_G = np.array([
    [27.1111, 0.0030880, 1.0981e5], [26.7102, 0.0062968, 2.4977e4], [28.2634, 0.0128323, 1.3588e5],
    [42.9763, 0.0119495, -9.5408e5], [30.0262, 0.0417451, -8.5010e5], [26.2047, 0.0062773, 8.6044e4]])
HF_S = np.array([-825.5, -1120.9, -272.04, 0.0, 25.1, 0.0, -285.83, -910.7])
CP_S = np.array([            # a, b, c, d, e of Cp = a + bT + c/T^2 + dT^2 + eT^3
    [73.6638, 0.106318, -336637, 6.64082e-05, -8.44048e-08], [2.01517, 0.350629, 3.34985e+06, 1.57175e-04, -2.89129e-07],
    [46.7264, 0.0157537, -115664, -2.61222e-06, -3.85457e-10], [190.152, -0.566736, -4.80216e+06, 7.0094e-04, -2.69925e-07],
    [100.0, 0.025, 0.0, 0, 0], [16.86, 0.00477, -8.54e5, 0, 0], [75.4, 0.0, 0.0, 0, 0], [56.0, 0.0154, -1.44e6, 0, 0]])
T_FIT = (280.0, 1300.0)
S_C = 5.74


def _h(t, hf, cp):
    t = np.asarray(t, float)[..., None]
    return hf + (cp[:, 0] * (t - T0) + 0.5 * cp[:, 1] * (t ** 2 - T0 ** 2)
                 - cp[:, 2] * (1 / t - 1 / T0)) / 1000


def h_gas(t):
    """Total molar enthalpy of each gas species, last axis GAS."""
    return _h(t, HF_G, CP_G)


def _cp_solid(t):
    return CP_S[:, 0] + t * (CP_S[:, 1] + t * (CP_S[:, 3] + t * CP_S[:, 4])) + CP_S[:, 2] / t ** 2


_CP_LO, _CP_HI = _cp_solid(T_FIT[0]), _cp_solid(T_FIT[1])


def h_solid(t):
    t = np.asarray(t, float)[..., None]
    x = np.clip(t, *T_FIT)
    d = t - x
    return (_h(x[..., 0], HF_S, CP_S) + (CP_S[:, 3] * (x ** 3 - T0 ** 3) / 3 + CP_S[:, 4] * (x ** 4 - T0 ** 4) / 4
                                         + np.where(d > 0, _CP_HI, _CP_LO) * d) / 1000)


def cp_gas(t):
    t = np.asarray(t, float)[..., None]
    return CP_G[:, 0] + CP_G[:, 1] * t + CP_G[:, 2] / t ** 2


def _s(t, s0, cp):
    t = np.asarray(t, float)[..., None]
    return s0 + cp[:, 0] * np.log(t / T0) + cp[:, 1] * (t - T0) - 0.5 * cp[:, 2] * (1 / t ** 2 - 1 / T0 ** 2)


def gibbs_gas(t):
    """g = h - T s in kJ/kmol."""
    return 1000 * h_gas(t) - np.asarray(t, float)[..., None] * _s(t, S_G, CP_G)


def gibbs_c(t):
    t = np.asarray(t, float)
    i = 5
    return 1000 * h_solid(t)[..., i] - t * _s(t, np.array([S_C]), CP_S[i:i + 1])[..., 0]


# ln K = a + b/T for FeO + CO (lines cross at 570 degC, CO2:CO = 0.97) and for Fe3O4 + CO,
# drawn through that triple point and the wustite-magnetite oxygen buffer at 900 degC (K = 3.65).
T_TRIPLE = 843.15
WF_CO = (-2.700, 2251.6)
_B = np.log(3.65) - (WF_CO[0] + WF_CO[1] / T_TRIPLE)
MW_CO = (float(np.log(3.65) + _B / (1 / T_TRIPLE - 1 / 1173.15) / 1173.15), float(-_B / (1 / T_TRIPLE - 1 / 1173.15)))


def ln_k(t) -> dict:
    """Natural log of equilibrium constants on a 1 bar standard state.

    Oxide steps use widely published CO correlations per mole of oxygen removed; the hydrogen
    constants follow from the gas-phase water-gas shift so the set is thermodynamically closed.
    """
    t = np.asarray(t, float)
    g = gibbs_gas(t)
    gc = gibbs_c(t)
    rt = R * t
    wgs = -(g[..., 3] + g[..., 0] - g[..., 1] - g[..., 2]) / rt
    smr = -(g[..., 1] + 3 * g[..., 0] - g[..., 4] - g[..., 2]) / rt
    crack = -(gc + 2 * g[..., 0] - g[..., 4]) / rt
    boud = -(gc + g[..., 3] - 2 * g[..., 1]) / rt
    hm = 4.91 + 6235 / t
    mw, wf = MW_CO[0] + MW_CO[1] / t, WF_CO[0] + WF_CO[1] / t
    y = WUSTITE_Y
    mf = ((4 - 3 / y) * mw + (3 / y) * wf) / 4
    cem = -(26690 - 24.77 * t) / rt
    return {"HM_CO": hm, "MW_CO": mw, "WF_CO": wf, "MF_CO": mf,
            "HM_H2": hm - wgs, "MW_H2": mw - wgs, "WF_H2": wf - wgs, "MF_H2": mf - wgs,
            "WGS": wgs, "SMR": smr, "CRACK": crack, "BOUD": boud, "CEM": cem}


# ---- stoichiometry: columns GAS + SOLID -------------------------------------------------
REACTIONS = ("Fe2O3→Fe3O4 (H2)", "Fe3O4→FeO (H2)", "FeO→Fe (H2)", "Fe3O4→Fe (H2)",
             "Fe2O3→Fe3O4 (CO)", "Fe3O4→FeO (CO)", "FeO→Fe (CO)", "Fe3O4→Fe (CO)",
             "Water-gas shift", "Steam reforming", "CH4 cracking", "Boudouard", "Cementite", "Drying", "C + FeO→Fe + CO")


def _nu() -> np.ndarray:
    nu = np.zeros((len(REACTIONS), 14))
    y = WUSTITE_Y
    a = 1 / (4 - 3 / y)
    steps = [{6: -3, 7: 2}, {7: -a, 8: 3 * a / y}, {8: -1, 9: y}, {7: -0.25, 9: 0.75}]
    for k, (x, xo) in enumerate(((0, 2), (1, 3))):
        for s, d in enumerate(steps):
            row = nu[4 * k + s]
            row[x], row[xo] = -1, 1
            for col, v in d.items():
                row[col] = v
    nu[8, [1, 2, 3, 0]] = -1, -1, 1, 1
    nu[9, [4, 2, 1, 0]] = -1, -1, 1, 3
    nu[10, [4, 0, 11]] = -1, 2, 1
    nu[11, [1, 3, 11]] = -2, 1, 1
    nu[12, [9, 11, 10]] = -3, -1, 1
    nu[13, [12, 2]] = -1, 1
    nu[14, [11, 8, 9, 1]] = -1, -1, y, 1
    return nu


NU = _nu()
A_ALL = np.hstack([A_G, A_S])


def reaction_enthalpy(t) -> np.ndarray:
    """MJ per kmol extent for every reaction at temperature t (scalar)."""
    h = np.concatenate([h_gas(t), h_solid(t)], axis=-1)
    return h @ NU.T


# ---- transport properties ---------------------------------------------------------------
_MU0 = np.array([8.4, 16.6, 9.2, 13.7, 10.2, 16.6]) * 1e-6   # Pa s at 273 K
_MUEXP = np.array([0.68, 0.71, 1.12, 0.82, 0.87, 0.69])
_LA0 = np.array([0.168, 0.0232, 0.0161, 0.0146, 0.0302, 0.0240])  # W/m/K at 273 K
_LAEXP = np.array([0.76, 0.80, 1.35, 1.20, 1.45, 0.74])


def viscosity(y, t):
    """Herning-Zipperer mixture viscosity, Pa s."""
    r = np.asarray(t, float)[..., None] / 273.15
    w = y * np.sqrt(MW_G)
    return (w * _MU0 * r ** _MUEXP).sum(-1) / w.sum(-1)


def conductivity(y, t):
    """Wassiljewa-type estimate with cube-root mass weighting, W/m/K."""
    r = np.asarray(t, float)[..., None] / 273.15
    w = y * np.cbrt(MW_G)
    return (w * _LA0 * r ** _LAEXP).sum(-1) / w.sum(-1)


def diffusivity(t, p_bar):
    """Effective binary diffusivity of H2 and CO in the reducing mixture, m2/s."""
    f = (np.asarray(t, float) / 298.15) ** 1.75 / np.asarray(p_bar, float)
    return 0.78e-4 * f, 0.20e-4 * f


def psat_bar(t):
    """Water saturation pressure (Antoine 60-150 C form, extended), bar."""
    tc = np.clip(np.asarray(t, float) - 273.15, -20, 300)
    return 10 ** (8.07131 - 1730.63 / (233.426 + tc)) / 750.062
