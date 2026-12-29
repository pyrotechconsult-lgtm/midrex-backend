"""Shaft lining: conduction through a multilayer cylinder with convection and radiation outside.

Steady solution iterates temperature-dependent conductivities; a separate implicit
finite-difference solver gives the transient warm-up of the same wall.
"""
from __future__ import annotations

import numpy as np

SIGMA = 5.670374e-8
# k(T) = a + b T_C + c T_C^2  [W/m/K]; density kg/m3; cp J/kg/K; hot-face service limit degC
MATERIALS = {
    "alumina_60": dict(label="60 % alumina brick", k=(2.20, -9.0e-4, 5.0e-7), rho=2500, cp=1050, limit_c=1550),
    "alumina_85": dict(label="85 % alumina brick", k=(3.20, -1.4e-3, 7.0e-7), rho=2850, cp=1080, limit_c=1700),
    "fireclay": dict(label="Dense fireclay brick", k=(1.15, 2.5e-4, 0.0), rho=2150, cp=1000, limit_c=1400),
    "castable": dict(label="Low-cement castable", k=(1.55, 1.0e-4, 0.0), rho=2350, cp=1020, limit_c=1500),
    "ifb_23": dict(label="Insulating firebrick 23", k=(0.14, 1.2e-4, 0.0), rho=550, cp=1000, limit_c=1260),
    "ifb_26": dict(label="Insulating firebrick 26", k=(0.22, 1.1e-4, 0.0), rho=800, cp=1050, limit_c=1430),
    "ins_castable": dict(label="Insulating castable", k=(0.28, 8.0e-5, 0.0), rho=1000, cp=1000, limit_c=1000),
    "fibre": dict(label="Ceramic fibre board", k=(0.06, 1.4e-4, 0.0), rho=260, cp=1050, limit_c=1000),
    "calsil": dict(label="Calcium silicate board", k=(0.055, 7.0e-5, 0.0), rho=240, cp=900, limit_c=650),
    "steel": dict(label="Carbon steel shell", k=(52.0, -0.025, 0.0), rho=7850, cp=490, limit_c=350),
}
ZONES = ("reduction", "transition", "cooling")


def conductivity(mat: str, t_c):
    a, b, c = MATERIALS[mat]["k"]
    t = np.asarray(t_c, float)
    return np.maximum(a + b * t + c * t * t, 0.03)


def outside_h(t_shell_c, t_amb_c, wind_ms, emissivity):
    """Convective (combined free and forced, cubic blending) and radiative coefficients, W/m2/K."""
    dt = np.maximum(np.asarray(t_shell_c, float) - t_amb_c, 0.1)
    free = 1.31 * np.cbrt(dt)
    forced = 5.7 * np.maximum(wind_ms, 0.0) ** 0.8 * 0.75
    conv = np.cbrt(free ** 3 + forced ** 3)
    a, b = np.asarray(t_shell_c, float) + 273.15, t_amb_c + 273.15
    rad = emissivity * SIGMA * (a * a + b * b) * (a + b)
    return conv, rad


def solve_wall(t_hot_c, r_in_m, layers, wear_mm, h_inside, t_amb_c, wind_ms, emissivity, iters=60):
    """Vectorized over elevation. layers = [(material, thickness_mm), ...] from hot face outward.

    Returns heat flux per inner area [W/m2], overall U [W/m2/K, inner area], interface temperatures.
    """
    t_hot = np.atleast_1d(np.asarray(t_hot_c, float))
    r_in = np.broadcast_to(np.asarray(r_in_m, float), t_hot.shape)
    th = [max(t - (wear_mm if i == 0 else 0.0), 5.0) / 1000 for i, (_m, t) in enumerate(layers)]
    # a worn lining moves the hot face outward; the shell stays where it was built
    r = [r_in + (layers[0][1] / 1000 - th[0])]
    for t in th:
        r.append(r[-1] + t)
    n = len(layers)
    temps = np.linspace(1, 0, n + 1)[:, None] * (t_hot - t_amb_c - 40) + t_amb_c + 40
    for _ in range(iters):
        res = [1 / np.maximum(h_inside, 1e-6) * r_in / r[0]]
        for i, (m, _t) in enumerate(layers):
            k = conductivity(m, (temps[i] + temps[i + 1]) / 2)
            res.append(r_in * np.log(r[i + 1] / r[i]) / k)
        conv, rad = outside_h(temps[-1], t_amb_c, wind_ms, emissivity)
        res.append(r_in / r[-1] / (conv + rad))
        q = (t_hot - t_amb_c) / sum(res)
        new = [t_hot - q * res[0]]
        for i in range(n):
            new.append(new[-1] - q * res[i + 1])
        new = np.array(new)
        change = np.max(np.abs(new - temps))
        temps = 0.4 * temps + 0.6 * new
        if change < 1e-6:
            break
    conv, rad = outside_h(temps[-1], t_amb_c, wind_ms, emissivity)
    return {"q_w_m2": q, "u_w_m2k": 1 / sum(res), "temps_c": temps, "converged": bool(change < 1e-4),
            "conv_share": conv / (conv + rad), "h_conv": conv, "h_rad": rad, "radii_m": np.array([np.broadcast_to(x, t_hot.shape) for x in r])}


def warmup(t_hot_c: float, r_in_m: float, layers, wear_mm, h_inside, t_amb_c, wind_ms, emissivity,
           hours: float = 96.0, steps: int = 192, nodes: int = 8) -> dict:
    """Implicit cylindrical finite volumes; constant gas-side temperature from t = 0."""
    dr, mats, r = [], [], [r_in_m]
    for i, (m, t) in enumerate(layers):
        th = max(t - (wear_mm if i == 0 else 0), 5.0) / 1000
        k = 1 if m == "steel" else nodes
        dr += [th / k] * k
        mats += [m] * k
    dr = np.array(dr)
    r = r_in_m + np.concatenate([[0], np.cumsum(dr)])
    rc = (r[1:] + r[:-1]) / 2
    n, dt = len(dr), hours * 3600 / steps
    cap = np.array([MATERIALS[m]["rho"] * MATERIALS[m]["cp"] for m in mats]) * np.pi * (r[1:] ** 2 - r[:-1] ** 2)
    t = np.full(n, float(t_amb_c))
    hist, times, loss, stored, inp = [t.copy()], [0.0], [0.0], [0.0], [0.0]
    for s in range(1, steps + 1):
        kc = np.array([conductivity(m, x) for m, x in zip(mats, t)]).astype(float)
        g = np.zeros(n + 1)
        half = [np.log(rc / r[:-1]) / (2 * np.pi * kc), np.log(r[1:] / rc) / (2 * np.pi * kc)]
        g[0] = 1 / (1 / (h_inside * 2 * np.pi * r[0]) + half[0][0])
        g[1:n] = 1 / (half[1][:-1] + half[0][1:])
        conv, rad = outside_h(t[-1], t_amb_c, wind_ms, emissivity)
        g[n] = 1 / (half[1][-1] + 1 / ((conv + rad) * 2 * np.pi * r[-1]))
        a = np.diag(cap / dt + g[:-1] + g[1:]) - np.diag(g[1:n], 1) - np.diag(g[1:n], -1)
        b = cap / dt * t
        b[0] += g[0] * t_hot_c
        b[-1] += g[n] * t_amb_c
        new = np.linalg.solve(a, b)
        stored.append(float((cap * (new - t)).sum() / dt))
        t = new
        loss.append(float(g[n] * (t[-1] - t_amb_c)))
        inp.append(float(g[0] * (t_hot_c - t[0])))
        hist.append(t.copy())
        times.append(s * dt / 3600)
    err = max(abs(i - o - s) for i, o, s in zip(inp[1:], loss[1:], stored[1:]))
    return {"hours": times, "radius_m": rc.tolist(), "temps_c": np.array(hist), "loss_w_m": loss,
            "input_w_m": inp, "balance_error_w_m": err, "materials": mats}
