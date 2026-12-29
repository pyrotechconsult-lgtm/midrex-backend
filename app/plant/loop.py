"""Process gas loop: scrubber, split, compression, reformer, burners, heat recovery, cooling loop.

The loop is solved backwards from the bustle requirement. Four plant actions are found so the
reformed gas meets the bustle set-points: recycle split, process natural gas, enrichment natural
gas and scrubber exit temperature (which sets recycle moisture and so H2/CO). Nitrogen and the
H2O/CO2 split then follow from the balance; closed-loop runs feed them back to the shaft.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares

from . import thermo as th

NM3 = 22.414
NG = np.array([0.0, 0.0, 0.0, 0.010, 0.970, 0.020])       # simplified natural gas, mole fractions
LHV = np.array([241.83, 282.99, 0.0, 0.0, 802.32, 0.0])    # MJ/kmol
O2_CP = np.array([[29.9, 0.0042, -1.67e5]])


def h_o2(t):
    return float(th._h(t, np.array([0.0]), O2_CP)[0])


def h_stream(n, t):
    return float((n * th.h_gas(t)).sum())


def reform(feed: np.ndarray, t_out_k: float, p_bar: float, approach_k: float) -> tuple[np.ndarray, float, float]:
    """Steam reforming and shift equilibrium. Dry reforming is their linear combination."""
    lk = th.ln_k(t_out_k - approach_k)
    k_s, k_w = np.exp(float(lk["SMR"])), np.exp(float(th.ln_k(t_out_k)["WGS"]))

    def shifted(x):
        h, c, w, d, m = feed[0] + 3 * x, feed[1] + x, feed[2] - x, feed[3], feed[4] - x
        # (d+e)(h+e) = K (c-e)(w-e)
        a, b, cc = 1 - k_w, d + h + k_w * (c + w), d * h - k_w * c * w
        if abs(a) < 1e-9:
            e = -cc / b
        else:
            s = np.sqrt(max(b * b - 4 * a * cc, 0.0))
            r = [(-b + s) / (2 * a), (-b - s) / (2 * a)]
            lo, hi = -min(d, h), min(c, w)
            ok = [v for v in r if lo - 1e-9 <= v <= hi + 1e-9]
            e = min(ok, key=abs) if ok else np.clip(r[0], lo, hi)
        return np.array([h + e, c - e, w - e, d + e, m, feed[5]]), e

    def f(x):
        n, _ = shifted(x)
        n = np.maximum(n, 1e-12)
        y = n / n.sum()
        return np.log(y[1] * y[0] ** 3 * p_bar ** 2 / (y[4] * y[2])) - np.log(k_s)

    hi = min(feed[4], feed[2] + min(feed[3], feed[0]) * 0.999) * (1 - 1e-7)
    lo = -min(feed[1], feed[0] / 3) * 0.5
    if feed[4] <= 1e-9:
        return feed.copy(), 0.0, 0.0
    if f(hi) < 0:
        x = hi
    elif f(lo) > 0:
        x = lo
    else:
        x = brentq(f, lo, hi, xtol=1e-8 * max(1.0, feed[4]))
    n, e = shifted(x)
    return n, float(x), float(e)


def compress(n: np.ndarray, t_in_k: float, p1: float, p2: float, eff: float, stages: int = 2):
    """Shaft power kW with intercooling to the inlet temperature; discharge temperature K."""
    y = n / n.sum()
    cp = float((y * th.cp_gas(t_in_k + 30)).sum())
    kap = (th.R) / cp
    ratio = max(p2 / p1, 1.0) ** (1 / stages)
    dt = t_in_k * (ratio ** kap - 1) / eff
    kw = stages * n.sum() * cp * dt / 3600
    return kw, t_in_k + dt


def solve_loop(top: np.ndarray, top_t_k: float, p_top: float, bustle: np.ndarray, bustle_t_k: float, p_bustle: float,
               lp, transition_ng: float, cool_in: np.ndarray, cool_t_k: float, cool_off: np.ndarray, cool_off_t_k: float,
               p_cool: float, dri_tph: float, guess=None) -> dict:
    """All flows kmol/h. Returns a flowsheet with explicit residuals."""
    dry = top.copy()
    dry[2] = 0.0
    p_scr = max(p_top - 0.08, 1.02)
    nb = float(bustle.sum())
    h2mk = np.array([lp.h2_makeup_knm3h * 1000 / NM3, 0, 0, 0, 0, 0.0])
    p_ref = p_bustle + 0.35
    t_ref = lp.reformer_c + 273.15

    def clean(ts_c):
        yw = min(float(th.psat_bar(ts_c + 273.15)) / p_scr, 0.6)
        c = dry.copy()
        c[2] = min(dry.sum() * yw / (1 - yw), top[2])
        return c

    def build(u):
        c = clean(u[3])
        feed = u[0] * c + max(u[1], 0) * nb * NG
        out, xs, xw = reform(feed, t_ref, p_ref, lp.approach_k)
        return c, feed, out, xs, xw, out + max(u[2], 0) * nb * NG + h2mk

    want = np.array([1.0, bustle[4] / nb, (bustle[2] + bustle[3]) / nb, bustle[0] / (bustle[0] + bustle[1])])

    def res(u):
        b = build(u)[-1]
        t = b.sum()
        return np.array([t / nb - want[0], 3 * (b[4] / t - want[1]), 3 * ((b[2] + b[3]) / t - want[2]),
                         (b[0] / (b[0] + b[1]) - want[3])])

    x0 = np.array(guess if guess is not None else [0.65, 0.10, 0.02, 55.0], float)
    lo, hi = np.array([0.02, 0.0, 0.0, 25.0]), np.array([1.0, 0.6, 0.2, 80.0])
    sol = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=[0.5, 0.1, 0.02, 20.0], xtol=1e-12, ftol=1e-14, gtol=1e-12, max_nfev=60)
    u = sol.x
    c, feed, out, x_smr, x_wgs, made = build(u)
    miss = res(u) / np.array([1, 3, 3, 1])

    # scrubber
    cond = top[2] - c[2]
    t_c = u[3] + 273.15
    q_scr = h_stream(top, top_t_k) - h_stream(c, t_c) - cond * float(th.h_solid(t_c)[6])
    # compression
    kw_p, t_dis = compress(u[0] * c, t_c, p_scr, p_bustle + lp.loop_dp_bar, lp.compressor_eff)
    # reformer process side
    t_pre = lp.preheat_c + 273.15
    q_ref = h_stream(out, t_ref) - h_stream(feed, t_pre)
    q_feed = h_stream(feed, t_pre) - h_stream(u[0] * c, t_dis) - h_stream(u[1] * nb * NG, 298.15)
    # burners: fuel is unrecycled clean gas plus natural gas
    fuel0 = (1 - u[0]) * c
    t_air, t_bw = lp.air_preheat_c + 273.15, lp.bridgewall_c + 273.15
    xa = 1 + lp.excess_air_pct / 100

    def combust(f):
        o2 = 0.5 * f[0] + 0.5 * f[1] + 2 * f[4]
        flue = np.array([0, 0, f[2] + f[0] + 2 * f[4], f[3] + f[1] + f[4], 0, f[5] + 3.76 * xa * o2])
        return flue, o2 * (xa - 1), xa * o2

    def radiant(f):
        flue, o2x, o2a = combust(f)
        air = np.array([0, 0, 0, 0, 0, 3.76 * o2a])
        h_in = h_stream(f, 298.15 + 10) + h_stream(air, t_air) + o2a * h_o2(t_air)
        h_out = h_stream(flue, t_bw) + o2x * h_o2(t_bw)
        return 0.97 * (h_in - h_out)          # 3 % box loss

    q0, q1 = radiant(fuel0), radiant(fuel0 + NG)
    ngf = (q_ref - q0) / (q1 - q0)
    export = 0.0
    if ngf < 0:
        export, ngf = 1 - q_ref / q0, 0.0
    fuel = fuel0 * (1 - export) + ngf * NG
    flue, o2x, o2a = combust(fuel)
    air = np.array([0, 0, 0, 0, 0, 3.76 * o2a])
    q_air = h_stream(air, t_air) + o2a * h_o2(t_air) - h_stream(air, 298.15) - o2a * h_o2(298.15)
    h_bw = h_stream(flue, t_bw) + o2x * h_o2(t_bw)
    target = h_bw - q_air - q_feed
    g = lambda t: h_stream(flue, t) + o2x * h_o2(t) - target
    t_stack = brentq(g, 250, t_bw + 50) if g(250) < 0 < g(t_bw + 50) else float("nan")
    # delivered bustle temperature
    h_made = h_stream(out, t_ref) + h_stream(u[2] * nb * NG, 298.15) + h_stream(h2mk, 298.15)
    trim = h_stream(made, bustle_t_k) - h_made            # MJ/h heating (+) or tempering (-)
    # cooling loop
    q_cool = h_stream(cool_off, cool_off_t_k) - h_stream(cool_off, cool_t_k) if cool_off.sum() > 1 else 0.0
    kw_c = compress(cool_off, cool_t_k, max(p_cool - 0.6, 1.0), p_cool + 0.3, lp.compressor_eff, 1)[0] if cool_off.sum() > 1 else 0.0
    make_c = cool_in - cool_off                           # net species supplied to the cooling circuit
    kw_air = (o2a * 4.76) * 29.1 * 25 / 3600 / 0.7
    kw_aux = 38.0 * dri_tph
    # energy, carbon, water
    e = {"process_ng": u[1] * nb * float(NG @ LHV), "enrichment_ng": u[2] * nb * float(NG @ LHV),
         "fuel_ng": ngf * float(NG @ LHV), "transition_ng": transition_ng * float(NG @ LHV),
         "cooling_makeup": float(make_c @ LHV), "hydrogen": float(h2mk @ LHV),
         "heater_trim": max(trim, 0.0) / 0.88, "export_gas": -export * float(fuel0 @ LHV)}
    c_row = th.A_G[3]
    c_in = (u[1] + u[2]) * nb * float(NG @ c_row) + ngf * float(NG @ c_row) + transition_ng * float(NG @ c_row) + float(make_c @ c_row)
    c_trim = max(trim, 0.0) / 0.88 / float(NG @ LHV) * float(NG @ c_row)
    c_flue = float(fuel @ c_row)
    c_export = export * float(fuel0 @ c_row)
    kw = kw_p + kw_c + kw_air + kw_aux
    water = (q_scr + q_cool) / (4.18 * 12)            # t/h at a 12 K rise
    ox = (feed[2] + feed[3]) / max(feed[4], 1e-9)
    warn = []
    if np.abs(miss).max() > 2e-3:
        warn.append("The recycle loop cannot meet every bustle set-point within its limits; see the residuals")
    if ox < 1.25:
        warn.append(f"Reformer oxidant to CH4 ratio {ox:.2f} is low: carbon formation risk on catalyst")
    if t_stack == t_stack and t_stack < 393:
        warn.append("Flue gas is cooled below 120 degC: heat recovery duty exceeds what the flue can give")
    if export > 0.01:
        warn.append(f"{100 * export:.0f} % of the top-gas fuel is surplus to reformer duty and is exported")
    pct = lambda n: {s: float(100 * v / n.sum()) for s, v in zip(th.GAS, n)}
    kn = lambda n: float(np.sum(n)) * NM3 / 1000

    def stream(name, n, t_k, p):
        return {"name": name, "knm3h": kn(n), "tph": float(n @ th.MW_G) / 1000, "temp_c": float(t_k) - 273.15, "p_bara": float(p), "pct": pct(n)}

    streams = [stream("Top gas", top, top_t_k, p_top), stream("Clean top gas", c, t_c, p_scr),
               stream("Process gas to reformer", feed, t_pre, p_bustle + 0.8), stream("Reformed gas", out, t_ref, p_ref),
               stream("Bustle gas made by loop", made, bustle_t_k, p_bustle), stream("Burner fuel", fuel, 308.15, 1.3),
               stream("Flue gas", flue, t_stack if t_stack == t_stack else 400.0, 1.0)]
    streams[-1]["pct"]["O2"] = 100 * o2x / (flue.sum() + o2x)
    if cool_off.sum() > 1:
        streams += [stream("Cooling gas supply", cool_in, cool_t_k, p_cool), stream("Cooling gas offtake", cool_off, cool_off_t_k, p_cool - 0.1)]
    return {
        "converged": bool(np.abs(miss).max() < 2e-3), "warnings": warn, "nfev": int(sol.nfev), "x": u.tolist(),
        "residual": {"flow_rel": float(miss[0]), "ch4_frac": float(miss[1]), "oxidant_frac": float(miss[2]), "h2_share": float(miss[3]),
                     "n2_pct": float(100 * (made[5] / made.sum() - bustle[5] / nb)),
                     "h2o_pct": float(100 * (made[2] / made.sum() - bustle[2] / nb)),
                     "co2_pct": float(100 * (made[3] / made.sum() - bustle[3] / nb))},
        "made_frac": (made / made.sum()).tolist(),
        "split": {"process_pct": 100 * u[0], "fuel_pct": 100 * (1 - u[0]), "export_pct_of_fuel": 100 * export},
        "scrubber": {"exit_c": float(u[3]), "duty_gjh": q_scr / 1000, "condensate_tph": cond * 18.015 / 1000, "dew_point_c": float(u[3])},
        "compressor": {"process_kw": kw_p, "discharge_c": t_dis - 273.15, "cooling_kw": kw_c, "air_blower_kw": kw_air, "auxiliaries_kw": kw_aux},
        "reformer": {"duty_gjh": q_ref / 1000, "smr_extent_kmolh": x_smr, "wgs_extent_kmolh": x_wgs, "ch4_slip_pct": pct(out)["CH4"],
                     "oxidant_ch4": float(ox), "ch4_conversion_pct": float(100 * x_smr / max(feed[4], 1e-9)),
                     "feed_preheat_gjh": q_feed / 1000, "air_preheat_gjh": q_air / 1000, "stack_c": t_stack - 273.15 if t_stack == t_stack else None,
                     "excess_o2_pct": 100 * o2x / (flue.sum() + o2x), "box_efficiency_pct": 100 * q_ref / max(float(fuel @ LHV), 1e-9)},
        "cooling": {"duty_gjh": q_cool / 1000, "makeup_knm3h": float(make_c.sum()) * NM3 / 1000},
        "trim_gjh": trim / 1000,
        "ng_knm3h": {"process": u[1] * nb * NM3 / 1000, "enrichment": u[2] * nb * NM3 / 1000, "fuel": ngf * NM3 / 1000,
                     "transition": transition_ng * NM3 / 1000},
        "energy_gjh": {k: v / 1000 for k, v in e.items()}, "energy_total_gjh": sum(e.values()) / 1000,
        "power_kw": kw, "water_circulation_m3h": water, "water_makeup_m3h": 0.022 * water,
        "carbon_kmolh": {"in_gas": c_in + c_trim, "flue": c_flue + c_trim, "export": c_export},
        "streams": streams,
    }
