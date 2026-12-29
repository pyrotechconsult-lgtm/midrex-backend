"""Benchmark receding-horizon controller (master prompt sections 5 and 7.1).

All 729 two-move sequences are evaluated together with NumPy using the same balance
functions as the displayed snapshot. The action is virtual; nothing is written to equipment.
"""
from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np

from . import ml as mlmod
from . import shaft

STEP_MIN, STEPS, MOVE_STEPS = 15, 12, 2
SLEW = np.array([8.0, 6.0, 0.15])
INPUTS = ("temperature_c", "flow_knm3h", "ch4_pct")
ABS_LO, ABS_HI = np.array([850.0, 260.0, 1.0]), np.array([1000.0, 410.0, 6.0])
LIMITS = {
    "top_c": (160.0, 590.0, "Calculated wet top gas", "degC"),
    "dp_kpa": (0.0, 110.0, "Estimated bed pressure drop", "kPa"),
    "utilization_pct": (0.0, 47.0, "Reductant utilization", "%"),
    "met_pct": (78.0, 99.95, "Metallization", "%"),
    "carbon_pct": (0.15, 4.0, "Product carbon", "wt %"),
}


def screen(bal: dict) -> np.ndarray:
    ok = np.asarray(bal["valid"])
    for key, (lo, hi, *_rest) in LIMITS.items():
        v = np.asarray(bal[key])
        ok = ok & np.isfinite(v) & (v >= lo) & (v <= hi)
    return ok


def violations(bal: dict) -> list[str]:
    out = []
    for key, (lo, hi, label, unit) in LIMITS.items():
        v = float(bal[key])
        if not lo <= v <= hi:
            out.append(f"{label} {v:.2f} {unit} is outside the synthetic screen {lo:g} to {hi:g} {unit}")
    return out


def lag(y, y_ss, tau_min):
    return y + (y_ss - y) * (1 - np.exp(-STEP_MIN / tau_min))


def taus(wet_tph: float) -> tuple[float, float]:
    tau_m = 75 * 238 / wet_tph
    return tau_m, 0.67 * tau_m


def _sequences() -> tuple[np.ndarray, np.ndarray]:
    moves = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)
    first = np.repeat(moves, 27, axis=0)
    return first, np.tile(moves, (27, 1))


def _steady(req: Any, fb, u: np.ndarray, model, use_ml: bool):
    """Steady quality for an (n, 3) array of inputs, each unique row solved once."""
    uniq, inverse = np.unique(np.round(u, 9), axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    g = req.gas
    inlet = shaft.inlet_gas_kmolh(uniq[:, 1], g.h2_co, uniq[:, 2], g.h2o_pct, g.co2_pct, g.n2_pct)
    corr, inside = np.zeros(len(uniq)), np.ones(len(uniq), bool)
    if use_ml:
        f = req.feed
        x = np.column_stack([uniq[:, 0], 1000 * uniq[:, 1] / f.wet_tph] + [np.full(len(uniq), v) for v in (
            f.pellet_fe_pct, f.lump_pct, f.moisture_pct, g.h2_co)] + [uniq[:, 2], np.full(len(uniq), f.reducibility)])
        corr, inside = model.predict(x)
    ss = shaft.steady_quality(req.feed, fb, inlet, uniq[:, 0], g.h2_co, corr)
    ok = ss["valid"] & inside & (inlet.min(-1) >= 0)
    return (inlet[inverse], ss["met_ss_pct"][inverse], ss["carbon_ss_pct"][inverse], ok[inverse], len(uniq))


def _simulate(req: Any, fb, m0: float, c0: float, inputs: list[np.ndarray], model, use_ml: bool) -> dict:
    """inputs[k] is the (n, 3) input array applied from move k onwards."""
    n = len(inputs[0])
    tau_m, tau_c = taus(req.feed.wet_tph)
    met, car = np.full(n, m0), np.full(n, c0)
    ok, track, heat = np.ones(n, bool), np.zeros(n), np.zeros(n)
    steady = [_steady(req, fb, u, model, use_ml) for u in inputs]
    rows = {k: [] for k in ("met_pct", "carbon_pct", "dri_tph", "top_c", "dp_kpa", "utilization_pct", "energy_gjt")}
    used, mass_max = [], 0.0
    for j in range(STEPS):
        k = min(j, len(inputs) - 1)
        u = inputs[k]
        inlet, m_ss, c_ss, s_ok, _ = steady[k]
        met, car = lag(met, m_ss, tau_m), lag(car, c_ss, tau_c)
        bal = shaft.balance(req.feed, fb, inlet, u[:, 0], req.gas.pressure_bara, met, car,
                            req.hdri_c, req.heat_loss_pct)
        ok &= s_ok & screen(bal)
        track += ((met - req.target.met_pct) / 0.55) ** 2 + ((car - req.target.carbon_pct) / 0.12) ** 2
        heat += req.target.economy * (bal["energy_gjt"] / 2.4) ** 2
        for key in rows:
            rows[key].append(bal["product_kgh"] / 1000 if key == "dri_tph" else bal[key])
        used.append(u)
        mass_max = max(mass_max, float(np.max(np.abs(bal["mass_error_kgh"]))))
    return {"ok": ok, "track": track, "heat": heat, "rows": {k: np.array(v) for k, v in rows.items()},
            "inputs": used, "mass_error_kgh": mass_max, "unique": sum(s[4] for s in steady)}


def _path(sim: dict, i: int) -> list[dict]:
    out = []
    for j in range(STEPS):
        row = {"minute": (j + 1) * STEP_MIN}
        row.update({k: float(v[j, i]) for k, v in sim["rows"].items()})
        row.update({name: float(sim["inputs"][j][i, q]) for q, name in enumerate(INPUTS)})
        out.append(row)
    return out


def solve(req: Any, fb, current: dict, ml_report: dict, model) -> dict:
    t0 = time.perf_counter()
    u0 = np.array([req.gas.temperature_c, req.gas.flow_knm3h, req.gas.ch4_pct])
    m0, c0 = float(current["met_pct"]), float(current["carbon_pct"])
    use_ml = bool(req.use_ml) and ml_report["in_domain"]

    hold = _simulate(req, fb, m0, c0, [u0[None, :], u0[None, :]], model, use_ml)
    hold_ok = bool(hold["ok"][0])
    hold_cost = float(hold["track"][0] + hold["heat"][0])

    reasons = []
    if req.data_quality != "good":
        reasons.append(f"Input quality is {req.data_quality}; a new valid estimate is required")
    if req.use_ml and not ml_report["in_domain"]:
        reasons.append("Hybrid model is outside its fitted domain: " + ", ".join(ml_report["outside_features"]))
    reasons += [f"Current point: {v}" for v in violations(current)]

    base = {
        "step_min": STEP_MIN, "steps": STEPS, "move_steps": MOVE_STEPS,
        "slew": dict(zip(INPUTS, SLEW.tolist())),
        "limits": {k: {"min": v[0], "max": v[1], "label": v[2], "unit": v[3]} for k, v in LIMITS.items()},
        "limits_note": "Synthetic software screens; no authority over equipment",
        "hold": _path(hold, 0), "hold_objective": hold_cost, "hold_feasible": hold_ok,
        "predicted": None, "first": None, "moves": None, "feasible": 0, "evaluated": 0, "objective": None,
        "objective_terms": None, "active_constraints": [], "target_attainment": None,
    }
    if reasons:
        return {**base, "status": "blocked", "reasons": reasons, "wall_ms": 1000 * (time.perf_counter() - t0)}

    d1, d2 = _sequences()
    u1 = u0 + d1 * SLEW
    u2 = u1 + d2 * SLEW
    eps = 1e-9
    keep = np.all((u1 >= ABS_LO - eps) & (u1 <= ABS_HI + eps) & (u2 >= ABS_LO - eps) & (u2 <= ABS_HI + eps), axis=1)
    d1, d2, u1, u2 = d1[keep], d2[keep], u1[keep], u2[keep]
    sim = _simulate(req, fb, m0, c0, [u1, u2], model, use_ml)
    move = 0.16 * ((d1 ** 2).sum(1) + (d2 ** 2).sum(1))
    cost = sim["track"] + sim["heat"] + move
    n_ok = int(sim["ok"].sum())
    out = {**base, "evaluated": int(len(cost)), "feasible": n_ok, "unique_steady_solves": sim["unique"]}
    if not n_ok:
        return {**out, "status": "blocked", "reasons": ["No candidate satisfies every screen over the horizon"],
                "wall_ms": 1000 * (time.perf_counter() - t0)}

    size = np.abs(d1).sum(1) + np.abs(d2).sum(1)
    order = np.lexsort((np.arange(len(cost)), size, np.round(np.where(sim["ok"], cost, np.inf), 9)))
    best = int(order[0])
    path = _path(sim, best)
    end, active = path[-1], []
    for key, (lo, hi, label, unit) in LIMITS.items():
        v = sim["rows"][key][:, best]
        margin = min(float(v.min() - lo), float(hi - v.max()))
        if margin < 0.05 * (hi - lo):
            active.append({"name": label, "margin": margin, "unit": unit})
    dm, dc = end["met_pct"] - req.target.met_pct, end["carbon_pct"] - req.target.carbon_pct
    reached = abs(dm) <= 0.3 and abs(dc) <= 0.05
    notes = [] if reached else [
        f"Feasible, but at 180 min metallization is {dm:+.2f} pp and carbon {dc:+.3f} wt % from target"]
    return {**out, "status": "ok", "reasons": notes, "predicted": path,
            "first": {name: float(v) for name, v in zip(INPUTS, u1[best])},
            "moves": [{name: float(v) for name, v in zip(INPUTS, d * SLEW)} for d in (d1[best], d2[best])],
            "objective": float(cost[best]),
            "objective_terms": {"quality": float(sim["track"][best]), "energy": float(sim["heat"][best]),
                                "movement": float(move[best]), "hold_quality": float(hold["track"][0]),
                                "hold_energy": float(hold["heat"][0])},
            "active_constraints": active,
            "target_attainment": {"reached": reached, "met_error_pp": dm, "carbon_error_pp": dc},
            "next_state": {"met_pct": path[0]["met_pct"], "carbon_pct": path[0]["carbon_pct"]},
            "max_forecast_mass_error_kgh": sim["mass_error_kgh"],
            "wall_ms": 1000 * (time.perf_counter() - t0)}


def run(req: Any, model) -> dict:
    fb = shaft.feed_basis(req.feed)
    g = req.gas
    inlet = shaft.inlet_gas_kmolh(g.flow_knm3h, g.h2_co, g.ch4_pct, g.h2o_pct, g.co2_pct, g.n2_pct)
    if inlet.min() < 0:
        raise shaft.ModelError("gas", "Specified CH4, H2O, CO2 and N2 exceed 100 %", "Correct the wet gas analysis")
    phys = shaft.steady_quality(req.feed, fb, inlet, g.temperature_c, g.h2_co)
    if not bool(phys["valid"]):
        raise shaft.ModelError("gas", "Reducing driving force is not positive",
                               "Raise H2+CO or lower H2O+CO2 in the bustle gas")
    rep = model.report(req.feed, g, req.use_ml, float(phys["met_physics_pct"]))
    ss = shaft.steady_quality(req.feed, fb, inlet, g.temperature_c, g.h2_co, rep["applied_pp"])
    if req.state is None:
        met, car, origin = float(ss["met_ss_pct"]), float(ss["carbon_ss_pct"]), "steady initialization"
    else:
        met, car, origin = req.state.met_pct, req.state.carbon_pct, "supplied previous state"
    bal = shaft.balance(req.feed, fb, inlet, g.temperature_c, g.pressure_bara, met, car, req.hdri_c, req.heat_loss_pct)
    shaft.reject_infeasible(bal)
    current = shaft.report(req.feed, g, fb, inlet, bal, req.hdri_c)
    current["state_origin"] = origin
    current["steady"] = {"met_pct": float(ss["met_ss_pct"]), "carbon_pct": float(ss["carbon_ss_pct"]),
                         "met_physics_pct": float(phys["met_physics_pct"])}
    if current["top_gas"]["temperature_c"] < 25:
        current["warnings"] = ["Heat deficit: solved top gas temperature is below the enthalpy reference"]
    tm, tc = taus(req.feed.wet_tph)
    mpc = solve(req, fb, bal, rep, model)
    return {"current": current, "ml": rep, "mpc": mpc,
            "dynamics": {"tau_met_min": tm, "tau_carbon_min": tc,
                         "note": "Quality lags only; section 8 plant model carries the inventories"}}
