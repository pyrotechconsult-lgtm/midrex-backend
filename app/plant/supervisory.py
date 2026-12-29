"""Plant supervisory advisory layer: linear predictive control on the nonlinear bed model.

The controller predicts with step responses taken from the exact Jacobian of the bed at the
starting steady state. The process it is tested on is the full nonlinear simulator with an
unmeasured disturbance, sensor noise and saturation, so controller and process differ.
No result is written to equipment.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import nnls

from . import loop as lp
from . import thermo as th
from .model import PlantError, bed_limit_c, boundary, bustle_kmolh, get_tag, outputs, schedule, set_tag, solve_bed

DT_H, HORIZON = 0.25, 40
BLOCKS = (0, 1, 2, 4, 8, 16)
CV = ("met_bustle", "carbon_tr", "top_c", "dp_kpa", "bed_max_c")
CV_LABEL = {"met_bustle": "Metallization at bustle, %", "carbon_tr": "Carbon after transition, wt %", "top_c": "Top gas, degC",
            "dp_kpa": "Bed pressure drop, kPa", "bed_max_c": "Hottest solids, degC"}
MV = ("gas.temperature_c", "gas.flow_knm3h", "gas.ch4_pct", "burden.wet_tph")
MV_LABEL = {"gas.temperature_c": "Bustle temperature, degC", "gas.flow_knm3h": "Bustle flow, kNm3/h", "gas.ch4_pct": "Bustle CH4, %", "burden.wet_tph": "Ore charge, t/h"}
BACKOFF = np.array([4.0, 1.5, 3.0])       # margin kept from each upper limit for noise and mismatch
NOISE = np.array([0.08, 0.02, 1.5, 0.4, 1.5])


def solve_qp(h: np.ndarray, f: np.ndarray, g: np.ndarray, r: np.ndarray):
    """min 1/2 x'Hx + f'x s.t. Gx <= r, as a least-distance problem solved by NNLS. None if infeasible."""
    low = np.linalg.cholesky(h)
    x0 = -np.linalg.solve(low.T, np.linalg.solve(low, f))
    a = -np.linalg.solve(low, g.T).T
    b = -(r - g @ x0)
    if np.all(b <= 1e-9):
        return x0
    scale = np.maximum(np.linalg.norm(a, axis=1), 1e-12)
    a, b = a / scale[:, None], b / scale
    e = np.vstack([a.T, b[None, :]])
    t = np.zeros(len(e))
    t[-1] = 1.0
    u, _ = nnls(e, t, maxiter=20 * e.shape[1])
    res = e @ u - t
    if abs(res[-1]) < 1e-10:
        return None
    y = -res[:-1] / res[-1]
    return x0 + np.linalg.solve(low.T, y)


def step_model(case, bed, st, b):
    """(HORIZON, n_cv, n_mv) step responses per engineering unit."""
    sizes = {"gas.temperature_c": 5.0, "gas.flow_knm3h": 0.02 * case.gas.flow_knm3h, "gas.ch4_pct": 0.1, "burden.wet_tph": 0.02 * case.burden.wet_tph}
    inp = [(boundary(set_tag(case, m, get_tag(case, m) + sizes[m]), bed.grid), sizes[m]) for m in MV]

    def out(s, bb, frac=0.0, base=None):
        o = outputs(bed, s, bb if base is None else base)
        # pressure responds algebraically: evaluate it for the perturbed flow
        o["dp_kpa"] = bed.pressure_drop_kpa(st, b, s)
        return np.array([o[k] for k in CV])
    return bed.linear_response(st, b, inp, out, DT_H, HORIZON)


class Controller:
    def __init__(self, s: np.ndarray, u0: np.ndarray, targets, slew, lo, hi, u_ref, y0, bed_max):
        self.s, self.u, self.slew, self.lo, self.hi, self.uref = s, u0.copy(), slew, lo, hi, u_ref
        self.t, self.nu, self.ny = targets, len(u0), len(y0)
        self.pred = np.tile(y0, (HORIZON + 1, 1))          # predicted path from past moves, index 0 = now
        self.bed_max = bed_max
        self.scale_y = np.array([0.5, 0.12])
        self.limits = np.array([targets.top_c_max, targets.dp_kpa_max, min(targets.bed_c_max, bed_max)]) - BACKOFF
        nb = len(BLOCKS)
        self.nz = nb * self.nu + 4
        g = np.zeros((HORIZON, self.ny, nb * self.nu))
        for k in range(HORIZON):
            for j, start in enumerate(BLOCKS):
                if k >= start:
                    g[k, :, j * self.nu:(j + 1) * self.nu] = s[k - start]
        self.g = g
        # constant constraint rows
        n = nb * self.nu
        rows = [np.hstack([np.eye(n), np.zeros((n, 4))]), np.hstack([-np.eye(n), np.zeros((n, 4))])]
        cum = np.kron(np.tril(np.ones((nb, nb))), np.eye(self.nu))
        rows += [np.hstack([cum, np.zeros((n, 4))]), np.hstack([-cum, np.zeros((n, 4))])]
        self.cum = cum
        self.rows_in = np.vstack(rows)
        self.hold_no = np.arange(3, HORIZON, 3)
        rows = []
        for c in range(3):
            for k in self.hold_no:
                r = np.zeros(self.nz)
                r[:n] = g[k, 2 + c]
                r[n + c] = -1
                rows.append(r)
        for k in self.hold_no:                               # soft lower limit on metallization
            r = np.zeros(self.nz)
            r[:n] = -g[k, 0]
            r[n + 3] = -1
            rows.append(r)
        self.rows_out = np.array(rows)
        self.rows_sl = np.hstack([np.zeros((4, n)), -np.eye(4)])

    def move(self, y_meas: np.ndarray, bias_gain: float = 0.6, state: dict | None = None):
        state = state if state is not None else {}
        d = y_meas - self.pred[0]
        self.d = getattr(self, "d", np.zeros(self.ny)) * (1 - bias_gain) + d * bias_gain
        free = self.pred[1:] + self.d
        n = len(BLOCKS) * self.nu
        h, f = np.zeros((self.nz, self.nz)), np.zeros(self.nz)
        for c, target in enumerate((self.t.met_pct, self.t.carbon_pct)):
            w = 1 / self.scale_y[c] ** 2 / HORIZON
            a = self.g[:, c, :]
            h[:n, :n] += w * a.T @ a
            f[:n] += w * a.T @ (free[:, c] - target)
        # movement, throughput reference and energy preference
        mv = np.tile(1 / self.slew ** 2, len(BLOCKS)) * 0.02
        h[:n, :n] += np.diag(mv)
        dev = self.u - self.uref
        for j in range(len(BLOCKS)):
            a = self.cum[j * self.nu + 3]
            w = 0.6 / (0.03 * self.uref[3]) ** 2 / len(BLOCKS)
            h[:n, :n] += w * np.outer(a, a)
            f[:n] += w * a * dev[3]
            a = self.cum[j * self.nu + 1]
            f[:n] += 0.08 * self.t.economy / (0.05 * self.uref[1]) / len(BLOCKS) * a
        h[n:, n:] = np.diag([2e2 / 10 ** 2, 2e2 / 3 ** 2, 2e2 / 5 ** 2, 2e2 / 0.5 ** 2])
        r_in = np.concatenate([np.tile(self.slew, len(BLOCKS))] * 2 + [np.tile(self.hi - self.u, len(BLOCKS)), np.tile(self.u - self.lo, len(BLOCKS))])
        r_out = np.concatenate([self.limits[c] - free[self.hold_no, 2 + c] for c in range(3)] + [free[self.hold_no, 0] - 92.5])
        gmat = np.vstack([self.rows_in, self.rows_out, self.rows_sl])
        rhs = np.concatenate([r_in, r_out, np.zeros(4)])
        z = solve_qp(h, f, gmat, np.concatenate([np.maximum(r_in, 0), r_out, np.zeros(4)]))
        if z is None or not np.all(np.isfinite(z)):
            state["status"] = "infeasible"
            return None
        du = np.clip(z[:self.nu], -self.slew, self.slew)
        du = np.clip(self.u + du, self.lo, self.hi) - self.u
        state.update(status="ok", slack=z[n:].tolist(), active=int(np.sum(gmat @ z > rhs - 1e-6)))
        self.plan = free + np.einsum("kyz,z->ky", self.g, z[:n])
        self.plan_u = self.u + (self.cum @ z[:n]).reshape(len(BLOCKS), self.nu)
        # shift the prediction one interval with the applied move
        self.pred[1:] += self.s @ du
        self.pred[:-1] = self.pred[1:]
        self.u = self.u + du
        return du


def _log(rows, t, o, case, b):
    rows["t_h"].append(t)
    for k in ("met_bustle", "met_exit", "carbon_tr", "carbon", "top_c", "dp_kpa", "bed_max_c", "dri_tph", "dri_c"):
        rows[k].append(o[k])
    for m in MV:
        rows[m].append(get_tag(case, m))
    rows["reducibility"].append(case.burden.reducibility)
    heat = float((b.src[:, :] * (th.h_gas(b.src_t) - th.h_gas(th.T0))).sum()) / 1000
    fuel = float((bustle_kmolh(case) - o["top"]) @ lp.LHV) / 1000
    rows["heat_gjt"].append(heat / o["dri_tph"])
    rows["reductant_gjt"].append(fuel / o["dri_tph"])


def _fresh():
    return {k: [] for k in ("t_h", "met_bustle", "met_exit", "carbon_tr", "carbon", "top_c", "dp_kpa", "bed_max_c", "dri_tph", "dri_c", *MV, "reducibility", "heat_gjt", "reductant_gjt")}


def run(req) -> dict:
    t0 = time.perf_counter()
    case = req.case
    reasons = []
    if req.data_quality != "good":
        reasons.append(f"Input quality is {req.data_quality}; no recommendation is issued")
    bed, b, st, _ = solve_bed(case)
    o = outputs(bed, st, b)
    t = req.targets
    bed_cap = min(t.bed_c_max, bed_limit_c(case))
    if o["dp_kpa"] > t.dp_kpa_max:
        reasons.append(f"Current pressure drop {o['dp_kpa']:.0f} kPa already exceeds {t.dp_kpa_max:.0f} kPa")
    if o["bed_max_c"] > bed_cap:
        reasons.append(f"Hottest solids {o['bed_max_c']:.0f} degC already exceed the {bed_cap:.0f} degC clustering screen")
    s = step_model(case, bed, st, b)
    u0 = np.array([get_tag(case, m) for m in MV])
    slew = np.array([6.0, 0.015 * u0[1], 0.12, 0.012 * u0[3]])
    lo = np.array([max(840.0, u0[0] - 60), 0.85 * u0[1], max(0.5, u0[2] - 2.5), 0.90 * u0[3]])
    hi = np.array([min(1000.0, u0[0] + 60), 1.15 * u0[1], min(11.5, u0[2] + 2.5), 1.05 * u0[3]])
    y0 = np.array([o[k] for k in CV])
    base = {"status": "blocked" if reasons else "ok", "reasons": reasons, "cv": CV, "cv_label": CV_LABEL, "mv": MV, "mv_label": MV_LABEL,
            "dt_h": DT_H, "horizon_h": DT_H * HORIZON, "slew": dict(zip(MV, slew.tolist())), "bounds": {m: [float(l), float(h)] for m, l, h in zip(MV, lo, hi)},
            "targets": t.model_dump(), "step_response": {"t_h": [(k + 1) * DT_H for k in range(HORIZON)],
                                                         "gain": {c: {m: (s[:, i, j] * slew[j]).tolist() for j, m in enumerate(MV)} for i, c in enumerate(CV)},
                                                         "per": "one slew step of the input"},
            "disturbances": [e.model_dump() for e in req.disturbances],
            "note": "Controller predicts with a linear model; the process is the nonlinear bed with noise. Synthetic screens, advisory only"}
    if reasons:
        return {**base, "first": None, "plan": None, "closed_loop": None, "hold": None, "wall_ms": 1000 * (time.perf_counter() - t0)}
    ctl = Controller(s, u0, t, slew, lo, hi, u0.copy(), y0, bed_cap)
    rng = np.random.default_rng(req.noise_seed)
    steps = int(round(req.duration_h / DT_H))
    noise = rng.normal(0, 1, (steps, len(CV))) * NOISE
    if any(e.tag in MV for e in req.disturbances):
        raise PlantError("disturbances", "A disturbance uses a tag that the controller manipulates", "Choose an ore, gas-quality or ambient tag")
    logs, first, plan, qp_ms, fails = {}, None, None, [], 0
    for name in ("mpc", "hold"):
        rows, sx = _fresh(), st
        cur = case
        _log(rows, 0.0, o, cur, b)
        for k in range(steps):
            tm = (k + 1) * DT_H
            cur = schedule(case, req.disturbances, tm)
            if name == "mpc":
                q0 = time.perf_counter()
                info: dict = {}
                yn = np.array([outputs(bed, sx, b_prev)[c] for c in CV]) if k else y0
                du = ctl.move(yn + noise[k], state=info)
                qp_ms.append(1000 * (time.perf_counter() - q0))
                if du is None:
                    fails += 1
                if k == 0 and du is not None:
                    first = {m: {"now": float(u0[i]), "move": float(du[i]), "next": float(ctl.u[i])} for i, m in enumerate(MV)}
                    plan = {"t_h": base["step_response"]["t_h"], "cv": {c: ctl.plan[:, i].tolist() for i, c in enumerate(CV)},
                            "mv_t_h": [x * DT_H for x in BLOCKS], "mv": {m: ctl.plan_u[:, i].tolist() for i, m in enumerate(MV)}}
                for i, m in enumerate(MV):
                    cur = set_tag(cur, m, float(ctl.u[i]))
            b_prev = boundary(cur, bed.grid)
            sx, _ = bed.advance(sx, b_prev, DT_H)
            _log(rows, tm, outputs(bed, sx, b_prev), cur, b_prev)
        logs[name] = rows
    met = {}
    for name, rows in logs.items():
        m, c = np.array(rows["met_bustle"][1:]), np.array(rows["carbon_tr"][1:])
        met[name] = {"iae_met_pp_h": float(np.abs(m - t.met_pct).sum() * DT_H), "iae_carbon_h": float(np.abs(c - t.carbon_pct).sum() * DT_H),
                     "final_met_error_pp": float(m[-1] - t.met_pct), "final_carbon_error_pp": float(c[-1] - t.carbon_pct),
                     "min_met_pct": float(m.min()), "hours_over_bed_limit": float((np.array(rows["bed_max_c"]) > bed_cap + 0.5).sum() * DT_H),
                     "hours_over_dp_limit": float((np.array(rows["dp_kpa"]) > t.dp_kpa_max + 0.3).sum() * DT_H),
                     "mean_dri_tph": float(np.mean(rows["dri_tph"][1:])), "mean_heat_gjt": float(np.mean(rows["heat_gjt"][1:])),
                     "mean_reductant_gjt": float(np.mean(rows["reductant_gjt"][1:]))}
    return {**base, "first": first, "plan": plan, "closed_loop": logs["mpc"], "hold": logs["hold"], "scores": met, "bed_cap_c": bed_cap,
            "solver": {"qp_ms_mean": float(np.mean(qp_ms)), "qp_ms_max": float(np.max(qp_ms)), "infeasible_steps": fails, "steps": steps},
            "wall_ms": 1000 * (time.perf_counter() - t0)}



