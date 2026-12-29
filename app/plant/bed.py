"""Implicit finite-volume solver for the countercurrent moving bed.

Unknowns per cell: 8 solid concentrations, solid temperature, 6 gas flows, gas temperature.
Solids are dynamic. Gas is quasi-steady: its holdup is thousandths of the solids inventory and it
crosses the bed in seconds; `gas_holdup_ratio` reports the size of what is neglected.
Each step solves gas and solid simultaneously by Newton iteration on a block-tridiagonal system,
so counter-current coupling, reaction heat and both enthalpy balances close to solver tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve_banded

from . import kinetics as kin
from . import refractory as rf
from . import thermo as th
from .geometry import Grid

NV, NS = 16, 9
KU = 2 * NV - 1
EPS = 1e-7
R_G = th.NU[:, :6]
R_S = th.NU[:, 6:]


class SolveError(RuntimeError):
    pass


@dataclass(frozen=True)
class Boundary:
    """Everything imposed on the bed during one step."""
    c_feed: np.ndarray        # kmol/m3 bed, 8 solids
    t_feed: float             # K
    q_solid: float            # m3 bed/h
    src: np.ndarray           # (N, 6) kmol/h injected gas
    src_t: np.ndarray         # (N,) K
    withdraw: np.ndarray      # (N,) fraction of the gas leaving a cell drawn to an outlet
    p_bustle: float           # bar abs
    red: float
    dp_m: float
    voidage: float
    layers: tuple             # per zone ((material, mm), ...)
    wear_mm: float
    h_inside: float
    t_amb: float              # K
    wind_ms: float
    emissivity: float
    layer: float = 1.0        # product-layer diffusion factor for pellet density
    core_frac: float = 0.0    # core share of the cross-section
    core_gas: float = 1.0     # core gas flux relative to the mean, far above the bustle
    reach: float = 1.0        # radial gas penetration length, in shaft radii
    core_slip: float = 0.7    # share of the rising cooling gas that takes the core


@dataclass
class BedState:
    c: np.ndarray             # (N, 8)
    ts: np.ndarray            # K
    g: np.ndarray             # (N, 6) kmol/h leaving each cell upward
    tg: np.ndarray
    p: np.ndarray             # bar abs
    uw: np.ndarray            # MJ/(h K) per cell wall conductance
    iters: int = 0
    residual: float = 0.0


def wall_conductance(grid: Grid, b: Boundary, ts: np.ndarray, detail=False):
    uw = np.zeros(grid.n)
    info = []
    for z in range(3):
        m = grid.zone == z
        w = rf.solve_wall(ts[m] - 273.15, grid.diameter[m] / 2, b.layers[z], b.wear_mm if z < 2 else 0.0,
                          b.h_inside, b.t_amb - 273.15, b.wind_ms, b.emissivity)
        uw[m] = w["u_w_m2k"] * grid.wall[m] * 3.6e-3
        info.append(w)
    return (uw, info) if detail else uw


def pressure_profile(grid: Grid, b: Boundary, g: np.ndarray, tg: np.ndarray, p: np.ndarray):
    """Ergun gradient per cell integrated both ways from the bustle elevation."""
    tot = np.maximum(g.sum(-1), 1e-9)
    y = np.maximum(g, 0) / tot[:, None]
    u = tot * kin.RBAR * tg / p / grid.area / 3600
    rho = p * 1e5 * (y @ th.MW_G) / 1000 / (8.314462618 * tg)
    mu = th.viscosity(y, tg)
    e, d = b.voidage, b.dp_m
    grad = 150 * mu * (1 - e) ** 2 * u / (e ** 3 * d ** 2) + 1.75 * rho * (1 - e) * u * u / (e ** 3 * d)
    dp = grad * grid.dz / 1e5
    pn = np.empty(grid.n)
    i = grid.i_bustle
    pn[i] = b.p_bustle - dp[i] / 2
    for j in range(i - 1, -1, -1):
        pn[j] = pn[j + 1] - (dp[j] + dp[j + 1]) / 2
    for j in range(i + 1, grid.n):
        pn[j] = pn[j - 1] + (dp[j] + dp[j - 1]) / 2
    return pn, grad, u, dp


class Bed:
    def __init__(self, grid: Grid, ks: kin.KineticSet, p_ext: np.ndarray | None = None):
        self.grid, self.ks, self.p_ext = grid, ks, p_ext        # p_ext: pressure imposed by a neighbouring zone

    # ---- cell functions ---------------------------------------------------------------
    def _cell(self, x, st: BedState, b: Boundary):
        """Local residual pieces for x (..., N, NV) in scaled variables."""
        g = self.grid
        c, ts = x[..., :8] * self.cr, x[..., 8] * 1000
        fg, tg = x[..., 9:15] * self.nr, x[..., 15] * 1000
        r, ha = kin.rates(c, ts, fg, tg, st.p, g.area, b.dp_m, b.voidage, b.red, self.ks, layer=b.layer)
        hs, hg_t, hg_s = th.h_solid(ts), th.h_gas(tg), th.h_gas(ts)
        dg = r @ R_G                                     # kmol/(m3 h) net gas production
        ds = r @ R_S
        # consumed gas leaves at gas temperature, formed gas joins at the surface temperature
        ex_g = (np.where(dg > 0, dg * hg_s, dg * hg_t)).sum(-1) - ha * (tg - ts)
        wall = st.uw * (ts - b.t_amb)
        us = (c * hs).sum(-1)                            # MJ/m3 bed
        hgas = (fg * hg_t).sum(-1)
        return c, us, fg, hgas, ds * g.volume[:, None], dg * g.volume[:, None], ex_g * g.volume, wall

    def _pieces(self, x, st, b, idt):
        c, us, fg, hg, ds, dg, ex, wall = self._cell(x, st, b)
        v, q = self.grid.volume, b.q_solid
        loc = np.empty(x.shape)
        loc[..., :8] = c * (v[:, None] * idt + q) - ds
        loc[..., 8] = us * (v * idt + q) + ex + wall
        loc[..., 9:15] = fg - dg
        loc[..., 15] = hg - ex
        out = np.empty(x.shape)
        out[..., :8] = c * q
        out[..., 8] = us * q
        out[..., 9:15] = fg
        out[..., 15] = hg
        return loc, out

    def _pack(self, st):
        return np.concatenate([st.c / self.cr, st.ts[:, None] / 1000, st.g / self.nr, st.tg[:, None] / 1000], 1)

    def _set_scale(self, b: Boundary):
        self.cr = float(2 * b.c_feed[0] + 3 * b.c_feed[1] + th.WUSTITE_Y * b.c_feed[2] + b.c_feed[3])
        self.nr = float(max(b.src.sum(), 1.0))
        q = b.q_solid
        self.scale = np.concatenate([np.full(8, self.cr * q), [self.cr * q * 60.0], np.full(6, self.nr), [self.nr * 20.0]])

    def step(self, st: BedState, b: Boundary, dt_h: float | None, tol=1e-9, max_iter=25, neg=1e-6) -> BedState:
        """One implicit Euler step; dt_h=None solves the steady equations."""
        n = self.grid.n
        self._set_scale(b)
        idt = 0.0 if dt_h is None else 1.0 / dt_h
        x = self._pack(st)
        const, keep = self._const(st, b, idt)
        eps = EPS
        norm = np.inf
        past = []
        for it in range(1, max_iter + 1):
            pert = np.broadcast_to(x, (NV + 1, n, NV)).copy()
            for k in range(NV):
                pert[k + 1, :, k] += eps
            loc, out = self._pieces(pert, st, b, idt)
            f = loc[0] - const
            f[1:, :9] -= out[0, :-1, :9]
            f[:-1, 9:] -= out[0, 1:, 9:] * keep[:-1, None]
            fs = f / self.scale
            norm = float(np.abs(fs).max())
            if not np.isfinite(norm):
                raise SolveError("non-finite residual")
            if norm < tol:
                break
            past.append(norm)
            if it > 6 and dt_h is not None and norm > 1e-5 and norm > 0.5 * past[-4]:
                raise SolveError(f"Newton stalled at {norm:.1e}")            # a shorter step is cheaper than more iterations
            ab = self._banded((loc[1:] - loc[0]) / eps, (out[1:] - out[0]) / eps, keep)
            dx = solve_banded((KU, KU), ab, -fs.ravel(), check_finite=False).reshape(n, NV)
            lim = np.full(NV, 0.35)
            lim[[8, 15]] = 0.12
            damp = min(1.0, float((lim / np.maximum(np.abs(dx).max(0), 1e-12)).min()))
            merit = float((fs * fs).sum())
            for _ in range(5):                       # backtracking keeps Newton from cycling at sharp fronts
                xn = x + damp * dx
                xn[:, [8, 15]] = np.clip(xn[:, [8, 15]], 0.25, 1.9)
                ft = self._residual(xn, st, b, idt, const, keep) / self.scale
                if norm < 1e-5 or (np.isfinite(ft).all() and float((ft * ft).sum()) < (1 - 0.2 * damp) * merit):
                    break
                damp *= 0.5
            x = xn
        else:
            if norm > 1e-6:
                raise SolveError(f"Newton residual {norm:.2e} after {max_iter} iterations")
        new = BedState(x[:, :8] * self.cr, x[:, 8] * 1000, x[:, 9:15] * self.nr, x[:, 15] * 1000,
                       st.p, st.uw, it, norm)
        low = min(new.c.min() / self.cr, new.g.min() / self.nr)
        if low < -neg:
            raise SolveError(f"negative inventory {low:.1e}; step rejected")
        return new

    def _banded(self, jl, jo, keep):
        """Scaled block-tridiagonal Jacobian in LAPACK band storage. jl, jo are (var, cell, eq)."""
        n = self.grid.n
        jl, jo = jl / self.scale, jo / self.scale
        ab = np.zeros((2 * KU + 1, n * NV))
        cols = np.arange(n) * NV
        for v in range(NV):
            for e in range(NV):
                ab[KU + e - v, cols + v] = jl[v, :, e]
                if e < NS:     # the next cell down receives this cell's solids
                    ab[KU + e + NV - v, cols[:-1] + v] = -jo[v, :-1, e]
                else:          # the cell above receives this cell's gas
                    ab[KU + e - NV - v, cols[1:] + v] = -jo[v, 1:, e] * keep[:-1]
        return ab

    def _const(self, st, b, idt):
        """Known terms: old inventory, injected gas and charged solids."""
        g, n = self.grid, self.grid.n
        const = np.zeros((n, NV))
        if idt:
            const[:, :8] = st.c * g.volume[:, None] * idt
            const[:, 8] = (st.c * th.h_solid(st.ts)).sum(-1) * g.volume * idt
        const[:, 9:15] += b.src
        const[:, 15] += (b.src * th.h_gas(b.src_t)).sum(-1)
        const[0, :8] += b.c_feed * b.q_solid
        const[0, 8] += float((b.c_feed * th.h_solid(b.t_feed)).sum() * b.q_solid)
        keep = np.ones(n)
        keep[:-1] = 1 - b.withdraw[1:]
        return const, keep

    def _residual(self, x, st, b, idt, const, keep):
        loc, out = self._pieces(x[None], st, b, idt)
        f = loc[0] - const
        f[1:, :9] -= out[0, :-1, :9]
        f[:-1, 9:] -= out[0, 1:, 9:] * keep[:-1, None]
        return f

    def linearize(self, st: BedState, b: Boundary, dt_h: float) -> dict:
        """Implicit-Euler tangent system at st, from the exact block Jacobian."""
        self._set_scale(b)
        x = self._pack(st)
        idt = 1 / dt_h
        pert = np.broadcast_to(x, (NV + 1, self.grid.n, NV)).copy()
        for k in range(NV):
            pert[k + 1, :, k] += EPS
        l1, o1 = self._pieces(pert, st, b, idt)
        l0, _ = self._pieces(pert, st, b, 0.0)
        const, keep = self._const(st, b, idt)
        return {"x": x, "idt": idt, "scale": self.scale.copy(), "cr": self.cr, "nr": self.nr,
                "ab": self._banded((l1[1:] - l1[0]) / EPS, (o1[1:] - o1[0]) / EPS, keep),
                "d": ((l1[1:] - l1[0]) - (l0[1:] - l0[0])) / EPS / self.scale,           # inventory Jacobian
                "f0": self._residual(x, st, b, idt, const, keep)}

    def input_rhs(self, sys: dict, st: BedState, b2: Boundary, ks2=None) -> np.ndarray:
        """Residual change for a new boundary and, for calibration, a new kinetic set."""
        self._set_scale_from(sys)
        own = self.ks
        self.ks = ks2 or own
        try:
            c2, k2 = self._const(st, b2, sys["idt"])
            return -(self._residual(sys["x"], st, b2, sys["idt"], c2, k2) - sys["f0"]) / sys["scale"]
        finally:
            self.ks = own

    def _set_scale_from(self, sys):
        self.cr, self.nr, self.scale = sys["cr"], sys["nr"], sys["scale"]

    def tangent_step(self, sys: dict, dx: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        nu, n = len(dx), self.grid.n
        r = rhs + np.einsum("vne,unv->une", sys["d"], dx)
        return solve_banded((KU, KU), sys["ab"], r.reshape(nu, -1).T, check_finite=False).T.reshape(nu, n, NV)

    def displaced(self, sys: dict, st: BedState, dx: np.ndarray) -> BedState:
        x = sys["x"] + dx
        return BedState(x[:, :8] * sys["cr"], x[:, 8] * 1000, x[:, 9:15] * sys["nr"], x[:, 15] * 1000, st.p, st.uw)

    def linear_response(self, st: BedState, b: Boundary, inputs: list, outputs, dt_h: float, steps: int):
        """Step responses of outputs(state, boundary) to boundary changes, from the exact Jacobian.

        inputs = [(perturbed_boundary, size[, kinetic_set]), ...]. Returns (steps, n_out, n_in) per unit input.
        """
        sys = self.linearize(st, b, dt_h)
        rhs = np.array([self.input_rhs(sys, st, q[0], q[2] if len(q) > 2 else None) / q[1] for q in inputs])
        dx, y0 = np.zeros_like(rhs), outputs(st, b)
        resp = np.zeros((steps, len(y0), len(inputs)))
        for s in range(steps):
            dx = self.tangent_step(sys, dx, rhs)
            for u, (b2, size, *_k) in enumerate(inputs):
                h = min(size, 0.02 / max(np.abs(dx[u]).max(), 1e-12))
                resp[s, :, u] = (outputs(self.displaced(sys, st, h * dx[u]), b2, h / size, b) - y0) / h
        return resp

    def refresh(self, st: BedState, b: Boundary, relax=1.0) -> BedState:
        """Update the lagged pressure field and wall conductance."""
        if self.p_ext is not None:
            st.p, st.uw = self.p_ext.copy(), np.full(self.grid.n, 1e-12)
            return st
        p, *_ = pressure_profile(self.grid, b, st.g, st.tg, st.p)
        if p.min() < 1.0:
            raise SolveError("bed pressure falls below 1 bar abs: flow is too high for this pressure and particle size")
        st.p = st.p + relax * (p - st.p)
        st.uw = wall_conductance(self.grid, b, st.ts)
        return st

    def guess(self, b: Boundary) -> BedState:
        g, n = self.grid, self.grid.n
        self._set_scale(b)
        f = np.clip(g.z / (g.z_top[g.i_bustle] + g.dz[g.i_bustle]), 0, 1)
        fe = self.cr
        c = np.zeros((n, 8))
        met = 0.9 * np.clip(f * 1.4 - 0.25, 0, 1)
        c[:, 3] = fe * met
        rem = 1 - met
        c[:, 0] = fe * rem * np.clip(1 - 4 * f, 0, 1) / 2
        c[:, 2] = fe * rem * np.clip(4 * f, 0, 1)
        c[:, 7] = b.c_feed[7]
        flow = np.zeros((n, 6))
        up = np.zeros(6)
        for j in range(n - 1, -1, -1):
            up = up + b.src[j]
            flow[j] = up
            up = up * (1 - b.withdraw[j])
        ts = np.clip(500 + 700 * np.sqrt(f), 400, 1150)
        cool = g.zone == 2
        if cool.any() and b.withdraw.max() > 0:
            zc = (g.z[cool] - g.z_top[cool][0]) / (g.z[-1] - g.z_top[cool][0])
            ts[cool] = 1100 - 750 * zc
        p = np.full(n, b.p_bustle)
        return BedState(c, ts, np.maximum(flow, 1e-3), ts.copy() + 5, p, np.full(n, 0.05))

    def steady(self, b: Boundary, start: BedState | None = None, tol=1e-9) -> tuple[BedState, dict]:
        """Pseudo-transient continuation, then full Newton on the steady equations.

        A cold start first settles with slow gas reactions, because fast reforming and shift in a
        hydrogen-free transition zone make the first gas solution too stiff for a rough guess.
        """
        if start is None:
            full = self.ks
            self.ks = replace(full, smr=0.05 * full.smr, wgs=0.05 * full.wgs)
            try:
                start, _ = self._march(b, None, 1e-7)
            except SolveError:
                start = None
            finally:
                self.ks = full
        return self._march(b, start, tol)

    def _march(self, b: Boundary, start: BedState | None, tol: float) -> tuple[BedState, dict]:
        st = start or self.guess(b)
        st = self.refresh(st, b, 1.0 if start else 0.5)
        dt, steps, total, rejected = (0.03 if start is None else 0.5), 0, 0, 0
        if start is not None:                        # near a known solution Newton usually needs no time marching
            try:
                near = self.step(replace(st), b, None, tol=1e-7, max_iter=14, neg=1e-4)
                st, total, dt = self.refresh(near, b), near.iters, 1e9
            except SolveError:
                rejected = 1
        while dt < 3e3 and steps < 200:
            steps += 1
            try:
                new = self.step(st, b, dt, tol=1e-6, max_iter=12, neg=2e-2)
                total += new.iters
                st = self.refresh(new, b)
                dt *= 2.2 if new.iters <= 5 else 1.5
            except SolveError:
                rejected += 1
                dt *= 0.35
                if dt < 1e-4:
                    raise
        for outer in range(25):
            before_p, before_u = st.p.copy(), st.uw.copy()
            st = self.step(st, b, None, tol=tol)
            total += st.iters
            st = self.refresh(st, b)
            chg = max(np.abs(st.p - before_p).max(), (np.abs(st.uw - before_u) / before_u).max())
            if chg < 1e-9:
                break
        # last solve on frozen coefficients so reported fields are mutually consistent
        st = self.step(st, b, None, tol=tol)
        return st, {"pseudo_steps": steps, "newton_iterations": total, "rejected_steps": rejected,
                    "outer_passes": outer + 1, "residual": st.residual, "coefficient_change": float(chg),
                    "converged": st.residual < 1e-6 and chg < 1e-6}

    # ---- balances -----------------------------------------------------------------------
    def inventory(self, st: BedState):
        n = (st.c * self.grid.volume[:, None]).sum(0)
        u = float(((st.c * th.h_solid(st.ts)).sum(-1) * self.grid.volume).sum())
        return n, u

    def flows(self, st: BedState, b: Boundary) -> dict:
        """Boundary streams for this state, kmol/h and MJ/h."""
        q = b.q_solid
        off = st.g * b.withdraw[:, None]
        hg = (st.g * th.h_gas(st.tg)).sum(-1)
        sol_out = st.c[-1] * q
        top = st.g[0] * (1 - b.withdraw[0])
        return {
            "feed": b.c_feed * q, "feed_h": float((b.c_feed * th.h_solid(b.t_feed)).sum() * q),
            "dri": sol_out, "dri_h": float((sol_out * th.h_solid(st.ts[-1])).sum()),
            "gas_in": b.src.sum(0), "gas_in_h": float((b.src * th.h_gas(b.src_t)).sum()),
            "top": top, "top_h": float(hg[0] * (1 - b.withdraw[0])),
            "off": off.sum(0), "off_h": float((hg * b.withdraw).sum()),
            "wall_h": float((st.uw * (st.ts - b.t_amb)).sum()),
        }

    def closure(self, old: BedState | None, st: BedState, b: Boundary, dt_h: float | None) -> dict:
        """in - out - accumulation for each element [kmol/h], total mass [kg/h] and energy [MJ/h]."""
        f = self.flows(st, b)
        acc_n, acc_u = np.zeros(8), 0.0
        if dt_h:
            n1, u1 = self.inventory(st)
            n0, u0 = self.inventory(old)
            acc_n, acc_u = (n1 - n0) / dt_h, (u1 - u0) / dt_h
        gin, gout = f["gas_in"], f["top"] + f["off"]
        el_in = th.A_G @ gin + th.A_S @ f["feed"]
        el_out = th.A_G @ gout + th.A_S @ f["dri"]
        el_acc = th.A_S @ acc_n
        m_in = float(gin @ th.MW_G + f["feed"] @ th.MW_S)
        m_out = float(gout @ th.MW_G + f["dri"] @ th.MW_S)
        m_acc = float(acc_n @ th.MW_S)
        e_in = f["feed_h"] + f["gas_in_h"]
        e_out = f["dri_h"] + f["top_h"] + f["off_h"] + f["wall_h"]
        return {
            "elements": {e: {"in": float(el_in[i]), "out": float(el_out[i]), "accumulation": float(el_acc[i]),
                             "residual": float(el_in[i] - el_out[i] - el_acc[i])} for i, e in enumerate(th.ELEMENTS)},
            "mass_kgh": {"in": m_in, "out": m_out, "accumulation": m_acc, "residual": m_in - m_out - m_acc},
            "energy_mjh": {"in": e_in, "out": e_out, "accumulation": acc_u, "residual": e_in - e_out - acc_u},
        }

    def offtake_c(self, st: BedState, b: Boundary) -> float:
        return float(st.tg[self.grid.i_offtake])

    def pressure_drop_kpa(self, st: BedState, b: Boundary, flows_from: BedState | None = None) -> float:
        s = flows_from or st
        p, *_ = pressure_profile(self.grid, b, s.g, s.tg, st.p)
        return float(100 * (b.p_bustle - p[0]))

    def advance(self, st: BedState, b: Boundary, dt_h: float, min_dt=1 / 240) -> tuple[BedState, dict]:
        """Advance dt_h with automatic step rejection. Accumulates closure over accepted sub-steps."""
        t, h, sub, rej = 0.0, dt_h, 0, 0
        worst = {"mass_kgh": 0.0, "energy_mjh": 0.0, "elements": {e: 0.0 for e in th.ELEMENTS}}
        while t < dt_h - 1e-12:
            h = min(h, dt_h - t)
            try:
                base = self.refresh(replace(st), b)
                new = self.step(base, b, h)
            except SolveError:
                rej += 1
                h /= 2
                if h < min_dt:
                    raise
                continue
            cl = self.closure(st, new, b, h)
            worst["mass_kgh"] = max(worst["mass_kgh"], abs(cl["mass_kgh"]["residual"]))
            worst["energy_mjh"] = max(worst["energy_mjh"], abs(cl["energy_mjh"]["residual"]))
            for e in th.ELEMENTS:
                worst["elements"][e] = max(worst["elements"][e], abs(cl["elements"][e]["residual"]))
            st, t, sub = new, t + h, sub + 1
        return st, {"substeps": sub, "rejected": rej, "worst": worst, "last": cl, "newton": st.iters}
