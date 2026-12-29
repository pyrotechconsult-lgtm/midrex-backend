"""Two-zone moving bed: a gas-rich annulus fed by the bustle and a cooler core.

Each zone is the implicit counter-current bed of bed.py on its share of the cross-section, with solids
descending at one speed. Bustle gas enters the annulus and moves inward over a penetration length, so the
core first sees the rising cooling gas and then annulus gas that has already reacted. Radial flow is
one-way, which keeps the two zones sequentially solvable while every element still closes over the shaft.
Mean fields are flow- and enthalpy-weighted, so balances written on them are exact.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import bed as bd
from . import thermo as th
from .geometry import Grid


def _mix_temperature(n, h, enthalpy, cp, guess):
    """Temperature at which composition n carries the enthalpy h, MJ. Newton with a numerical slope."""
    t = guess.copy()
    for _ in range(30):
        f = (n * enthalpy(t)).sum(-1) - h
        slope = ((n * enthalpy(t + 0.5)).sum(-1) - (n * enthalpy(t - 0.5)).sum(-1))
        d = f / np.where(np.abs(slope) < 1e-12, 1e-12, slope)
        t = np.clip(t - d, 200, 1900)
        if np.abs(d).max() < 1e-9:
            break
    return t


@dataclass
class ZonedState:
    ann: bd.BedState
    core: bd.BedState
    c: np.ndarray
    ts: np.ndarray
    g: np.ndarray
    tg: np.ndarray
    p: np.ndarray
    uw: np.ndarray
    iters: int = 0
    residual: float = 0.0


class ZonedBed:
    def __init__(self, grid: Grid, ks, frac: float):
        self.grid, self.ks, self.frac = grid, ks, frac
        a, c = 1 - frac, frac
        self.ga = replace(grid, volume=grid.volume * a, area=grid.area * a)
        self.gc = replace(grid, volume=grid.volume * c, area=grid.area * c, wall=np.full(grid.n, 1e-9))
        self.ann = bd.Bed(self.ga, ks)
        self.cor = bd.Bed(self.gc, ks, p_ext=np.full(grid.n, 2.0))

    # ---- boundaries ----------------------------------------------------------------------
    def divert(self, b: bd.Boundary) -> np.ndarray:
        """Fraction of the annulus gas leaving each cell that turns inward."""
        g, i, io = self.grid, self.grid.i_bustle, self.grid.i_offtake
        low = b.src[-1].sum()
        leak = 1 - b.withdraw[io]
        rise_c = low * (self.frac if leak >= 1 else min(leak * b.core_slip, 0.98 * self.frac))
        total = b.src[:-1].sum() + low * min(leak, 1.0)
        far, near = self.frac * b.core_gas, rise_c / total
        h = np.maximum(g.z_top[i] + g.dz[i] - g.z, 0.0)
        s = np.where(np.arange(g.n) <= i, far - (far - near) * np.exp(-h / (b.reach * g.diameter[0] / 2)), near)
        chi = np.zeros(g.n)
        chi[:i + 1] = np.maximum((s[:i + 1] - s[1:i + 2]) / (1 - s[1:i + 2]), 0.0)
        return chi

    def split(self, b: bd.Boundary, chi=None):
        """Annulus boundary and the core boundary without its cross-flow."""
        f, io = self.frac, self.grid.i_offtake
        chi = self.divert(b) if chi is None else chi
        leak = 1 - b.withdraw[io]
        src_a, src_c = b.src.copy(), np.zeros_like(b.src)
        src_a[-1], src_c[-1] = b.src[-1] * (1 - f), b.src[-1] * f
        wa, wc = chi.copy(), np.zeros(self.grid.n)
        if leak < 1:
            up_c = min(leak * b.core_slip, 0.98 * f)
            wc[io], wa[io] = 1 - up_c / f, 1 - max(leak - up_c, 0.002) / (1 - f)
        ba = replace(b, src=src_a, withdraw=wa, q_solid=b.q_solid * (1 - f))
        bc = replace(b, src=src_c, withdraw=wc, q_solid=b.q_solid * f)
        return ba, bc, chi

    def _feed_core(self, bc, chi, sa):
        """Add the inward annulus gas to the core sources; the bottom cell keeps its own gas."""
        t = bc.src_t.copy()
        i = chi > 0
        t[i] = sa.tg[i]
        return replace(bc, src=bc.src + sa.g * chi[:, None], src_t=t)

    # ---- state ---------------------------------------------------------------------------
    def join(self, sa: bd.BedState, sc: bd.BedState, chi, t_amb: float) -> ZonedState:
        f = self.frac
        c = sa.c * (1 - f) + sc.c * f
        hs = (sa.c * th.h_solid(sa.ts)).sum(-1) * (1 - f) + (sc.c * th.h_solid(sc.ts)).sum(-1) * f
        ts = _mix_temperature(c, hs, th.h_solid, None, sa.ts)
        ga = sa.g * (1 - chi)[:, None]
        g = ga + sc.g
        hg = (ga * th.h_gas(sa.tg)).sum(-1) + (sc.g * th.h_gas(sc.tg)).sum(-1)
        tg = _mix_temperature(g, hg, th.h_gas, None, sa.tg)
        loss = sa.uw * (sa.ts - t_amb)
        return ZonedState(sa, sc, c, ts, g, tg, sa.p, loss / np.maximum(ts - t_amb, 1.0), max(sa.iters, sc.iters), max(sa.residual, sc.residual))

    def guess(self, b):
        ba, bc, chi = self.split(b)
        sa = self.ann.guess(ba)
        return sa

    def steady(self, b: bd.Boundary, start: ZonedState | None = None, tol=1e-9):
        ba, bc, chi = self.split(b)
        sa, i1 = self.ann.steady(ba, replace(start.ann) if start else None, tol)
        self.cor.p_ext = sa.p
        bc = self._feed_core(bc, chi, sa)
        sc, i2 = self.cor.steady(bc, replace(start.core) if start else None, tol)
        info = {k: i1[k] + i2[k] for k in ("pseudo_steps", "newton_iterations", "rejected_steps")}
        info.update(outer_passes=max(i1["outer_passes"], i2["outer_passes"]), residual=max(i1["residual"], i2["residual"]),
                    coefficient_change=max(i1["coefficient_change"], i2["coefficient_change"]), converged=i1["converged"] and i2["converged"])
        return self.join(sa, sc, chi, b.t_amb), info

    def refresh(self, st: ZonedState, b, relax=1.0):
        ba, _, chi = self.split(b)
        sa = self.ann.refresh(replace(st.ann), ba, relax)
        self.cor.p_ext = sa.p
        return self.join(sa, self.cor.refresh(replace(st.core), b), chi, b.t_amb)

    # ---- balances ------------------------------------------------------------------------
    inventory = bd.Bed.inventory
    closure = bd.Bed.closure

    def flows(self, st: ZonedState, b: bd.Boundary) -> dict:
        ba, bc, chi = self.split(b)
        io, q = self.grid.i_offtake, b.q_solid
        off = st.ann.g[io] * ba.withdraw[io] + st.core.g[io] * bc.withdraw[io]
        off_h = float((st.ann.g[io] * ba.withdraw[io] * th.h_gas(st.ann.tg[io])).sum() + (st.core.g[io] * bc.withdraw[io] * th.h_gas(st.core.tg[io])).sum())
        out = st.c[-1] * q
        return {"feed": b.c_feed * q, "feed_h": float((b.c_feed * th.h_solid(b.t_feed)).sum() * q), "dri": out, "dri_h": float((out * th.h_solid(st.ts[-1])).sum()),
                "gas_in": b.src.sum(0), "gas_in_h": float((b.src * th.h_gas(b.src_t)).sum()), "top": st.g[0], "top_h": float((st.g[0] * th.h_gas(st.tg[0])).sum()),
                "off": off, "off_h": off_h, "wall_h": float((st.ann.uw * (st.ann.ts - b.t_amb)).sum() + (st.core.uw * (st.core.ts - b.t_amb)).sum())}

    def offtake_c(self, st: ZonedState, b) -> float:
        """Mixed temperature of the cooling gas leaving the shaft, K."""
        f = self.flows(st, b)
        if f["off"].sum() < 1e-6:
            return float(st.tg[self.grid.i_offtake])
        return float(_mix_temperature(f["off"][None], np.array([f["off_h"]]), th.h_gas, None, np.array([600.0]))[0])

    def pressure_drop_kpa(self, st: ZonedState, b, flows_from: ZonedState | None = None) -> float:
        ba, *_ = self.split(b)
        s = flows_from or st
        p, *_ = bd.pressure_profile(self.ga, ba, s.ann.g, s.ann.tg, st.p)
        return float(100 * (b.p_bustle - p[0]))

    # ---- time integration ----------------------------------------------------------------
    def advance(self, st: ZonedState, b, dt_h: float, min_dt=1 / 240):
        t, h, sub, rej = 0.0, dt_h, 0, 0
        worst = {"mass_kgh": 0.0, "energy_mjh": 0.0, "elements": {e: 0.0 for e in th.ELEMENTS}}
        ba, bc0, chi = self.split(b)
        while t < dt_h - 1e-12:
            h = min(h, dt_h - t)
            try:
                sa = self.ann.step(self.ann.refresh(replace(st.ann), ba), ba, h)
                self.cor.p_ext = sa.p
                bc = self._feed_core(bc0, chi, sa)
                new = self.join(sa, self.cor.step(self.cor.refresh(replace(st.core), bc), bc, h), chi, b.t_amb)
            except bd.SolveError:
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

    # ---- tangent model -------------------------------------------------------------------
    def linear_response(self, st: ZonedState, b, inputs: list, outputs, dt_h: float, steps: int):
        """Step responses with the annulus-to-core gas coupling carried through every step."""
        ba, bc0, chi = self.split(b)
        bc = self._feed_core(bc0, chi, st.ann)
        self.cor.p_ext = st.p
        A, C = self.ann.linearize(st.ann, ba, dt_h), self.cor.linearize(st.core, bc, dt_h)
        ra, rc = [], []
        for b2, size, *k in inputs:
            a2, c2, chi2 = self.split(b2)
            ra.append(self.ann.input_rhs(A, st.ann, a2, *k) / size)
            rc.append(self.cor.input_rhs(C, st.core, self._feed_core(c2, chi2, st.ann), *k) / size)
        ra, rc = np.array(ra), np.array(rc)
        da, dc = np.zeros_like(ra), np.zeros_like(rc)
        # sensitivity of the cross-flow enthalpy to annulus gas flow and temperature
        hg = th.h_gas(st.ann.tg)
        dhdt = (st.ann.g * (th.h_gas(st.ann.tg + 0.5) - th.h_gas(st.ann.tg - 0.5))).sum(-1)
        y0 = outputs(st, b)
        resp = np.zeros((steps, len(y0), len(inputs)))
        for s in range(steps):
            da = self.ann.tangent_step(A, da, ra)
            add = np.zeros_like(rc)
            dg = da[..., 9:15] * A["nr"]
            add[..., 9:15] = chi[:, None] * dg
            add[..., 15] = chi * ((dg * hg).sum(-1) + dhdt * da[..., 15] * 1000)
            dc = self.cor.tangent_step(C, dc, rc + add / C["scale"])
            for u, (b2, size, *_k) in enumerate(inputs):
                h = min(size, 0.02 / max(np.abs(da[u]).max(), np.abs(dc[u]).max(), 1e-12))
                z = self.join(self.ann.displaced(A, st.ann, h * da[u]), self.cor.displaced(C, st.core, h * dc[u]), chi + (self.divert(b2) - chi) * h / size, b.t_amb)
                resp[s, :, u] = (outputs(z, b2, h / size, b) - y0) / h
        return resp


def make(grid: Grid, ks, b: bd.Boundary):
    """Bed for this boundary: one column when the core share is zero."""
    return ZonedBed(grid, ks, b.core_frac) if b.core_frac > 1e-6 else bd.Bed(grid, ks)
