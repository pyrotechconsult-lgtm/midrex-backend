"""Data reconciliation and delayed-measurement state estimation, both on simulated instruments."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm

from .. import shaft
from ..schema import Feed, Gas
from . import thermo as th
from .model import solve_bed

NM3 = 22.414
VAR = [f"Bustle {s}" for s in th.GAS] + [f"Top {s}" for s in th.GAS] + ["Ore oxygen removed", "Carbon to DRI", "Charge moisture", "Net side gas H2", "Net side gas C"]


def reconcile(case, seed: int, gross_tag: str | None, gross_pct: float) -> dict:
    """Weighted least squares with H, C, O, N balances around the reduction zone and offtake.

    Measurements are simulated from the converged bed with analyser noise and one optional gross error.
    """
    bed, b, st, _ = solve_bed(case)
    f = bed.flows(st, b)
    i = bed.grid.i_bustle
    top, bus = f["top"], b.src[i]
    side = f["gas_in"] - bus - f["off"]
    el = th.A_G @ side
    o_rem = float((f["feed"] - f["dri"]) @ np.array([3, 4, 1, 0, 0, 0, 0, 0]))
    c_dri = float(f["dri"][4] + f["dri"][5])
    # lump side streams (cooling-gas slip, transition gas) as H2 and C atoms, with their O and N known
    truth = np.concatenate([bus, top, [o_rem, c_dri, f["feed"][6], el[2] / 2, el[3]]])
    a = np.zeros((4, len(truth)))
    for r, e in enumerate(("H", "C", "O", "N")):
        k = th.ELEMENTS.index(e)
        a[r, :6], a[r, 6:12] = th.A_G[k], -th.A_G[k]
    a[0, 14], a[0, 15] = 2, 2
    a[1, 13], a[1, 16] = -1, 1
    a[2, 12], a[2, 14] = 1, 1
    rhs = -np.array([0, 0, el[1], el[4]])
    rel = np.array([1.5, 1.5, 6, 5, 4, 8, 1.8, 1.8, 3, 2.5, 5, 8, 1.2, 4, 10, 8, 10]) / 100
    sig = np.maximum(np.abs(truth) * rel, 2.0)
    rng = np.random.default_rng(seed)
    y = truth + rng.normal(0, sig)
    if gross_tag:
        j = VAR.index(gross_tag)
        y[j] += truth[j] * gross_pct / 100

    def wls(meas, s):
        v = np.diag(s ** 2)
        r = a @ meas - rhs
        m = np.linalg.inv(a @ v @ a.T)
        adj = v @ a.T @ m @ r
        cov = v @ a.T @ m @ a @ v
        return meas - adj, adj, float(r @ m @ r), np.abs(adj) / np.sqrt(np.maximum(np.diag(cov), 1e-12)), r

    x, adj, stat, z, r0 = wls(y, sig)
    crit = float(chi2.ppf(0.95, 4))
    zc = float(norm.ppf(1 - (1 - 0.95 ** (1 / len(y))) / 2))
    suspect, xs, stat2 = None, None, None
    if stat > crit:
        group = np.where(z > z.max() - 1e-3)[0]          # same balance signature: cannot be told apart
        s2 = sig.copy()
        s2[group] = 1e3 * sig[group]
        xs, _, stat2, _, _ = wls(y, s2)
        suspect = [VAR[j] for j in group]
    fin = xs if xs is not None else x
    return {"variables": [{"name": n, "true": float(t), "measured": float(m), "sigma": float(q), "reconciled": float(v), "adjustment_sigma": float((v - m) / q), "test_z": float(k)}
                          for n, t, m, q, v, k in zip(VAR, truth, y, sig, fin, z)], "unit": "kmol/h",
            "balance_before_kmolh": dict(zip("HCON", r0.tolist())), "balance_after_kmolh": dict(zip("HCON", (a @ fin - rhs).tolist())),
            "global_test": {"statistic": stat, "critical_95": crit, "passed": stat <= crit, "after_removal": stat2}, "z_critical": zc, "suspect": suspect,
            "negative_streams": [VAR[k] for k in np.where(fin[:15] < 0)[0]],
            "rms_error_sigma": {"measured": float(np.sqrt((((y - truth) / sig) ** 2).mean())), "reconciled": float(np.sqrt((((fin - truth) / sig) ** 2).mean()))},
            "note": "Simulated instruments. Streams listed together share one balance signature; the balances alone cannot say which instrument failed"}


def estimate(hours: float, lab_delay_min: float, lab_every_min: float, drift: float, seed: int, freeze_from_h: float | None) -> dict:
    """Extended Kalman filter on [metallization, carbon, reducibility] with delayed laboratory results.

    A lab value updates the state at its sample time; later steps are replayed. Displayed estimates
    are the ones available in real time, so no future result leaks into an earlier decision.
    """
    dt = 15.0
    n = int(hours * 60 / dt)
    rng = np.random.default_rng(seed)
    gas, base = Gas(), Feed()
    inlet = shaft.inlet_gas_kmolh(gas.flow_knm3h, gas.h2_co, gas.ch4_pct, gas.h2o_pct, gas.co2_pct, gas.n2_pct)
    fb = shaft.feed_basis(base)
    tau = np.array([75.0, 50.25])

    def f(x):
        feed = base.model_copy(update={"reducibility": float(x[2])})
        ss = shaft.steady_quality(feed, fb, inlet, gas.temperature_c, gas.h2_co)
        k = 1 - np.exp(-dt / tau)
        return np.array([x[0] + (float(ss["met_ss_pct"]) - x[0]) * k[0], x[1] + (float(ss["carbon_ss_pct"]) - x[1]) * k[1], x[2]])

    def jac(x):
        j, f0 = np.zeros((3, 3)), f(x)
        for i, e in enumerate((1e-3, 1e-4, 1e-5)):
            d = np.zeros(3)
            d[i] = e
            j[:, i] = (f(x + d) - f0) / e
        return j

    q = np.diag([0.03 ** 2, 0.008 ** 2, 0.006 ** 2])
    r_lab, r_soft = np.diag([0.18 ** 2, 0.04 ** 2]), np.array([[0.45 ** 2]])
    h_lab, h_soft = np.eye(3)[:2], np.eye(3)[:1]
    x_true = np.array([94.26, 2.14, 1.0])
    truth = [x_true]
    for k in range(n):
        red = 1.0 + drift * np.clip((k * dt / 60 - 0.25 * hours) / (0.25 * hours), 0, 1)
        nx = f(np.array([x_true[0], x_true[1], red]))
        x_true = nx + np.array([rng.normal(0, 0.03), rng.normal(0, 0.008), 0])
        truth.append(x_true)
    truth = np.array(truth)
    soft = truth[:, 0] + rng.normal(0, 0.45, n + 1)
    if freeze_from_h is not None:
        kf = int(freeze_from_h * 60 / dt)
        soft[kf:] = soft[min(kf, n)]
    every, delay = max(1, int(round(lab_every_min / dt))), int(round(lab_delay_min / dt))
    labs = {k: truth[k, :2] + rng.normal(0, [0.18, 0.04]) for k in range(every, n + 1, every)}

    def upd(x, p, z, h, r):
        s = h @ p @ h.T + r
        kg = p @ h.T @ np.linalg.inv(s)
        v = z - h @ x
        ikh = np.eye(3) - kg @ h
        return x + kg @ v, ikh @ p @ ikh.T + kg @ r @ kg.T, v, s

    hist = [(np.array([93.0, 2.0, 1.0]), np.diag([1.0, 0.04, 0.0036]))]
    shown = [(hist[0][0].copy(), hist[0][1].copy())]
    innov, age, flags = [], [None], ["ok"]
    known: dict = {}

    def usable(k):
        return not (k >= 4 and np.ptp(soft[k - 3:k + 1]) < 1e-9)         # frozen-signal check

    def forward(k0, k1):
        for k in range(k0, k1):
            x, p = hist[k]
            jm = jac(x)
            x1, p1 = f(x), jm @ p @ jm.T + q
            if usable(k + 1):
                x1, p1, _, _ = upd(x1, p1, np.array([soft[k + 1]]), h_soft, r_soft)
            if k + 1 in known:
                x1, p1, _, _ = upd(x1, p1, known[k + 1], h_lab, r_lab)
            x1[2] = np.clip(x1[2], 0.7, 1.3)
            if len(hist) > k + 1:
                hist[k + 1] = (x1, p1)
            else:
                hist.append((x1, p1))

    for k in range(1, n + 1):
        forward(k - 1, k)
        ks = k - delay
        if ks in labs and ks > 0:
            xb, pb = hist[ks]
            v = labs[ks] - xb[:2]
            sd = np.sqrt(np.diag(pb)[:2] + np.diag(r_lab))
            innov.append({"sample_h": ks * dt / 60, "published_h": k * dt / 60, "met_pp": float(v[0]), "carbon_pp": float(v[1]), "met_z": float(v[0] / sd[0]), "carbon_z": float(v[1] / sd[1])})
            known[ks] = labs[ks]
            forward(ks - 1, k)
        shown.append((hist[k][0].copy(), hist[k][1].copy()))
        last = max(known, default=None)
        age.append(None if last is None else (k - last) * dt)
        flags.append("ok" if usable(k) else "soft sensor frozen")
    xs = np.array([a for a, _ in shown])
    sd = np.sqrt(np.array([np.diag(p) for _, p in shown]))
    red_true = truth[:, 2]
    warm = slice(min(16, n // 3), None)
    cov = [float((np.abs(xs[warm, i] - truth[warm, i]) <= 1.96 * sd[warm, i]).mean() * 100) for i in range(3)]
    j = jac(np.array([94.26, 2.14, 1.0]))
    obs = np.vstack([h_lab, h_lab @ j, h_lab @ j @ j])
    sv = np.linalg.svd(obs, compute_uv=False)
    persist = [np.nan] * (n + 1)
    lastv = np.nan
    for k in range(n + 1):
        if k - delay in labs:
            lastv = labs[k - delay][0]
        persist[k] = lastv
    persist = np.array(persist)
    ok = ~np.isnan(persist)
    return {"t_h": (np.arange(n + 1) * dt / 60).tolist(), "true": {"met_pct": truth[:, 0].tolist(), "carbon_pct": truth[:, 1].tolist(), "reducibility": red_true.tolist()},
            "estimate": {k: xs[:, i].tolist() for i, k in enumerate(("met_pct", "carbon_pct", "reducibility"))},
            "sigma": {k: sd[:, i].tolist() for i, k in enumerate(("met_pct", "carbon_pct", "reducibility"))},
            "soft_sensor_met_pct": soft.tolist(), "labs": [{"sample_h": k * dt / 60, "published_h": (k + delay) * dt / 60, "met_pct": float(v[0]), "carbon_pct": float(v[1])} for k, v in labs.items()],
            "innovations": innov, "lab_age_min": age, "flags": flags,
            "metrics": {"met_mae_pp": float(np.abs(xs[warm, 0] - truth[warm, 0]).mean()), "last_lab_mae_pp": float(np.abs(persist[ok] - truth[ok, 0]).mean()) if ok.any() else None,
                        "coverage_95_pct": dict(zip(("met_pct", "carbon_pct", "reducibility"), cov)), "observability_rank": int((sv > 1e-6 * sv[0]).sum()), "observability_condition": float(sv[0] / sv[-1])},
            "settings": {"process_noise": np.diag(q).tolist(), "lab_noise_var": np.diag(r_lab).tolist(), "soft_noise_var": 0.45 ** 2, "initial_var": [1.0, 0.04, 0.0036]},
            "note": "Simulated truth and instruments on the benchmark quality model; demonstrates the estimator, not plant accuracy"}
