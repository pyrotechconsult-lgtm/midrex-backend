"""Plant-facing studies: calibrate to operating periods, replay a plant log, optimise set-points.

All three run on data that the user supplies. Nothing here reads from or writes to plant equipment.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import nnls

from . import bed as bd
from . import geometry as geo
from . import loop as lp
from . import model as m
from . import thermo as th
from .model import PlantError, get_tag, set_tag
from .supervisory import solve_qp

# measured quantity: (label, unit, default one-sigma uncertainty)
MEASURED = {
    "met_pct": ("Metallization", "%", 0.40), "carbon_pct": ("Carbon", "wt %", 0.08), "top_c": ("Top gas temperature", "degC", 8.0),
    "dp_kpa": ("Bed pressure drop", "kPa", 3.0), "dri_tph": ("DRI rate", "t/h", 3.0), "top_CO2_dry": ("Top gas CO2", "% dry", 0.5),
    "top_CO_dry": ("Top gas CO", "% dry", 0.5), "top_H2_dry": ("Top gas H2", "% dry", 0.6), "top_CH4_dry": ("Top gas CH4", "% dry", 0.3)}

# calibration parameter: (label, prior sd, kind) - "ln" acts on the logarithm of a factor, "add" on the value itself
PARAMS = {
    "reduction": ("Reduction rate, H2 and CO together", 0.45, "ln"), "layer": ("Product-layer diffusion", 0.40, "ln"), "residue": ("Hard-to-reduce iron share", 0.40, "ln"),
    "carburizing": ("CH4 cracking on iron", 0.60, "ln"), "reforming": ("Reforming on iron", 0.80, "ln"), "core_area_pct": ("Core share of section, %", 5.0, "add"),
    "voidage": ("Bed voidage", 0.02, "add"), "top_offset": ("Top gas model offset, K", 40.0, "add")}
STEP = {"ln": 0.02, "add": None}


def measured_vector(bed, st, b) -> np.ndarray:
    o = m.outputs(bed, st, b)
    t = o["top"]
    dry = 100 * t / (t.sum() - t[2])
    return np.array([o["met_exit"], o["carbon"], o["top_c"], bed.pressure_drop_kpa(st, b), o["dri_tph"], dry[3], dry[1], dry[0], dry[4]])


def apply(case, x: dict):
    """Case with calibration parameters applied on top of its present site factors."""
    c = case.model_copy(deep=True)
    f = c.site
    clip = lambda n, v: float(np.clip(v, *_range(type(f), n)))
    for n, v in x.items():
        if n == "reduction":
            f.hydrogen, f.monoxide = clip("hydrogen", f.hydrogen * np.exp(v)), clip("monoxide", f.monoxide * np.exp(v))
        elif n in ("layer", "residue", "carburizing", "reforming"):
            setattr(f, n, clip(n, getattr(f, n) * np.exp(v)))
        elif n in ("core_area_pct", "voidage"):
            setattr(c.design, n, float(np.clip(getattr(c.design, n) + v, *_range(type(c.design), n))))
    return c


def _range(cls, n):
    f = {type(q).__name__: q for q in cls.model_fields[n].metadata}
    return f["Ge"].ge, f["Le"].le


def period_case(base, inputs: dict):
    c = base
    for k, v in inputs.items():
        c = set_tag(c, k, v)
    return c


def calibrate(req) -> dict:
    """Bounded-prior Gauss-Newton fit over steady periods, with exact tangent sensitivities."""
    names = list(req.parameters)
    keys = list(MEASURED)
    fit = [i for i, p in enumerate(req.periods) if p.use == "fit"]
    chk = [i for i, p in enumerate(req.periods) if p.use == "check"]
    n_obs = sum(len(req.periods[i].measured) for i in fit)
    if n_obs < len(names):
        raise PlantError("periods", f"{n_obs} fitted measurements cannot support {len(names)} parameters", "Add periods or free fewer parameters")
    sd = np.array([PARAMS[n][1] for n in names])
    sig = np.array([req.sigma.get(k, MEASURED[k][2]) for k in keys])
    states: dict = {}

    def evaluate(i, x, grad):
        c = period_case(apply(req.case, dict(zip(names, x))), req.periods[i].inputs)
        bed, b, st, _ = m.solve_bed(c, states.get(i))
        states[i] = st
        y = measured_vector(bed, st, b)
        off = dict(zip(names, x)).get("top_offset", 0.0)
        y[2] += off
        if not grad:
            return y, None
        inp, cols, jac = [], [], np.zeros((len(keys), len(names)))
        for j, n in enumerate(names):
            if n == "top_offset":
                jac[2, j] = 1
                continue
            h = 0.02 if PARAMS[n][2] == "ln" else 0.02 * PARAMS[n][1]
            x2 = np.array(x, float)
            x2[j] += h
            c2 = period_case(apply(req.case, dict(zip(names, x2))), req.periods[i].inputs)
            if n in ("core_area_pct", "voidage"):          # these move the grid shares or the pressure field: solve again
                b2, bb, s2, _ = m.solve_bed(c2, None if n == "core_area_pct" else st)
                jac[:, j] = (measured_vector(b2, s2, bb) - (y - np.eye(len(keys))[2] * off)) / h
            else:
                inp.append((m.boundary(c2, bed.grid), h, m.kinetics_of(c2)))
                cols.append(j)
        if inp:
            jac[:, cols] = bed.linear_response(st, b, inp, lambda s, bb, frac=0.0, base=None: measured_vector(bed, s, b), 1e5, 1)[0]
        return y, jac

    def system(x, grad=True):
        r, a = [], []
        for i in fit:
            y, jac = evaluate(i, x, grad)
            for k, v in req.periods[i].measured.items():
                q = keys.index(k)
                r.append((y[q] - v) / sig[q])
                if grad:
                    a.append(jac[q] / sig[q])
        return np.array(r), np.array(a)

    x = np.zeros(len(names))
    first = {i: evaluate(i, x, False)[0] for i in fit + chk}
    lam, hist = 1e-3, []
    r, a = system(x)
    cost = float(r @ r + ((x / sd) ** 2).sum())
    for it in range(req.max_iter):
        h = a.T @ a + np.diag(1 / sd ** 2)
        g = a.T @ r + x / sd ** 2
        ok = False
        for _ in range(5):
            dx = -np.linalg.solve(h + lam * np.diag(np.diag(h)), g)
            dx = np.clip(dx, -1.2 * sd, 1.2 * sd)
            try:
                rn, _ = system(x + dx, False)
                cn = float(rn @ rn + (((x + dx) / sd) ** 2).sum())
            except PlantError:
                cn = np.inf
            if cn < cost:
                ok = True
                break
            lam = max(lam, 1e-3) * 8
        if not ok:
            break
        drop, x, lam = cost - cn, x + dx, lam / 6
        cost = cn
        hist.append(cost)
        r, a = system(x)
        if drop < 0.02 * max(cost, 1) and np.abs(dx / sd).max() < 0.05 or drop < 1e-3 * cost:
            break
    cov = np.linalg.inv(a.T @ a + np.diag(1 / sd ** 2))
    post = np.sqrt(np.diag(cov))
    corr = cov / np.outer(post, post)
    fitted = apply(req.case, dict(zip(names, x)))
    fitted.site.label = req.label
    off = dict(zip(names, x)).get("top_offset", 0.0)
    rows, err = [], {"fit": {}, "check": {}}
    for i in fit + chk:
        p = req.periods[i]
        y = evaluate(i, x, False)[0]
        vals = {}
        for k, v in p.measured.items():
            q = keys.index(k)
            vals[k] = {"measured": v, "before": float(first[i][q]), "after": float(y[q])}
            e = err[p.use].setdefault(k, {"before": [], "after": []})
            e["before"].append(first[i][q] - v)
            e["after"].append(y[q] - v)
        rows.append({"label": p.label, "use": p.use, "values": vals})
    stats = {u: {k: {"n": len(e["after"]), **{f"mae_{w}": float(np.mean(np.abs(e[w]))) for w in e}, **{f"bias_{w}": float(np.mean(e[w])) for w in e}} for k, e in d.items()} for u, d in err.items()}
    limits = {"met_pct": 0.6, "carbon_pct": 0.12, "top_c": 15.0, "dp_kpa": 5.0}
    judged = {k: {"mae": stats["check"][k]["mae_after"], "limit": l, "ok": bool(stats["check"][k]["mae_after"] <= l)} for k, l in limits.items() if k in stats["check"]}
    if not chk:
        verdict = "Not judged: no held-out period was given"
    elif all(v["ok"] for v in judged.values()):
        verdict = "Held-out errors are inside the acceptance limits for advisory trials"
    else:
        verdict = "Held-out errors exceed the acceptance limits: " + ", ".join(MEASURED[k][0].lower() for k, v in judged.items() if not v["ok"])
    par = []
    for j, n in enumerate(names):
        lab, s0, kind = PARAMS[n]
        info = 1 - (post[j] / s0) ** 2
        par.append({"name": n, "label": lab, "kind": kind, "value": float(np.exp(x[j]) if kind == "ln" else x[j]), "low": float(np.exp(x[j] - 1.96 * post[j]) if kind == "ln" else x[j] - 1.96 * post[j]),
                    "high": float(np.exp(x[j] + 1.96 * post[j]) if kind == "ln" else x[j] + 1.96 * post[j]), "learned_pct": float(100 * info), "identified": bool(info > 0.5)})
    pairs = [{"a": names[i], "b": names[j], "r": float(corr[i, j])} for i in range(len(names)) for j in range(i) if abs(corr[i, j]) > 0.85]
    dof = max(len(r) - len(names), 1)
    return {"parameters": par, "correlated": pairs, "periods": rows, "errors": stats, "acceptance": judged, "verdict": verdict, "accepted": bool(chk and all(v["ok"] for v in judged.values())),
            "chi2_per_dof": float(r @ r / dof), "iterations": len(hist), "cost_history": hist, "top_offset_k": float(off), "case": fitted.model_dump(),
            "measured_labels": {k: {"label": v[0], "unit": v[1], "sigma": float(s)} for (k, v), s in zip(MEASURED.items(), sig)},
            "note": "Priors keep parameters that the data cannot see at their shipped values. A parameter below 50 % learned is not identified by this data set"}


def replay(req) -> dict:
    """Drive the dynamic bed with logged inputs and score it against laboratory results.

    The corrected value adds a bias learned only from laboratory results already published at that time.
    """
    rows = sorted(req.rows, key=lambda q: q.t_h)
    if len({q.t_h for q in rows}) != len(rows):
        raise PlantError("rows", "Two rows share one time", "Give each row its own hour")
    cur = period_case(req.case, rows[0].inputs)
    bed, b, st, _ = m.solve_bed(cur)
    grid = bed.grid
    keys = ("met_pct", "carbon_pct", "top_c")
    out = {k: [] for k in ("t_h", *keys, "dri_tph", "bed_max_c", "dp_kpa")}
    labs, bias, sub = [], {k: 0.0 for k in keys}, 0
    series = {k: {"measured": [], "corrected": [], "last_lab": []} for k in keys}
    last = {k: None for k in keys}
    pending: list = []
    for n, row in enumerate(rows):
        if n:
            cur = period_case(cur, row.inputs)
            nb = m.boundary(cur, grid)
            span = row.t_h - rows[n - 1].t_h
            if span > 6:
                raise PlantError("rows", f"Gap of {span:.1f} h before hour {row.t_h:g}", "Split the log at stoppages; a stopped shaft needs a new start state")
            parts = max(1, int(np.ceil(span / 0.5)))
            try:
                for _ in range(parts):
                    st, i = bed.advance(st, nb, span / parts)
                    sub += i["substeps"]
            except bd.SolveError as exc:
                raise PlantError("rows", f"The bed could not follow the log at hour {row.t_h:g}: {exc}", "Check that row for a wrong unit or a stoppage") from exc
            b = nb
        y = measured_vector(bed, st, b)
        o = m.outputs(bed, st, b)
        val = {"met_pct": float(y[0]), "carbon_pct": float(y[1]), "top_c": float(y[2]) + req.top_offset_k}
        # laboratory values become usable only after their delay
        for q in [q for q in pending if q["ready"] <= row.t_h + 1e-9]:
            for k, v in q["err"].items():
                bias[k] = bias[k] + req.bias_gain * (v - bias[k])
            for k, v in q["lab"].items():
                last[k] = v
            pending.remove(q)
        out["t_h"].append(row.t_h)
        for k in keys:
            out[k].append(val[k])
            series[k]["corrected"].append(val[k] + bias[k])
            series[k]["last_lab"].append(last[k])
            series[k]["measured"].append(row.measured.get(k))
        for k, v in (("dri_tph", o["dri_tph"]), ("bed_max_c", o["bed_max_c"]), ("dp_kpa", float(y[3]))):
            out[k].append(v)
        lab = {k: v for k, v in row.measured.items() if k in keys}
        if lab:
            delay = {k: (req.lab_delay_h if k != "top_c" else 0.0) for k in lab}
            for k, v in lab.items():
                pending.append({"ready": row.t_h + max(delay[k], 1e-6), "err": {k: v - val[k]}, "lab": {k: v}})
            labs.append(row.t_h)
    score = {}
    for k in keys:
        s = series[k]
        ix = [i for i, v in enumerate(s["measured"]) if v is not None and s["last_lab"][i] is not None]
        if len(ix) < 3:
            continue
        ms = np.array([s["measured"][i] for i in ix])
        f = lambda a: float(np.mean(np.abs(np.array([a[i] for i in ix]) - ms)))
        score[k] = {"n": len(ix), "mae_model": f(out[k]), "mae_corrected": f(s["corrected"]), "mae_last_lab": f(s["last_lab"]), "bias_model": float(np.mean([out[k][i] for i in ix] - ms)),
                    "correlation": float(np.corrcoef([out[k][i] for i in ix], ms)[0, 1]) if np.std(ms) > 0 else None}
        score[k]["beats_last_lab"] = score[k]["mae_corrected"] < score[k]["mae_last_lab"]
    return {"series": out, "compare": series, "score": score, "substeps": sub, "lab_delay_h": req.lab_delay_h,
            "note": "Last lab value held is the fair baseline: a soft sensor is useful only if it beats it"}


MV = {"gas.temperature_c": ("Bustle temperature", "degC", 8.0, 60.0), "gas.flow_knm3h": ("Bustle flow", "kNm3/h", 0.02, 0.12), "gas.ch4_pct": ("Bustle CH4", "%", 0.3, 2.0),
      "burden.wet_tph": ("Ore charge", "t/h", 0.02, 0.12), "lower.transition_ng_knm3h": ("Transition gas", "kNm3/h", 0.5, 3.0), "lower.cooling_knm3h": ("Cooling gas", "kNm3/h", 0.02, 0.10)}


def m_plain(d):
    return {k: m_plain(v) for k, v in d.items()} if isinstance(d, dict) else ([m_plain(v) for v in d] if isinstance(d, list) else (v.item() if isinstance(v := d, np.generic) else d))


def optimise(req) -> dict:
    """Sequential quadratic programme on the full plant model with a trust region and reported shadow prices."""
    t = req.limits
    case = req.case
    tags = [k for k in req.move if not (k == "lower.cooling_knm3h" and case.lower.mode != "CDRI")]
    u0 = np.array([get_tag(case, k) for k in tags])
    rel = np.array([MV[k][2] < 0.1 for k in tags])
    step = np.array([MV[k][2] for k in tags]) * np.where(rel, u0, 1)
    span = np.array([MV[k][3] for k in tags]) * np.where(rel, u0, 1)
    lo, hi = np.maximum(u0 - span, [_tag_range(k)[0] for k in tags]), np.minimum(u0 + span, [_tag_range(k)[1] for k in tags])
    bed_cap = min(t.bed_c_max, m.bed_limit_c(case))
    con = [("met_pct", -1, t.met_pct_min, "Metallization, minimum", "%", 0.3), ("carbon_pct", -1, t.carbon_pct_min, "Carbon, minimum", "wt %", 0.05), ("carbon_pct", 1, t.carbon_pct_max, "Carbon, maximum", "wt %", 0.05),
           ("top_c", 1, t.top_c_max, "Top gas temperature, maximum", "degC", 5.0), ("dp_kpa", 1, t.dp_kpa_max, "Bed pressure drop, maximum", "kPa", 2.0), ("bed_max_c", 1, bed_cap, "Hottest solids, maximum", "degC", 2.0),
           ("core_met_pct", -1, t.core_met_pct_min, "Core metallization, minimum", "%", 1.0), ("duty_pct", 1, t.reformer_duty_pct_max, "Reformer duty, maximum", "% of present", 1.0),
           ("compressor_pct", 1, t.compressor_pct_max, "Process compressor power, maximum", "% of present", 1.0)]
    if case.lower.mode == "CDRI":
        con.append(("dri_c", 1, t.dri_c_max, "Product temperature, maximum", "degC", 2.0))
    state = {"n": 0}
    # the recycle composition is settled once, held during the search, then settled again at the answer
    opened = m.steady_run(case, detail=False)
    base_duty, base_kw = opened["loop"]["reformer"]["duty_gjh"], opened["loop"]["compressor"]["process_kw"]
    frozen = type(case).model_validate(m_plain(opened["resolved_case"]))
    frozen.loop.closed = False

    def run(u, start=None, final=False):
        c = case if final else frozen
        for k, v in zip(tags, u):
            c = set_tag(c, k, float(v))
        r = m.steady_run(c, start, detail=False)
        state["n"] += 1
        k, e = r["kpi"], r["economics"]
        sale = r["product"]["saleable_tph"]
        val = {"met_pct": k["met_pct"], "carbon_pct": k["carbon_pct"], "top_c": k["top_c"], "dp_kpa": k["dp_kpa"], "bed_max_c": k["bed_max_c"], "dri_c": k["dri_c"], "core_met_pct": k["met_core_pct"],
               "dri_tph": k["dri_tph"], "saleable_tph": sale, "cost_per_t": e["total_per_t"], "margin_per_h": sale * (case.economics.product_per_t - e["total_per_t"]), "energy_gj_t": k["energy_gj_t"],
               "power_kwh_t": k["power_kwh_t"], "co2_kg_t": e["co2"]["total_kg_t"], "duty_pct": 100 * r["loop"]["reformer"]["duty_gjh"] / base_duty, "compressor_pct": 100 * r["loop"]["compressor"]["process_kw"] / base_kw, "loop_ok": bool(r["loop"]["converged"])}
        j = {"margin": val["margin_per_h"], "cost": -val["cost_per_t"] * u0_sale["v"] if u0_sale["v"] else -val["cost_per_t"], "output": sale}[req.objective]
        return val, float(j), r["_objects"][3]

    u0_sale = {"v": 0.0}
    v0, j0, st0 = run(u0, opened["_objects"][3])
    u0_sale["v"] = v0["saleable_tph"]
    v0, j0, st0 = run(u0, st0)
    unit = max(abs(j0), 1.0) / 100                       # merit is in percent of the starting objective

    def excess(v):
        return np.array([max(0.0, sg * (v[k] - lim)) / sc for k, sg, lim, _n, _u, sc in con])

    def merit(v, j):
        e = excess(v)
        return -j / unit + 4.0 * float(e.sum()) + 2.0 * float((e ** 2).sum()) + (0 if v["loop_ok"] else 1e3)
    u, v, j, st, radius, hist = u0.copy(), v0, j0, st0, 1.0, [{"objective": j0, "merit": merit(v0, j0)}]
    grad = jac = None
    for it in range(req.max_iter):
        jac, grad = np.zeros((len(con), len(u))), np.zeros(len(u))
        for i in range(len(u)):
            h = 0.25 * step[i] * (1 if u[i] + 0.25 * step[i] <= hi[i] else -1)
            up = u.copy()
            up[i] += h
            vp, jp, _ = run(up, st)
            grad[i] = (jp - j) / h
            jac[:, i] = [(vp[k] - v[k]) / h for k, *_ in con]
        ns = len(con)
        moved = False
        for _ in range(7):
            d_hi, d_lo = np.minimum(hi - u, radius * step), np.minimum(u - lo, radius * step)
            hm = np.zeros((len(u) + ns,) * 2)
            hm[:len(u), :len(u)] = np.diag(0.02 / step ** 2)
            hm[len(u):, len(u):] = 4 * np.eye(ns)
            f = np.concatenate([-grad / unit, np.full(ns, 4.0)])
            a = [np.hstack([np.eye(len(u)), np.zeros((len(u), ns))]), np.hstack([-np.eye(len(u)), np.zeros((len(u), ns))])]
            sg = np.array([q[1] for q in con], float)
            sc = np.array([q[5] for q in con])
            a.append(np.hstack([sg[:, None] * jac / sc[:, None], -np.eye(ns)]))
            a.append(np.hstack([np.zeros((ns, len(u))), -np.eye(ns)]))
            slack = np.array([sg_ * (lim - v[k]) / sc_ for k, sg_, lim, _n, _u, sc_ in con])
            z = solve_qp(hm, f, np.vstack(a), np.concatenate([d_hi, d_lo, slack, np.zeros(ns)]))
            if z is None:
                radius *= 0.4
                continue
            un = np.clip(u + z[:len(u)], lo, hi)
            try:
                vn, jn, sn = run(un, st)
            except PlantError:
                radius *= 0.4
                continue
            if merit(vn, jn) < merit(v, j) - 1e-3:
                gain = merit(v, j) - merit(vn, jn)
                u, v, j, st, moved = un, vn, jn, sn, True
                radius = min(radius * 1.5, 3.0)
                hist.append({"objective": j, "merit": merit(v, j)})
                break
            radius *= 0.4
        if not moved or (gain < 0.02 and radius < 0.3):
            break
    vf, jf, _ = run(u, st, final=True)
    # marginal value of each active limit: grad J = sum lambda * grad(constraint) on active rows and bounds
    act = [i for i, (k, sg, lim, _n, _u, sc) in enumerate(con) if sg * (v[k] - lim) > -0.35 * sc]
    rows, names = [], []
    for i in act:
        rows.append(con[i][1] * jac[i] * step)
        names.append(("limit", i))
    for i in range(len(u)):
        if hi[i] - u[i] < 0.03 * step[i]:
            rows.append(np.eye(len(u))[i])
            names.append(("high", i))
        if u[i] - lo[i] < 0.03 * step[i]:
            rows.append(-np.eye(len(u))[i])
            names.append(("low", i))
    prices = []
    if rows:
        lam, _ = nnls(np.array(rows).T, grad * step)
        for (kind, i), l in zip(names, lam):
            if kind == "limit":
                k, _sg, lim, lab, un, _sc = con[i]
                prices.append({"name": lab, "unit": un, "limit": lim, "value": float(v[k]), "worth_per_unit": float(l)})
            else:
                prices.append({"name": f"{MV[tags[i]][0]}, search {'upper' if kind == 'high' else 'lower'} bound", "unit": MV[tags[i]][1], "limit": float(hi[i] if kind == "high" else lo[i]), "value": float(u[i]), "worth_per_unit": float(l / step[i])})
    v0c, j0c, _ = run(u0, st0, final=True)
    v0, j0, v, j = v0c, j0c, vf, jf
    final = excess(v)
    return {"objective": req.objective, "currency": case.economics.currency, "price_date": case.economics.price_date, "before": v0, "after": v, "objective_before": j0, "objective_after": j,
            "moves": [{"tag": k, "label": MV[k][0], "unit": MV[k][1], "from": float(a), "to": float(b), "low": float(l), "high": float(h)} for k, a, b, l, h in zip(tags, u0, u, lo, hi)],
            "limits": [{"name": lab, "unit": un, "limit": lim, "before": v0[k], "after": v[k], "ok": bool(final[i] < 0.12), "active": i in act} for i, (k, _s, lim, lab, un, _c) in enumerate(con)],
            "worth": sorted(prices, key=lambda q: -q["worth_per_unit"]), "feasible": bool((final < 0.12).all() and v["loop_ok"]), "history": hist, "model_runs": state["n"],
            "gain_per_h": float(v["margin_per_h"] - v0["margin_per_h"]), "gain_per_year": float((v["margin_per_h"] - v0["margin_per_h"]) * geo.OPERATING_HOURS), "bed_cap_c": bed_cap,
            "note": "Steady optimum of the model at the entered prices. Move in small steps and confirm each with laboratory results"}


def _tag_range(tag):
    from . import schema as s
    group, name = tag.split(".")
    return _range({"gas": s.BustleGas, "burden": s.Burden, "lower": s.Lower, "design": s.Design}[group], name)
