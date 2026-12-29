"""Plant case → bed boundary → steady, transient and mapped results with explicit bases."""
from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from . import bed as bd
from . import geometry as geo
from . import kinetics as kin
from . import loop as lp
from . import refractory as rf
from . import thermo as th
from . import zoned as zn
from .schema import PlantCase, SavedState, TransientRequest

NM3 = 22.414
KS = kin.KineticSet()
COOLING_GAS = np.array([0.45, 0.25, 0.03, 0.10, 0.12, 0.05])
WARM = Path(__file__).with_name("warm_states.npz")
_warm_cache: dict = {}


class PlantError(ValueError):
    def __init__(self, field: str, reason: str, action: str):
        super().__init__(reason)
        self.field, self.reason, self.action = field, reason, action


def kinetics_of(case: PlantCase) -> kin.KineticSet:
    """Shipped kinetic set with the site's calibration factors applied."""
    f = case.site
    return dataclasses.replace(KS, m_h2=KS.m_h2 * f.hydrogen, m_co=KS.m_co * f.monoxide, pore_factor=KS.pore_factor * f.layer,
                               residue=KS.residue * f.residue, smr=KS.smr * f.reforming, crack=KS.crack * f.carburizing)


# ---- case → boundary --------------------------------------------------------------------
def charge(case: PlantCase) -> dict:
    """Dry-basis charge inventory, kg/h and phase assays, before fines carry-over."""
    b = case.burden
    dry = 1000 * b.wet_tph * (1 - b.moisture_pct / 100)
    fet = ((1 - b.lump_pct / 100) * b.pellet_fe_pct + b.lump_pct / 100 * b.lump_fe_pct) / 100
    fe = fet / th.FE
    feo = b.feo_pct / 100 / th.MW_S[2]
    hem = (fe - th.WUSTITE_Y * feo) / 2
    gang = 1 - fet - (3 * hem + feo) * th.O
    if hem < 0 or gang < 0:
        raise PlantError("burden.pellet_fe_pct", f"The assay leaves {100 * gang:.2f} % gangue",
                         "Lower the Fe assay or raise FeO; ore cannot exceed pure oxide")
    coat = b.coating_kg_t / 1000
    return {"dry_kgh": dry, "water_kgh": 1000 * b.wet_tph - dry, "fe_total": fet, "hem_kmol_kg": hem, "feo_kmol_kg": feo,
            "gangue": gang, "coating": coat, "fines": b.fines_pct / 100,
            "gangue_kgh": dry * gang, "coating_kgh": dry * coat, "dust_kgh": dry * b.fines_pct / 100}


def grid_of(case: PlantCase, refine: int = 1) -> geo.Grid:
    d = case.design
    return geo.make_grid(d.diameter_m, d.reduction_height_m, d.transition_height_m, d.cooling_height_m, d.bottom_diameter_m, refine)


def bustle_kmolh(case: PlantCase) -> np.ndarray:
    g = case.gas
    n = 1000 * g.flow_knm3h / NM3
    fixed = (g.h2o_pct + g.co2_pct + g.ch4_pct + g.n2_pct) / 100
    red = n * (1 - fixed)
    return np.array([red * g.h2_co / (1 + g.h2_co), red / (1 + g.h2_co), n * g.h2o_pct / 100, n * g.co2_pct / 100,
                     n * g.ch4_pct / 100, n * g.n2_pct / 100])


def boundary(case: PlantCase, grid: geo.Grid) -> bd.Boundary:
    b, d, lo = case.burden, case.design, case.lower
    ch = charge(case)
    rho = d.bulk_density
    c = np.zeros(8)
    c[0], c[2] = ch["hem_kmol_kg"] * rho, ch["feo_kmol_kg"] * rho
    c[6] = rho * b.moisture_pct / (100 - b.moisture_pct) / 18.015
    c[7] = rho * (ch["gangue"] + ch["coating"] / (1 - ch["fines"])) / th.MW_S[7]
    q = ch["dry_kgh"] * (1 - ch["fines"]) / rho
    src, st = np.zeros((grid.n, 6)), np.full(grid.n, 298.15)
    src[grid.i_bustle] = bustle_kmolh(case)
    st[grid.i_bustle] = case.gas.temperature_c + 273.15
    wd = np.zeros(grid.n)
    if lo.transition_ng_knm3h > 0:
        src[grid.i_transition_ng] = lo.transition_ng_knm3h * 1000 / NM3 * lp.NG
    if lo.mode == "CDRI":
        if lo.cooling_knm3h < 0.1 * case.burden.wet_tph / 1.45 * 0.6:
            raise PlantError("lower.cooling_knm3h", "Cooling gas is too low for a cold product",
                             "Raise the cooling gas flow or select HDRI")
        src[-1] = lo.cooling_knm3h * 1000 / NM3 * COOLING_GAS
        st[-1] = lo.cooling_c + 273.15
        wd[grid.i_offtake] = 1 - lo.cooling_leak_pct / 100
    else:      # hot discharge: nitrogen seal gas only
        src[-1] = np.array([0, 0, 0, 0, 0, 0.012 * src[grid.i_bustle].sum()])
        st[-1] = 298.15
    layers = tuple(tuple((x.material, x.thickness_mm) for x in z) for z in (d.lining_reduction, d.lining_transition, d.lining_cooling))
    rate, layer = kin.density_factors(b.pellet_density)
    return bd.Boundary(c, b.temperature_c + 273.15, q, src, st, wd, case.gas.pressure_bara, b.reducibility * rate, b.diameter_mm / 1000,
                       d.voidage, layers, d.wear_mm, 60.0, d.ambient_c + 273.15, d.wind_ms, d.emissivity,
                       layer=layer, core_frac=d.core_area_pct / 100, core_gas=d.core_gas_ratio, reach=d.gas_reach)


# ---- warm starts ------------------------------------------------------------------------
def _warm(case: PlantCase, grid: geo.Grid, bed, b):
    """Shipped converged states only shorten the iteration; the answer is solved to tolerance."""
    if not WARM.exists():
        return None
    if not _warm_cache:
        with np.load(WARM, allow_pickle=False) as z:
            for k in z.files:
                _warm_cache[k] = z[k]
    tag = "C" if case.lower.mode == "CDRI" else "H"
    key = min((k for k in geo.PRESETS if f"{k}_{tag}_ann" in _warm_cache),
              key=lambda k: abs(geo.PRESETS[k]["diameter_m"] - case.design.diameter_m), default=None)
    if key is None or len(_warm_cache[f"{key}_{tag}_ann"]) != grid.n:
        return None

    def state(a, scale):
        return bd.BedState(a[:, :8].copy(), a[:, 8].copy(), a[:, 9:15] * scale, a[:, 15].copy(), np.full(grid.n, case.gas.pressure_bara), a[:, 17].copy())
    a, c = _warm_cache[f"{key}_{tag}_ann"], _warm_cache[f"{key}_{tag}_core"]
    r = bustle_kmolh(case).sum() / a[grid.i_bustle, 9:15].sum()
    f0, f = 0.23, b.core_frac
    if not isinstance(bed, zn.ZonedBed):
        return state(a, r)
    return zn.ZonedState(state(a, r), state(c, r * f / f0), None, None, None, None, None, None)


def solve_bed(case: PlantCase, start=None, refine: int = 1, tol: float = 1e-9):
    grid = grid_of(case, refine)
    b = boundary(case, grid)
    bed = zn.make(grid, kinetics_of(case), b)
    if start is not None and hasattr(start, "ann") != isinstance(bed, zn.ZonedBed):
        start = None
    for s in ([start] if start is not None else []) + ([w] if refine == 1 and (w := _warm(case, grid, bed, b)) is not None else []) + [None]:
        try:
            st, info = bed.steady(b, s, tol)
            if info["converged"]:
                return bed, b, st, info
            last = "tolerance not reached"
        except (bd.SolveError, np.linalg.LinAlgError, FloatingPointError) as exc:
            last = str(exc)
    raise PlantError("gas", f"No converged steady state for these inputs ({last})",
                     "Move gas flow, pressure or particle size back towards the preset")


# ---- results ----------------------------------------------------------------------------
def product(st_c: np.ndarray, q: float, ch: dict) -> dict:
    """Product stream from a solid concentration row."""
    n = st_c * q
    kg = n * th.MW_S
    m = kg.sum()
    fe = float(2 * n[0] + 3 * n[1] + th.WUSTITE_Y * n[2] + n[3] + 3 * n[4])
    femet = float(n[3] + 3 * n[4])
    ox = kg[0] + kg[1] + kg[2]
    return {"tph": m / 1000, "met_pct": 100 * femet / fe, "carbon_pct": 100 * float(n[4] + n[5]) * th.C / m,
            "cementite_c_pct": 100 * float(n[4]) * th.C / m, "free_c_pct": 100 * float(n[5]) * th.C / m,
            "fe_total_pct": 100 * fe * th.FE / m, "fe_met_pct": 100 * femet * th.FE / m, "feo_pct": 100 * kg[2] / m,
            "fe3o4_pct": 100 * kg[1] / m, "fe2o3_pct": 100 * kg[0] / m, "gangue_pct": 100 * kg[7] / m, "moisture_pct": 100 * kg[6] / m,
            "oxide_pct": 100 * ox / m, "sum_pct": 100 * (femet * th.FE + ox + kg[7] + kg[6] + float(n[4] + n[5]) * th.C) / m}


def bed_limit_c(case: PlantCase) -> float:
    """Illustrative clustering screen: solids temperature ceiling rises with coating."""
    return 865.0 + 12.0 * min(case.burden.coating_kg_t, 5.0)


def metallization(c: np.ndarray):
    fe = 2 * c[..., 0] + 3 * c[..., 1] + th.WUSTITE_Y * c[..., 2] + c[..., 3] + 3 * c[..., 4]
    return 100 * (c[..., 3] + 3 * c[..., 4]) / fe


def zones_of(bed, st) -> list:
    """(name, share of section, bed, state) for each zone."""
    if isinstance(bed, zn.ZonedBed):
        return [("ring", 1 - bed.frac, bed.ann, st.ann), ("core", bed.frac, bed.cor, st.core)]
    return [("ring", 1.0, bed, st)]


def outputs(bed: bd.Bed, st: bd.BedState, b: bd.Boundary) -> dict:
    """Fast scalar outputs used by trends and the supervisory controller."""
    g = bed.grid
    i = g.i_bustle
    c = st.c
    fe = 2 * c[:, 0] + 3 * c[:, 1] + th.WUSTITE_Y * c[:, 2] + c[:, 3] + 3 * c[:, 4]
    met = 100 * (c[:, 3] + 3 * c[:, 4]) / fe
    kg = c @ th.MW_S
    top = st.g[0] * (1 - b.withdraw[0])
    n_in = b.src[i]
    z = zones_of(bed, st)
    return {"met_exit": float(met[-1]), "met_bustle": float(met[i]), "carbon": float(100 * (c[-1, 4] + c[-1, 5]) * th.C / kg[-1]),
            "carbon_tr": float(100 * (c[g.i_offtake - 1, 4] + c[g.i_offtake - 1, 5]) * th.C / kg[g.i_offtake - 1]),
            "dri_tph": float(kg[-1] * b.q_solid / 1000), "top_c": float(st.tg[0] - 273.15), "dp_kpa": float(100 * (b.p_bustle - st.p[0])),
            "dri_c": float(st.ts[-1] - 273.15), "bed_max_c": float(max(q[3].ts.max() for q in z) - 273.15),
            "met_ring": float(metallization(z[0][3].c[-1])), "met_core": float(metallization(z[-1][3].c[-1])), "top": top, "bustle": n_in}


def _oxygen_removed(b: bd.Boundary, st: bd.BedState) -> float:
    o = th.A_S[1].copy()
    o[6] = 0
    return float((b.c_feed @ o - st.c[-1] @ o) * b.q_solid)


def gas_report(n: np.ndarray, t_k: float, p: float) -> dict:
    n = np.asarray(n, float)
    dry = n.sum() - n[2]
    return {"wet_knm3h": float(n.sum() * NM3 / 1000), "dry_knm3h": float(dry * NM3 / 1000), "tph": float(n @ th.MW_G / 1000),
            "temp_c": float(t_k - 273.15), "p_bara": float(p),
            "wet_pct": {s: float(100 * v / n.sum()) for s, v in zip(th.GAS, n)},
            "dry_pct": {s: float(100 * v / dry) for s, v in zip(th.GAS, n) if s != "H2O"},
            "kgh": {s: float(v * m) for s, v, m in zip(th.GAS, n, th.MW_G)}}


def heat_table(bed: bd.Bed, st: bd.BedState, b: bd.Boundary, dt_h=None, old=None) -> dict:
    """Heat balance on a 25 degC reference: sensible terms plus one signed chemistry term, GJ/h."""
    f = bed.flows(st, b)
    ref_g, ref_s = th.h_gas(th.T0), th.h_solid(th.T0)
    sens = lambda tot, ng, ns: (tot - float(ng @ ref_g if ng is not None else 0) - float(ns @ ref_s if ns is not None else 0)) / 1000
    i = bed.grid.i_bustle
    bus = float((b.src[i] * (th.h_gas(b.src_t[i]) - ref_g)).sum()) / 1000
    oth = sens(f["gas_in_h"], f["gas_in"], None) - bus
    top, off = sens(f["top_h"], f["top"], None), sens(f["off_h"], f["off"], None)
    dri, feed = sens(f["dri_h"], None, f["dri"]), sens(f["feed_h"], None, f["feed"])
    wall = f["wall_h"] / 1000
    chem = float((f["top"] + f["off"] - f["gas_in"]) @ ref_g + (f["dri"] - f["feed"]) @ ref_s) / 1000
    return {"in": {"Bustle gas sensible": bus, "Other gas sensible": oth, "Charge sensible": feed},
            "out": {"Top gas sensible": top, "Cooling gas offtake": off, "DRI sensible": dri, "Wall loss": wall, "Net reaction and drying": chem},
            "residual_gjh": bus + oth + feed - top - off - dri - wall - chem}


def radial_report(bed, st) -> dict:
    """Ring and core fields down the shaft."""
    lst = lambda a: np.asarray(a, float).tolist()
    radial = {}
    for name, share, bz, sz in zones_of(bed, st):
        yz = sz.g / np.maximum(sz.g.sum(1), 1e-9)[:, None]
        radial[name] = {"share": share, "ts_c": lst(sz.ts - 273.15), "tg_c": lst(sz.tg - 273.15), "met_pct": lst(metallization(sz.c)),
                        "carbon_pct": lst(100 * (sz.c[:, 4] + sz.c[:, 5]) * th.C / (sz.c @ th.MW_S)), "gas_knm3h": lst(sz.g.sum(1) * NM3 / 1000),
                        "flux_nm3_m2h": lst(sz.g.sum(1) * NM3 / bz.grid.area), "gas_pct": {s_: lst(100 * yz[:, i]) for i, s_ in enumerate(th.GAS)},
                        "feo_share": lst(100 * th.WUSTITE_Y * sz.c[:, 2] / (2 * sz.c[:, 0] + 3 * sz.c[:, 1] + th.WUSTITE_Y * sz.c[:, 2] + sz.c[:, 3] + 3 * sz.c[:, 4]))}
    return radial


def profiles(bed: bd.Bed, st: bd.BedState, b: bd.Boundary) -> dict:
    g = bed.grid
    zs = zones_of(bed, st)
    r, d = kin.rates(zs[0][3].c, zs[0][3].ts, zs[0][3].g, zs[0][3].tg, st.p, zs[0][2].grid.area, b.dp_m, b.voidage, b.red, bed.ks, detail=True, layer=b.layer)
    r = r * zs[0][1]
    for _n, share, bz, sz in zs[1:]:
        r = r + share * kin.rates(sz.c, sz.ts, sz.g, sz.tg, st.p, bz.grid.area, b.dp_m, b.voidage, b.red, bed.ks, layer=b.layer)[0]
    fe = 2 * st.c[:, 0] + 3 * st.c[:, 1] + th.WUSTITE_Y * st.c[:, 2] + st.c[:, 3] + 3 * st.c[:, 4]
    kg = st.c @ th.MW_S
    dh = np.array([th.reaction_enthalpy(t) for t in st.ts])
    ring = zs[0]
    _, grad, u, _ = bd.pressure_profile(ring[2].grid, bed.split(b)[0] if len(zs) > 1 else b, ring[3].g, ring[3].tg, st.p)
    y = st.g / st.g.sum(1)[:, None]
    lk = th.ln_k(st.ts)
    res = {}
    for k, (f, dif, chm) in d["resist"].items():
        tot = f + dif + chm
        res[k] = {"film": (100 * f / tot).tolist(), "diffusion": (100 * dif / tot).tolist(), "chemistry": (100 * chm / tot).tolist()}
    lst = lambda a: np.asarray(a, float).tolist()
    return {"radial": radial_report(bed, st),
        "z_m": lst(g.z), "zone": g.zone.tolist(), "diameter_m": lst(g.diameter), "ts_c": lst(st.ts - 273.15), "tg_c": lst(st.tg - 273.15),
        "p_bara": lst(st.p), "dpdz_kpa_m": lst(grad / 1000), "velocity_ms": lst(u),
        "met_pct": lst(100 * (st.c[:, 3] + 3 * st.c[:, 4]) / fe),
        "fe_share": {"Fe2O3": lst(200 * st.c[:, 0] / fe), "Fe3O4": lst(300 * st.c[:, 1] / fe), "FeO": lst(100 * th.WUSTITE_Y * st.c[:, 2] / fe),
                     "Fe": lst(100 * st.c[:, 3] / fe), "Fe3C": lst(300 * st.c[:, 4] / fe)},
        "carbon_pct": lst(100 * (st.c[:, 4] + st.c[:, 5]) * th.C / kg), "moisture_pct": lst(100 * st.c[:, 6] * 18.015 / kg),
        "gas_pct": {s: lst(100 * y[:, i]) for i, s in enumerate(th.GAS)}, "gas_knm3h": lst(st.g.sum(1) * NM3 / 1000),
        "gas_ox_h": lst(y[:, 2] / (y[:, 0] + y[:, 2])), "gas_ox_c": lst(y[:, 3] / (y[:, 1] + y[:, 3])),
        "rates_kmol_m3h": {n: lst(r[:, i]) for i, n in enumerate(th.REACTIONS)},
        "reaction_heat_mj_m3h": lst((r * dh).sum(1)), "resistance_pct": res,
        "h_gs_w_m2k": lst(d["h_gs"]), "re": lst(d["re"]), "nu": lst(d["nu"]), "a_ext_m2_m3": float(d["a_ext"]),
        "kf_h2_mh": lst(d["kf_h2"]), "gas_solid_dt_k": lst(st.tg - st.ts),
        "drive_wf_h2": lst(y[:, 0] - y[:, 2] / np.exp(lk["WF_H2"])), "drive_wf_co": lst(y[:, 1] - y[:, 3] / np.exp(lk["WF_CO"])),
    }


def wall_report(bed: bd.Bed, st: bd.BedState, b: bd.Boundary, case: PlantCase) -> dict:
    g = bed.grid
    st = zones_of(bed, st)[0][3]            # the wall touches the ring only
    _, info = bd.wall_conductance(g, b, st.ts, detail=True)
    zones = []
    for z, w in enumerate(info):
        m = g.zone == z
        ts = st.ts[m] - 273.15
        j = int(np.argmax(ts))
        q = w["q_w_m2"] * g.wall[m]
        loss = float((st.uw[m] * (st.ts[m] - b.t_amb)).sum()) / 1000
        shell = w["temps_c"][-1]
        lay = b.layers[z]
        lim = [{"layer": rf.MATERIALS[k]["label"], "material": k, "thickness_mm": t - (b.wear_mm if i == 0 and z < 2 else 0),
                "hot_c": float(w["temps_c"][i][j]), "cold_c": float(w["temps_c"][i + 1][j]), "limit_c": rf.MATERIALS[k]["limit_c"],
                "ok": bool(w["temps_c"][i][j] <= rf.MATERIALS[k]["limit_c"])} for i, (k, t) in enumerate(lay)]
        zones.append({"zone": rf.ZONES[z], "loss_gjh": loss, "flux_max_w_m2": float(w["q_w_m2"].max()), "shell_max_c": float(shell.max()),
                      "shell_mean_c": float(shell.mean()), "conv_share_pct": float(100 * (w["conv_share"] * q).sum() / q.sum()),
                      "rad_share_pct": float(100 * ((1 - w["conv_share"]) * q).sum() / q.sum()), "u_w_m2k": float(w["u_w_m2k"][j]),
                      "hottest_z_m": float(g.z[m][j]), "layers": lim, "area_m2": float(g.wall[m].sum())})
    shell = np.concatenate([w["temps_c"][-1] for w in info])
    flux = np.concatenate([w["q_w_m2"] for w in info])
    face = np.concatenate([w["temps_c"][0] for w in info])
    return {"zones": zones, "total_gjh": float(sum(z["loss_gjh"] for z in zones)), "z_m": g.z.tolist(), "shell_c": shell.tolist(),
            "hot_face_c": face.tolist(), "flux_w_m2": flux.tolist()}


def solids_stream(name: str, kgh: dict, t_c: float) -> dict:
    tot = sum(kgh.values())
    return {"name": name, "tph": tot / 1000, "temp_c": t_c, "kgh": kgh, "pct": {k: 100 * v / tot if tot else 0.0 for k, v in kgh.items()}}


def split_gangue(case: PlantCase, ch: dict, scale: float) -> dict:
    b = case.burden
    g = ch["gangue_kgh"] * scale
    shares = {"SiO2": b.sio2_share, "Al2O3": b.al2o3_share, "CaO": b.cao_share, "MgO": b.mgo_share}
    out = {k: g * v for k, v in shares.items()}
    out["Other oxides"] = g * (1 - sum(shares.values()))
    return out


def economics(case: PlantCase, res: dict, loop: dict, ch: dict) -> dict:
    e = case.economics
    t = res["product"]["saleable_tph"]
    h2 = case.loop.h2_makeup_knm3h * 1000 / NM3 * 2.016
    gas_gj = loop["energy_total_gjh"] - loop["energy_gjh"]["hydrogen"]
    rows = {"Ore": ch["dry_kgh"] / 1000 * e.ore_per_t, "Coating": ch["coating_kgh"] / 1000 * e.coating_per_t, "Natural gas": gas_gj * e.gas_per_gj,
            "Hydrogen": h2 * e.hydrogen_per_kg, "Electricity": loop["power_kw"] * e.power_per_kwh, "Water": loop["water_makeup_m3h"] * e.water_per_m3,
            "Fixed and maintenance": e.fixed_per_t * t}
    co2_direct = loop["carbon_kmolh"]["flue"] * 44.009 / 1000
    co2_power = loop["power_kw"] * e.grid_kgco2_kwh / 1000
    rows["Carbon price"] = (co2_direct + co2_power) * e.co2_per_t
    per_t = {k: v / t for k, v in rows.items()}
    return {"currency": e.currency, "basis": f"per saleable tonne; prices {e.price_date}", "cost_per_t": per_t, "total_per_t": sum(per_t.values()),
            "co2": {"direct_kg_t": 1000 * co2_direct / t, "power_kg_t": 1000 * co2_power / t, "total_kg_t": 1000 * (co2_direct + co2_power) / t,
                    "exported_gas_kg_t": loop["carbon_kmolh"]["export"] * 44.009 / t,
                    "note": "Direct = all carbon leaving in flue gas. Power uses the entered grid factor. Upstream gas and ore emissions are excluded"},
            "energy_gj_t": loop["energy_total_gjh"] / t, "power_kwh_t": loop["power_kw"] / t}


def alarms(case: PlantCase, kpi: dict, wall: dict, loop: dict | None) -> list[dict]:
    out = []

    def add(level, tag, text):
        out.append({"level": level, "tag": tag, "text": text})
    lim = bed_limit_c(case)
    if kpi["bed_max_c"] > lim:
        add("high", "TT-BED", f"Solids reach {kpi['bed_max_c']:.0f} degC, above the {lim:.0f} degC clustering screen for this coating")
    elif kpi["bed_max_c"] > lim - 15:
        add("medium", "TT-BED", f"Solids at {kpi['bed_max_c']:.0f} degC are within 15 K of the clustering screen")
    if kpi["dp_kpa"] > 95:
        add("high", "PDT-BED", f"Bed pressure drop {kpi['dp_kpa']:.0f} kPa is above the 95 kPa screen")
    if kpi["met_pct"] < 92:
        add("high", "AI-MET", f"Metallization {kpi['met_pct']:.1f} % is below 92 %")
    if case.lower.mode == "CDRI" and kpi["dri_c"] > 65:
        add("high", "TT-DRI", f"Cold DRI leaves at {kpi['dri_c']:.0f} degC; re-oxidation risk in storage")
    if kpi["top_c"] < 250:
        add("medium", "TT-TOP", f"Top gas {kpi['top_c']:.0f} degC is low; charge heating may be starved")
    for z in wall["zones"]:
        if z["shell_max_c"] > 150:
            add("high", "TT-SHELL", f"Shell in the {z['zone']} zone reaches {z['shell_max_c']:.0f} degC")
        for l in z["layers"]:
            if not l["ok"]:
                add("high", "LINING", f"{l['layer']} in the {z['zone']} zone sees {l['hot_c']:.0f} degC, over its {l['limit_c']} degC limit")
    for w in (loop or {}).get("warnings", []):
        add("medium", "LOOP", w)
    return out


def steady_run(case: PlantCase, start: bd.BedState | None = None, with_loop=True, detail=True) -> dict:
    work = case.model_copy(deep=True)
    passes, loop, x, hist = 0, None, None, []
    st = start
    while True:
        passes += 1
        bed, b, st, info = solve_bed(work, st)
        o = outputs(bed, st, b)
        if not with_loop:
            break
        f = bed.flows(st, b)
        cdri = work.lower.mode == "CDRI"
        loop = lp.solve_loop(o["top"], st.tg[0], st.p[0], o["bustle"], b.src_t[bed.grid.i_bustle], b.p_bustle, work.loop,
                             work.lower.transition_ng_knm3h * 1000 / NM3, b.src[-1] if cdri else np.zeros(6), b.src_t[-1],
                             f["off"], bed.offtake_c(st, b), st.p[-1], o["dri_tph"], x)
        x = loop["x"]
        r = loop["residual"]
        gap = max(abs(r["n2_pct"]), abs(r["h2o_pct"]), abs(r["co2_pct"]))
        hist.append(gap)
        if not work.loop.closed or gap < 0.01 or passes >= 12 or not loop["converged"]:
            break
        fr = loop["made_frac"]
        g = work.gas
        w = 0.95
        # nitrogen builds up through the recycle, so its fixed point is over-relaxed
        g.n2_pct = float(np.clip(g.n2_pct + 2.6 * (100 * fr[5] - g.n2_pct), 0, 12))
        g.h2o_pct = float(np.clip(g.h2o_pct + w * (100 * fr[2] - g.h2o_pct), 0.3, 10))
        g.co2_pct = float(np.clip(g.co2_pct + w * (100 * fr[3] - g.co2_pct), 0, 10))
    ch = charge(work)
    p = product(st.c[-1], b.q_solid, ch)
    f = bed.flows(st, b)
    clo = bed.closure(None, st, b, None)
    wall = wall_report(bed, st, b, work)
    q_o = _oxygen_removed(b, st)
    ore_o = float(b.c_feed @ np.array([3, 4, 1, 0, 0, 0, 0, 0]) * b.q_solid)
    red_in = float(b.src[:, 0].sum() + b.src[:, 1].sum())
    vol_red = float(bed.grid.volume[bed.grid.zone == 0].sum())
    inv, _ = bed.inventory(st)
    hold_g = float((st.p * bed.grid.volume * b.voidage / (kin.RBAR * st.tg)).sum())
    y = 0.965 if work.lower.mode == "HBI" else 0.985
    p["saleable_tph"] = p["tph"] * y
    p["saleable_note"] = ("Briquetted yield 96.5 %" if work.lower.mode == "HBI" else "Screened yield 98.5 %") + ", illustrative; fines return is not credited"
    zone_h = [float(bed.grid.volume[bed.grid.zone == z].sum() / b.q_solid) for z in range(3)]
    kpi = {
        "dri_tph": p["tph"], "met_pct": p["met_pct"], "carbon_pct": p["carbon_pct"], "top_c": o["top_c"], "dp_kpa": o["dp_kpa"], "dri_c": o["dri_c"],
        "bed_max_c": o["bed_max_c"], "met_bustle_pct": o["met_bustle"], "met_ring_pct": o["met_ring"], "met_core_pct": o["met_core"], "utilization_pct": 100 * q_o / float(o["bustle"][:2].sum()),
        "bustle_nm3_t": 1000 * work.gas.flow_knm3h / p["tph"], "ore_t_t": ch["dry_kgh"] / 1000 / p["tph"],
        "productivity_t_m3_d": 24 * p["tph"] / vol_red, "annual_mt": p["tph"] * geo.OPERATING_HOURS / 1e6,
        "residence_h": {"reduction": zone_h[0], "transition": zone_h[1], "cooling": zone_h[2], "total": sum(zone_h)},
        "oxygen_removal_pct": 100 * q_o / ore_o, "wall_loss_gjh": wall["total_gjh"], "sticking_margin_k": bed_limit_c(work) - o["bed_max_c"],
        "reductant_in_kmolh": red_in,
    }
    if loop:
        ec = economics(work, {"product": p}, loop, ch)
        kpi.update(energy_gj_t=ec["energy_gj_t"], power_kwh_t=ec["power_kwh_t"], co2_direct_kg_t=ec["co2"]["direct_kg_t"], cost_per_t=ec["total_per_t"],
                   water_makeup_m3_t=loop["water_makeup_m3h"] / p["saleable_tph"])
        cpl = loop["carbon_kmolh"]
        c_dri = float(f["dri"][4] + f["dri"][5])
        loop["carbon_balance"] = {"gas_in": cpl["in_gas"], "dri": c_dri, "flue": cpl["flue"], "export": cpl["export"],
                                  "residual": cpl["in_gas"] - c_dri - cpl["flue"] - cpl["export"]}
    out = {"model": "plant", "kpi": kpi, "product": {**p, "temp_c": o["dri_c"], "mode": work.lower.mode}, "resolved_case": work.model_dump(),
           "solver": {**info, "cells": bed.grid.n, "loop_passes": passes, "loop_gap_pct": hist, "gas_holdup_ratio": hold_g / float(inv.sum())},
           "loop": loop, "economics": ec if loop else None, "alarms": alarms(work, kpi, wall, loop), "limits": {"bed_c": bed_limit_c(work)}}
    if detail:
        s = 1 - ch["fines"]
        ox = lambda k: {"Fe2O3": ch["hem_kmol_kg"] * th.MW_S[0] * ch["dry_kgh"] * k, "FeO": ch["feo_kmol_kg"] * th.MW_S[2] * ch["dry_kgh"] * k}
        n = st.c[-1] * b.q_solid
        gs = split_gangue(case, ch, s)
        coat = {"Coating (calcined)": ch["coating_kgh"]} if ch["coating_kgh"] else {}
        solids = [solids_stream("Oxide charge", {**ox(1), **split_gangue(case, ch, 1), **coat, "H2O": ch["water_kgh"]}, case.burden.temperature_c),
                  solids_stream("Top gas dust", {**ox(1 - s), **split_gangue(case, ch, 1 - s), "H2O": ch["water_kgh"] * (1 - s)}, o["top_c"]),
                  solids_stream("DRI", {"Fe metallic": float(n[3] + 3 * n[4]) * th.FE, "FeO": float(n[2]) * th.MW_S[2], "Fe3O4": float(n[1]) * th.MW_S[1],
                                        "Fe2O3": float(n[0]) * th.MW_S[0], "C as cementite": float(n[4]) * th.C, "C free": float(n[5]) * th.C, **gs, **coat}, o["dri_c"])]
        i = bed.grid.i_bustle
        gases = [{"name": "Bustle gas", "dir": "in", **gas_report(b.src[i], b.src_t[i], b.p_bustle)}]
        if work.lower.transition_ng_knm3h > 0:
            gases.append({"name": "Transition natural gas", "dir": "in", **gas_report(b.src[bed.grid.i_transition_ng], 298.15, b.p_bustle)})
        gases.append({"name": "Cooling gas" if work.lower.mode == "CDRI" else "Seal gas", "dir": "in", **gas_report(b.src[-1], b.src_t[-1], st.p[-1])})
        gases.append({"name": "Top gas", "dir": "out", **gas_report(o["top"], st.tg[0], st.p[0])})
        if f["off"].sum() > 1:
            gases.append({"name": "Cooling gas offtake", "dir": "out", **gas_report(f["off"], bed.offtake_c(st, b), st.p[bed.grid.i_offtake])})
        gang = {k: v for k, v in gs.items()}
        den = gang["SiO2"] + gang["Al2O3"]
        cao = gang["CaO"] + ch["coating_kgh"]
        ext = sum(kin.rates(sz.c, sz.ts, sz.g, sz.tg, st.p, bz.grid.area, b.dp_m, b.voidage, b.red, bed.ks, layer=b.layer)[0] * bz.grid.volume[:, None]
                  for _n, _f, bz, sz in zones_of(bed, st))
        dh = np.array([th.reaction_enthalpy(t) for t in st.ts])
        out.update({
            "streams": {"solids": solids, "gases": gases, "dust_tph": ch["dust_kgh"] / 1000,
                        "basicity": {"value": (cao + gang["MgO"]) / den if den > 0 else None, "definition": "(CaO+MgO)/(SiO2+Al2O3) by mass, coating counted as CaO"}},
            "closure": clo, "heat": heat_table(bed, st, b), "wall": wall, "profiles": profiles(bed, st, b),
            "reactions": [{"name": r_, "extent_kmolh": float(ext[:, k].sum()), "heat_gjh": float((ext[:, k] * dh[:, k]).sum()) / 1000} for k, r_ in enumerate(th.REACTIONS)],
            "state": save_state(st, 0.0)})
    out["_objects"] = (work, bed, b, st)
    return out


def save_state(st, t_h: float) -> dict:
    zs = [st.ann, st.core] if hasattr(st, "ann") else [st]
    return {"t_h": float(t_h), "zones": [{"c": q.c.tolist(), "ts": q.ts.tolist(), "g": q.g.tolist(), "tg": q.tg.tolist(), "p": q.p.tolist(), "uw": q.uw.tolist()} for q in zs]}


def load_state(s: SavedState, bed, b):
    zs = [bd.BedState(np.array(q.c), np.array(q.ts), np.array(q.g), np.array(q.tg), np.array(q.p), np.array(q.uw)) for q in s.zones]
    if any(len(q.c) != bed.grid.n for q in zs):
        raise PlantError("state", "The saved state has a different grid", "Start again from a steady solution")
    if isinstance(bed, zn.ZonedBed) != (len(zs) == 2):
        raise PlantError("state", "The saved state has a different number of zones", "Start again from a steady solution")
    return bed.join(*zs, bed.split(b)[2], b.t_amb) if len(zs) == 2 else zs[0]


# ---- transients -------------------------------------------------------------------------
def set_tag(case: PlantCase, tag: str, value: float) -> PlantCase:
    """Return a revalidated copy with one tag replaced."""
    group, name = tag.split(".")
    data = case.model_dump()
    data[group][name] = float(value)
    try:
        return PlantCase.model_validate(data)
    except ValidationError as exc:
        raise PlantError(tag, f"{value:g} is outside the accepted range: {exc.errors()[0]['msg']}", "Choose a value inside the range") from exc


def get_tag(case: PlantCase, tag: str) -> float:
    group, name = tag.split(".")
    return float(getattr(getattr(case, group), name))


def schedule(case: PlantCase, events, t_h: float) -> PlantCase:
    """Inputs in force at the end of a step, with linear ramps."""
    cur = case
    for e in sorted(events, key=lambda q: q.at_h):
        if t_h > e.at_h:
            v0 = get_tag(cur, e.tag)
            f = 1.0 if e.ramp_min <= 0 else min(1.0, (t_h - e.at_h) * 60 / e.ramp_min)
            cur = set_tag(cur, e.tag, v0 + f * (e.value - v0))
    return cur


def transient_run(req: TransientRequest) -> dict:
    case = req.case
    if req.state is None:
        bed, b, st, info = solve_bed(case)
        t0 = 0.0
    else:
        grid = grid_of(case)
        b = boundary(case, grid)
        bed = zn.make(grid, kinetics_of(case), b)
        st, t0 = bed.refresh(load_state(req.state, bed, b), b), req.state.t_h
    steps = int(np.ceil(req.duration_h * 60 / req.step_min - 1e-9))
    dt = req.duration_h / steps
    rows, fields, worst = [], {"t_h": [], "ts_c": [], "met_pct": [], "tg_c": []}, None
    cum = {"ore_t": 0.0, "dri_t": 0.0, "bustle_knm3": 0.0, "top_knm3": 0.0, "fe_met_t": 0.0, "wall_gj": 0.0, "o_removed_t": 0.0, "carbon_t": 0.0}
    every = max(1, steps // 72)
    total_sub = total_rej = 0

    def record(t, c_, b_, s_, cl):
        o = outputs(bed, s_, b_)
        ch = charge(c_)
        p = product(s_.c[-1], b_.q_solid, ch)
        fl = bed.flows(s_, b_)
        inv, _u = bed.inventory(s_)
        top = o["top"]
        q_red = float(top[2] + 2 * top[3] + top[1] + fl["off"][2] + 2 * fl["off"][3] + fl["off"][1]
                      - fl["gas_in"][2] - 2 * fl["gas_in"][3] - fl["gas_in"][1] - fl["feed"][6])
        wt = fl["wall_h"] / 1000
        ht = heat_table(bed, s_, b_)
        i = bed.grid.i_bustle
        row = {"t_h": t0 + t, "met_pct": p["met_pct"], "met_bustle_pct": o["met_bustle"], "carbon_pct": p["carbon_pct"], "dri_tph": p["tph"], "fe_total_pct": p["fe_total_pct"],
               "fe_met_pct": p["fe_met_pct"], "feo_pct": p["feo_pct"], "gangue_pct": p["gangue_pct"], "dri_c": o["dri_c"], "top_c": o["top_c"], "dp_kpa": o["dp_kpa"],
               "bed_max_c": o["bed_max_c"], "met_ring_pct": o["met_ring"], "met_core_pct": o["met_core"], "top_knm3h": float(top.sum() * NM3 / 1000),
               **{f"top_{s}": float(100 * v / top.sum()) for s, v in zip(th.GAS, top)}, **{f"dry_{s}": float(100 * v / (top.sum() - top[2])) for s, v in zip(th.GAS, top) if s != "H2O"},
               "utilization_pct": 100 * q_red / float(b_.src[i, :2].sum()), "o_removed_tph": q_red * th.O / 1000,
               "in_wet_tph": c_.burden.wet_tph, "in_dry_tph": ch["dry_kgh"] / 1000, "in_fe_pct": 100 * ch["fe_total"], "in_reducibility": c_.burden.reducibility,
               "in_flow_knm3h": c_.gas.flow_knm3h, "in_temp_c": c_.gas.temperature_c, "in_ch4_pct": c_.gas.ch4_pct, "in_h2_co": c_.gas.h2_co,
               "inventory_t": float(inv @ th.MW_S) / 1000, "inventory_fe_met_t": float(inv[3] + 3 * inv[4]) * th.FE / 1000,
               "wall_gjh": wt, "heat_bustle_gjh": ht["in"]["Bustle gas sensible"], "heat_top_gjh": ht["out"]["Top gas sensible"], "heat_off_gjh": ht["out"]["Cooling gas offtake"],
               "heat_dri_gjh": ht["out"]["DRI sensible"], "heat_chem_gjh": ht["out"]["Net reaction and drying"]}
        for e in th.ELEMENTS:
            d = cl["elements"][e]
            row.update({f"{e}_in": d["in"], f"{e}_out": d["out"], f"{e}_acc": d["accumulation"], f"{e}_res": d["residual"]})
        for k, s in (("mass_kgh", "mass"), ("energy_mjh", "energy")):
            row.update({f"{s}_in": cl[k]["in"], f"{s}_out": cl[k]["out"], f"{s}_acc": cl[k]["accumulation"], f"{s}_res": cl[k]["residual"]})
        return row

    rows.append(record(0.0, case, b, st, bed.closure(None, st, b, None) if req.state is None else bed.closure(st, st, b, 1.0)))
    snap = lambda t: (fields["t_h"].append(t0 + t), fields["ts_c"].append(np.round(st.ts - 273.15, 1).tolist()), fields["tg_c"].append(np.round(st.tg - 273.15, 1).tolist()),
                      fields["met_pct"].append(np.round(100 * (st.c[:, 3] + 3 * st.c[:, 4]) / (2 * st.c[:, 0] + 3 * st.c[:, 1] + th.WUSTITE_Y * st.c[:, 2] + st.c[:, 3] + 3 * st.c[:, 4]), 2).tolist()))
    snap(0.0)
    cur = case
    for k in range(1, steps + 1):
        t = k * dt
        cur = schedule(case, req.events, t)
        b = boundary(cur, bed.grid)
        try:
            st, inf = bed.advance(st, b, dt)
        except (bd.SolveError, np.linalg.LinAlgError) as exc:
            raise PlantError("events", f"The transient failed at {t0 + t:.2f} h: {exc}", "Use smaller or slower input changes") from exc
        total_sub += inf["substeps"]
        total_rej += inf["rejected"]
        w = inf["worst"]
        if worst is None:
            worst = copy.deepcopy(w)
        else:
            worst["mass_kgh"], worst["energy_mjh"] = max(worst["mass_kgh"], w["mass_kgh"]), max(worst["energy_mjh"], w["energy_mjh"])
            for e in th.ELEMENTS:
                worst["elements"][e] = max(worst["elements"][e], w["elements"][e])
        r = record(t, cur, b, st, inf["last"])
        rows.append(r)
        cum["ore_t"] += r["in_dry_tph"] * dt
        cum["dri_t"] += r["dri_tph"] * dt
        cum["bustle_knm3"] += r["in_flow_knm3h"] * dt
        cum["top_knm3"] += r["top_knm3h"] * dt
        cum["fe_met_t"] += r["dri_tph"] * r["fe_met_pct"] / 100 * dt
        cum["carbon_t"] += r["dri_tph"] * r["carbon_pct"] / 100 * dt
        cum["wall_gj"] += r["wall_gjh"] * dt
        cum["o_removed_t"] += r["o_removed_tph"] * dt
        if k % every == 0 or k == steps:
            snap(t)
    keys = list(rows[0])
    return {"model": "plant-transient", "series": {k: [r[k] for r in rows] for k in keys}, "fields": {**fields, "z_m": bed.grid.z.tolist()}, "totals": cum,
            "radial": radial_report(bed, st), "final": {"product": product(st.c[-1], b.q_solid, charge(cur)), "top_gas": gas_report(outputs(bed, st, b)["top"], st.tg[0], st.p[0])},
            "solver": {"steps": steps, "step_min": dt * 60, "substeps": total_sub, "rejected": total_rej, "worst_residual": worst},
            "events": [e.model_dump() for e in req.events], "resolved_case": cur.model_dump(), "state": save_state(st, t0 + req.duration_h)}


def operating_map(req) -> dict:
    keys = ("met_pct", "carbon_pct", "top_c", "dp_kpa", "utilization_pct", "bed_max_c")
    grid = {k: [] for k in keys}
    ok, st = [], None
    for y in req.y_values:
        rows = {k: [] for k in keys}
        okr = []
        for x in req.x_values:
            try:
                c = set_tag(set_tag(req.case, req.y_tag, y), req.x_tag, x)
                bed, b, st, _ = solve_bed(c, st)
                o = outputs(bed, st, b)
                vals = {"met_pct": o["met_exit"], "carbon_pct": o["carbon"], "top_c": o["top_c"], "dp_kpa": o["dp_kpa"], "bed_max_c": o["bed_max_c"],
                        "utilization_pct": 100 * _oxygen_removed(b, st) / float(o["bustle"][:2].sum())}
                feas = vals["bed_max_c"] <= bed_limit_c(c) and vals["dp_kpa"] <= 95 and vals["met_pct"] >= 92
            except PlantError:
                vals, feas = {k: None for k in keys}, False
            for k in keys:
                rows[k].append(vals[k])
            okr.append(bool(feas))
        for k in keys:
            grid[k].append(rows[k])
        ok.append(okr)
    return {"x_tag": req.x_tag, "y_tag": req.y_tag, "x": req.x_values, "y": req.y_values, "z": grid, "inside_screens": ok,
            "note": "Each point is an independent steady solution. Screens are synthetic: clustering temperature, 95 kPa and 92 % metallization"}
