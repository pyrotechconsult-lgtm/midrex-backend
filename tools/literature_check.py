"""Compare the two-zone bed with three published shaft furnaces.  python -m tools.literature_check

Plants are anonymised. Industry-A: 5.5 m shaft; bustle flows and geometry from Metals 2020, 10, 367 (Tables 2, 3), outlet data from
Materials 2018, 11, 1865 (Table 4). Industry-B: 4.26 m shaft and Industry-C: 4.88 m shaft; data first published in Chem. Eng. J. 104 (2004) 35
and re-tabulated in Materials 2018, 11, 1865 and J. Cleaner Production 427 (2023) 139081.
Items the sources do not give (bustle N2, voidage, moisture, charge temperature, cooling gas, pressure, bulk density) are assumed.
One kinetic set and one gas distribution serve all three; only pellet density, size and operating data differ.
"""
from __future__ import annotations

import numpy as np

from app.plant import bed as bd, geometry as geo, kinetics as kin, model as m, thermo as th, zoned as zn
from app.plant.schema import PlantCase

A = dict(diam=5.5, h=10.0, ht=2.5, hc=5.5, db=2.7, gas=np.array([1.08, .71, .0916, .05, .1981, .02]) * 3600, tb=957.0, pb=2.4, dp=.015, dry=45.54 * 3.6 * .99,
         fe=.67, feo=.005, moist=1.0, cool=80.0, eps=.44, density=3.6,
         obs=dict(dri_tph=119.2, met_pct=93.8, carbon_pct=2.0, top_c=285.0, top_knm3h=193.0, top_H2=40.28, top_CO=19.58, top_H2O=19.03, top_CO2=17.09, top_CH4=2.95))
B = dict(diam=4.26, h=9.75, ht=2.0, hc=4.5, db=2.2, gas=np.array([52.58, 29.97, 4.65, 4.80, 5.0, 3.0]) / 100 * 53863 / 22.414, tb=930.0, pb=2.4, dp=.012, dry=37.3,
         fe=.664, feo=0.0, moist=.5, cool=17.0, eps=.44, density=4.7,
         obs=dict(dri_tph=26.4, met_pct=93.0, carbon_pct=2.0, top_H2=37.0, top_CO=18.9, top_H2O=21.2, top_CO2=14.3))
C = dict(diam=4.88, h=10.0, ht=2.2, hc=5.0, db=2.5, gas=np.array([52.9, 34.7, 5.17, 2.47, 3.65, 1.0]) / 99.89 * 140000 / 22.414, tb=957.0, pb=2.4, dp=.010, dry=138.0,
         fe=.67, feo=.005, moist=1.0, cool=66.0, eps=.48, density=3.4,
         obs=dict(dri_tph=100.0, met_pct=93.7, dry_H2=49.0, dry_CO=23.6, dry_CO2=21.3))
PLANTS = {"A": A, "B": B, "C": C}


def solve(d, **change):
    """change: moist, t_feed_c, load (solids and gas scale separately as load_solids) for sensitivity runs."""
    d = {**d, **{k: v for k, v in change.items() if k in d}}
    p = PlantCase()
    g = geo.make_grid(d["diam"], d["h"], d["ht"], d["hc"], d["db"])
    rho = 2100.0
    fe, feo = d["fe"] * rho / th.FE, d["feo"] * rho / th.MW_S[2]
    hem = (fe - feo) / 2
    c = np.array([hem, 0, feo, 0, 0, 0, rho * d["moist"] / (100 - d["moist"]) / 18.015, (rho * (1 - d["fe"]) - (3 * hem + feo) * th.O) / th.MW_S[7]])
    src, t = np.zeros((g.n, 6)), np.full(g.n, 300.0)
    src[g.i_bustle], t[g.i_bustle] = d["gas"], d["tb"] + 273.15
    src[-1], t[-1] = m.COOLING_GAS * d["cool"] * 1000 / m.NM3, 313.0
    wd = np.zeros(g.n)
    wd[g.i_offtake] = 1 - p.lower.cooling_leak_pct / 100
    lay = tuple(tuple((x.material, x.thickness_mm) for x in z) for z in (p.design.lining_reduction,) * 3)
    rate, layer = kin.density_factors(d["density"])
    q = d["dry"] * 1000 / rho * change.get("load_solids", 1.0)
    b = bd.Boundary(c, change.get("t_feed_c", 25.0) + 273.15, q, src, t, wd, d["pb"], rate, d["dp"], d["eps"], lay, 0.0, 60.0, 303.0, 2.0, .85, layer=layer,
                    core_frac=p.design.core_area_pct / 100, core_gas=p.design.core_gas_ratio, reach=p.design.gas_reach)
    bed = zn.make(g, m.KS, b)
    st, info = bed.steady(b)
    o = m.outputs(bed, st, b)
    y, dry = 100 * o["top"] / o["top"].sum(), 100 * o["top"] / (o["top"].sum() - o["top"][2])
    r = {"dri_tph": o["dri_tph"], "met_pct": o["met_exit"], "carbon_pct": o["carbon"], "top_c": o["top_c"], "top_knm3h": float(o["top"].sum() * m.NM3 / 1000),
         "met_ring": o["met_ring"], "met_core": o["met_core"], "dp_kpa": o["dp_kpa"], "bed_max_c": o["bed_max_c"]}
    return {**r, **{f"top_{s}": float(v) for s, v in zip(th.GAS, y)}, **{f"dry_{s}": float(v) for s, v in zip(th.GAS, dry)}}, info


def compare(which: str) -> dict:
    d = PLANTS[which]
    r, _ = solve(d)
    return {k: {"plant": v, "model": round(r[k], 3), "error": r[k] - v} for k, v in d["obs"].items()}


if __name__ == "__main__":
    for k, d in PLANTS.items():
        r, _ = solve(d)
        print(f"Industry-{k}   ring {r['met_ring']:.1f} %, core {r['met_core']:.1f} %, top gas {r['top_c']:.0f} degC, pressure drop {r['dp_kpa']:.0f} kPa")
        for n, v in d["obs"].items():
            print(f"  {n:12s} plant {v:8.2f}  model {r[n]:8.2f}  error {r[n] - v:+7.2f}")
    base = solve(A)[0]["top_c"]
    print("Top gas sensitivity, Industry-A:", {n: round(solve(A, **c)[0]["top_c"] - base) for n, c in (("moisture 1 to 3 %", {"moist": 3.0}), ("charge at -10 degC", {"t_feed_c": -10.0}))})
