"""Create the synthetic demonstration plant: steady periods for calibration and a 72 h log for replay.

python -m tools.make_demo_plant            writes examples/demo_periods.csv and examples/demo_log.csv

The hidden plant is this model with changed kinetics, core size and voidage, a top-gas offset, unmeasured ore
drift and instrument noise. It exists to test the workflow. It is not plant data and says nothing about any site.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.plant import model as m, schema as s, sitework as sw          # noqa: E402

HIDDEN = {"reduction": np.log(0.72), "residue": np.log(1.30), "carburizing": np.log(1.45), "core_area_pct": 4.0, "voidage": -0.018}
OFFSET = -58.0
ROOT = Path(__file__).resolve().parents[1] / "examples"
IN = ["burden.wet_tph", "burden.pellet_fe_pct", "burden.moisture_pct", "burden.diameter_mm", "gas.flow_knm3h", "gas.temperature_c", "gas.h2_co", "gas.ch4_pct",
      "gas.h2o_pct", "gas.co2_pct", "gas.pressure_bara", "lower.cooling_knm3h", "lower.transition_ng_knm3h"]
OUT = list(sw.MEASURED)
NOISE = np.array([0.30, 0.05, 5.0, 1.5, 1.5, 0.35, 0.35, 0.4, 0.15])


def hidden_case():
    return sw.apply(s.PlantCase(), HIDDEN)


def periods(rng):
    base, rows = hidden_case(), []
    mid = np.array([m.get_tag(base, k) for k in IN])
    sd = np.array([10, 0.35, 0.5, 0.7, 9, 11, 0.05, 0.6, 0.35, 0.25, 0.06, 5, 0.6])
    for k in range(14):
        u = mid + sd * np.clip(rng.normal(0, 1, len(IN)), -1.8, 1.8)
        c = base
        for t, v in zip(IN, u):
            c = m.set_tag(c, t, round(float(v), 3))
        bed, b, st, _ = m.solve_bed(c)
        y = sw.measured_vector(bed, st, b) + rng.normal(0, 1, len(OUT)) * NOISE
        y[2] += OFFSET
        rows.append([f"Period {k + 1:02d}", "check" if k in (3, 6, 9, 12) else "fit", *[round(float(v), 3) for v in u], *[round(float(v), 3) for v in y]])
    return rows


def log(rng, hours=72):
    c = hidden_case()
    u = np.array([m.get_tag(c, k) for k in IN])
    bed, b, st, _ = m.solve_bed(c)
    red, rows = 1.0, []
    plan = {8: ("gas.flow_knm3h", 292.0), 18: ("burden.wet_tph", 283.0), 30: ("gas.temperature_c", 912.0), 44: ("gas.ch4_pct", 6.1), 56: ("burden.wet_tph", 270.0), 62: ("gas.temperature_c", 930.0)}
    for h in range(hours + 1):
        if h in plan:
            u[IN.index(plan[h][0])] = plan[h][1]
        red = 1 + 0.94 * (red - 1) + rng.normal(0, 0.012)                 # ore reducibility drifts and is never measured
        v = u + rng.normal(0, 1, len(IN)) * np.array([1.2, .05, .05, 0, 1.0, 1.5, .008, .05, .05, .04, .01, .6, .05])
        if h:
            cc = c
            for t, x in zip(IN, v):
                cc = m.set_tag(cc, t, float(x))
            cc = m.set_tag(cc, "burden.reducibility", float(np.clip(red, 0.7, 1.3)))
            b = m.boundary(cc, bed.grid)
            for _ in range(2):
                st, _i = bed.advance(st, b, 0.5)
        y = sw.measured_vector(bed, st, b)
        lab = h % 2 == 0
        rows.append([h, *[round(float(x), 3) for x in v], round(float(y[0] + rng.normal(0, .25)), 2) if lab else "", round(float(y[1] + rng.normal(0, .04)), 3) if lab else "",
                     round(float(y[2] + OFFSET + rng.normal(0, 4)), 1)])
    return rows


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with open(ROOT / "demo_periods.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "use", *IN, *OUT])
        w.writerows(periods(np.random.default_rng(11)))
    with open(ROOT / "demo_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_h", *IN, "met_pct", "carbon_pct", "top_c"])
        w.writerows(log(np.random.default_rng(23)))
    print("written")
