"""Store the published-plant comparison shown on the evidence page.  python -m tools.build_literature"""
import json

import numpy as np

from app.plant import literature as lit
from tools import literature_check as lc

# results of other published models for the same plants, as tabulated in Materials 2018, 11, 1094 (Table 3) and 11, 1865 (Table 4)
OTHERS = {"A": {"2D grain model, 2018": dict(met_pct=94.0, carbon_pct=2.2, top_c=284, top_CH4=3.91), "Two-zone flowsheet model, 2018": dict(met_pct=93.9, carbon_pct=2.3, top_c=312, top_CH4=4.19)},
          "B": {"2D grain model, 2018": dict(met_pct=95.3, carbon_pct=0.91, top_c=285), "Two-zone flowsheet model, 2018": dict(met_pct=93.0, carbon_pct=1.8, top_c=417),
                "1D three-zone model, 2015": dict(met_pct=90.0, carbon_pct=1.42, top_c=474)}}
V1 = {"A": dict(met_pct=93.3, carbon_pct=2.0, top_c=403, top_CH4=5.3), "B": dict(met_pct=99.1, carbon_pct=1.8, top_c=484)}
LABEL = {"A": "Industry-A, 5.5 m, 119 t/h", "B": "Industry-B, 4.26 m, 26 t/h", "C": "Industry-C, 4.88 m, 100 t/h"}

if __name__ == "__main__":
    out = {"plants": {}}
    for k, d in lc.PLANTS.items():
        r, _ = lc.solve(d)
        out["plants"][k] = {"label": LABEL[k], "plant": d["obs"], "model": {n: round(float(r[n]), 3) for n in [*d["obs"], "met_ring", "met_core", "top_c", "top_CH4"]}, "others": OTHERS.get(k, {}), "version_1": V1.get(k)}
    loads = [0.5, 0.7, 0.8, 0.9, 1.0, 1.1]
    curve = [round(float(lc.solve(lc.C, load_solids=f)[0]["met_pct"]), 2) for f in loads]
    out["load_curve"] = {"tph": [100 * f for f in loads], "two_zone": curve, "one_column_published": [100, 100, 99.2, 97.5, 93.8, 91.5], "source": "Chem. Eng. J. 104 (2004) 35, one-column model with plant-specific constants"}
    a = lc.solve(lc.A)[0]["top_c"]
    out["top_gas_sensitivity"] = {"base_c": round(a, 1), "moisture_1_to_3_pct_k": round(lc.solve(lc.A, moist=3.0)[0]["top_c"] - a, 1), "charge_at_minus_10_c_k": round(lc.solve(lc.A, t_feed_c=-10.0)[0]["top_c"] - a, 1)}
    out["blind"] = {"note": "Metallization error on a plant left out of the fit, percentage points", "rows": [["Industry-B, fitted on A", 2.63], ["Industry-C, fitted on A", 2.29], ["Industry-B, fitted on A and C", 3.34], ["Industry-C, fitted on A and B", 2.17]]}
    lit.FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["plants"]["A"]["model"]), curve, out["top_gas_sensitivity"])
