"""Solve every preset from a cold guess and store the converged beds as warm starts."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.plant import geometry as geo, model as m, schema as s          # noqa: E402

if __name__ == "__main__":
    if m.WARM.exists():
        m.WARM.unlink()
    out = {}
    for name in geo.PRESETS:
        for mode, tag in (("CDRI", "C"), ("HDRI", "H")):
            case = s.preset_case(name)
            case.lower.mode = mode
            bed, b, st, info = m.solve_bed(case)
            for zone, q in (("ann", st.ann), ("core", st.core)):
                out[f"{name}_{tag}_{zone}"] = np.hstack([q.c, q.ts[:, None], q.g, q.tg[:, None], q.p[:, None], q.uw[:, None]])
            o = m.outputs(bed, st, b)
            print(f"{name:6s} {mode} met {o['met_exit']:.2f} C {o['carbon']:.2f} top {o['top_c']:.0f} dP {o['dp_kpa']:.0f} bed {o['bed_max_c']:.0f} ring {o['met_ring']:.1f} core {o['met_core']:.1f} newton {info['newton_iterations']}")
    np.savez_compressed(m.WARM, **out)
