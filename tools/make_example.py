"""Write the frontend's clearly labelled offline example.  python tools/make_example.py ../midrex-frontend/public/example.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import main                                                     # noqa: E402
from app.plant import model as m, schema as s                            # noqa: E402
from app.schema import RunRequest                                        # noqa: E402


def r5(x):
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: r5(v) for k, v in x.items()}
    if isinstance(x, list):
        return [r5(v) for v in x]
    return x


if __name__ == "__main__":
    case = s.PlantCase()
    st = main.clean(m.steady_run(case))
    solved = s.PlantCase.model_validate(st["resolved_case"])
    ev = [s.Event(at_h=1.0, tag="gas.flow_knm3h", value=298.0), s.Event(at_h=4.0, tag="burden.reducibility", value=0.85, ramp_min=30.0)]
    tr = main.clean(m.transient_run(s.TransientRequest(case=solved, events=ev, duration_h=12.0, step_min=10.0)))
    st.pop("state"), tr.pop("state")
    out = {"saved_example": True, "options": main.options(), "thermo": main.plant_thermo(), "steady": st, "transient": tr, "benchmark": main.run(RunRequest(), None)}
    Path(sys.argv[1]).write_text(json.dumps(r5(main.clean(out)), separators=(",", ":")), encoding="utf-8")
