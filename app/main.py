"""FastAPI service. Synthetic simulator: no route writes to equipment."""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Annotated, Literal

import numpy as np
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import Field

from . import API_VERSION, __version__, control, shaft
from .ml import ResidualModel
from .plant import PLANT_MODEL_VERSION, estimation, geometry, literature, model as plant, refractory, sitework, supervisory, thermo
from .plant import schema as ps
from .schema import RunRequest, Strict
from .site import routes as site_routes

log = logging.getLogger("dri")
MODE = "synthetic simulation"
MAX_BODY = 1_500_000
SLOTS = threading.BoundedSemaphore(int(os.environ.get("MAX_PARALLEL_RUNS", "2")))
RESIDUAL = ResidualModel.load()

app = FastAPI(title="DRI shaft digital twin API", version=__version__,
              description="Synthetic simulator for a gas-based moving-bed DRI shaft. Advisory output only; no equipment writes.")
ORIGINS = [o.strip().rstrip("/") for o in os.environ.get("CORS_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080").split(",") if o.strip()]
if "*" in ORIGINS:
    raise RuntimeError("CORS_ORIGINS must list exact origins; '*' is not accepted")
app.add_middleware(GZipMiddleware, minimum_size=1500)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type", "X-API-Key"],
                   expose_headers=["X-API-Version", "X-Compute-Ms"])


def clean(x):
    """NumPy to plain JSON values; non-finite numbers become null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items() if k != "_objects"}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def error(status: int, code: str, issues: list[dict]) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "issues": issues}}, status_code=status, headers={"X-API-Version": API_VERSION})


@app.middleware("http")
async def guard(request: Request, call_next):
    size = request.headers.get("content-length")
    if size and size.isdigit() and int(size) > MAX_BODY:
        return error(413, "body_too_large", [{"field": "body", "reason": f"Request exceeds {MAX_BODY} bytes", "action": "Shorten the request"}])
    t = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-API-Version"] = API_VERSION
    resp.headers["X-Compute-Ms"] = f"{1000 * (time.perf_counter() - t):.0f}"
    return resp


@app.exception_handler(RequestValidationError)
async def bad_request(_r: Request, exc: RequestValidationError):
    issues = [{"field": ".".join(str(p) for p in e["loc"] if p != "body") or "body", "reason": e["msg"],
               "action": "Remove this field" if e["type"] == "extra_forbidden" else "Correct the value and send again"} for e in exc.errors()[:20]]
    return error(422, "invalid_input", issues)


@app.exception_handler(shaft.ModelError)
@app.exception_handler(plant.PlantError)
async def infeasible(_r: Request, exc):
    return error(422, "infeasible", [{"field": exc.field, "reason": exc.reason, "action": exc.action}])


@app.exception_handler(Exception)
async def unexpected(_r: Request, exc: Exception):
    log.exception("unhandled %s", type(exc).__name__)
    return error(500, "internal", [{"field": "server", "reason": "Unexpected failure; inputs were not logged", "action": "Retry, then report the time of the request"}])


class Busy(Exception):
    pass


@app.exception_handler(Busy)
async def busy(_r: Request, _e: Busy):
    resp = error(429, "busy", [{"field": "server", "reason": "All compute slots are in use", "action": "Retry in a few seconds"}])
    resp.headers["Retry-After"] = "3"
    return resp


def slot():
    if not SLOTS.acquire(timeout=float(os.environ.get("QUEUE_SECONDS", "8"))):
        raise Busy
    try:
        yield
    finally:
        SLOTS.release()


Slot = Annotated[None, Depends(slot)]


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "api_version": API_VERSION, "mode": MODE, "residual_model": RESIDUAL.a["model_version"],
            "models": {"benchmark": shaft.BENCHMARK_VERSION, "plant": PLANT_MODEL_VERSION}, "equipment_writes": False, "site_edition": SITE is not None}


@app.get("/api/v1/defaults")
def defaults():
    return RunRequest().model_dump()


@app.post("/api/v1/run")
def run(req: RunRequest, _s: Slot):
    """Reference demonstration: balances, bounded ML residual and two-move MPC."""
    return clean({"version": __version__, "model": shaft.BENCHMARK_VERSION, "mode": MODE, "inputs": req.model_dump(), **control.run(req, RESIDUAL)})


# ---- plant model ---------------------------------------------------------------------------
@app.get("/api/v1/plant/options")
def options():
    """Presets, materials, default case and input metadata for the operator desk."""
    def meta(cls):
        out = {}
        for n, f in cls.model_fields.items():
            lim = {type(m).__name__.lower(): getattr(m, type(m).__name__.lower()) for m in f.metadata if type(m).__name__ in ("Ge", "Le")}
            extra = f.json_schema_extra if isinstance(f.json_schema_extra, dict) else {}
            if lim and extra:
                out[n] = {"min": lim.get("ge"), "max": lim.get("le"), "unit": extra.get("unit"), "text": (f.description or "").split(" [")[0]}
        return out
    return {"presets": {k: {"label": v["label"], "capacity_mtpa": v["capacity_mtpa"], "case": ps.preset_case(k).model_dump()} for k, v in geometry.PRESETS.items()},
            "materials": {k: {"label": v["label"], "limit_c": v["limit_c"], "k": v["k"], "rho": v["rho"], "cp": v["cp"]} for k, v in refractory.MATERIALS.items()},
            "default": ps.PlantCase().model_dump(),
            "fields": {"design": meta(ps.Design), "burden": meta(ps.Burden), "gas": meta(ps.BustleGas), "lower": meta(ps.Lower), "loop": meta(ps.Loop), "economics": meta(ps.Economics), "site": meta(ps.SiteFit)},
            "calibration": {"measured": {k: {"label": v[0], "unit": v[1], "sigma": v[2]} for k, v in sitework.MEASURED.items()},
                            "parameters": {k: {"label": v[0], "prior_sd": v[1], "kind": v[2]} for k, v in sitework.PARAMS.items()},
                            "default_parameters": ps.CalibrateRequest.model_fields["parameters"].default, "tags": list(ps.Tag.__args__)},
            "optimiser": {"moves": {k: {"label": v[0], "unit": v[1]} for k, v in sitework.MV.items()}, "limits": ps.Limits().model_dump()},
            "literature": literature.load(),
            "note": "Size classes follow published diameters and capacities; heights, cones and linings are engineering estimates"}


@app.post("/api/v1/plant/steady")
def plant_steady(case: ps.PlantCase, _s: Slot):
    return clean({"version": __version__, "model_version": PLANT_MODEL_VERSION, "mode": MODE, **plant.steady_run(case)})


@app.post("/api/v1/plant/transient")
def plant_transient(req: ps.TransientRequest, _s: Slot):
    return clean({"version": __version__, "model_version": PLANT_MODEL_VERSION, "mode": MODE, **plant.transient_run(req)})


@app.post("/api/v1/plant/map")
def plant_map(req: ps.MapRequest, _s: Slot):
    return clean(plant.operating_map(req))


@app.post("/api/v1/plant/supervisory")
def plant_supervisory(req: ps.SupervisoryRequest, _s: Slot):
    return clean({"version": __version__, "model_version": PLANT_MODEL_VERSION, "mode": MODE, **supervisory.run(req)})


@app.post("/api/v1/plant/calibrate")
def plant_calibrate(req: ps.CalibrateRequest, _s: Slot):
    """Fit site factors to steady operating periods and judge them on held-out periods."""
    return clean({"version": __version__, "model_version": PLANT_MODEL_VERSION, "mode": MODE, **sitework.calibrate(req)})


@app.post("/api/v1/plant/replay")
def plant_replay(req: ps.ReplayRequest, _s: Slot):
    """Drive the dynamic bed with a plant log and score it against laboratory results."""
    return clean({"version": __version__, "model_version": PLANT_MODEL_VERSION, "mode": MODE, **sitework.replay(req)})


@app.post("/api/v1/plant/optimise")
def plant_optimise(req: ps.OptimiseRequest, _s: Slot):
    """Steady set-points for best margin, cost or output inside the entered limits. Advisory only."""
    return clean({"version": __version__, "model_version": PLANT_MODEL_VERSION, "mode": MODE, **sitework.optimise(req)})


class CompareRequest(Strict):
    cases: Annotated[list[ps.PlantCase], Field(min_length=2, max_length=4)]
    names: Annotated[list[Annotated[str, Field(max_length=40)]], Field(min_length=2, max_length=4)]


@app.post("/api/v1/plant/compare")
def plant_compare(req: CompareRequest, _s: Slot):
    out = []
    for n, c in zip(req.names, req.cases):
        try:
            r = plant.steady_run(c, detail=False)
            out.append({"name": n, "kpi": r["kpi"], "product": r["product"], "cost": r["economics"]["cost_per_t"], "co2": r["economics"]["co2"], "alarms": r["alarms"]})
        except plant.PlantError as exc:
            out.append({"name": n, "error": exc.reason})
    return clean({"cases": out})


class WarmupRequest(Strict):
    layers: Annotated[list[ps.Layer], Field(min_length=2, max_length=6)]
    inner_diameter_m: float = Field(default=6.5, ge=1, le=10)
    gas_c: float = Field(default=880, ge=50, le=1100)
    wear_mm: float = Field(default=0, ge=0, le=200)
    ambient_c: float = Field(default=30, ge=-30, le=55)
    wind_ms: float = Field(default=2, ge=0, le=20)
    emissivity: float = Field(default=0.85, ge=0.1, le=1)
    hours: float = Field(default=72, ge=6, le=240)


@app.post("/api/v1/plant/lining-warmup")
def lining_warmup(q: WarmupRequest, _s: Slot):
    if q.layers[0].thickness_mm - q.wear_mm < 5:
        raise plant.PlantError("wear_mm", "Wear leaves less than 5 mm of hot face", "Reduce wear")
    lay = [(l.material, l.thickness_mm) for l in q.layers]
    r = refractory.warmup(q.gas_c, q.inner_diameter_m / 2, lay, q.wear_mm, 60.0, q.ambient_c, q.wind_ms, q.emissivity, q.hours)
    s = refractory.solve_wall(q.gas_c, q.inner_diameter_m / 2, lay, q.wear_mm, 60.0, q.ambient_c, q.wind_ms, q.emissivity)
    keep = np.unique(np.linspace(0, len(r["hours"]) - 1, 13).astype(int))
    return clean({**{k: v for k, v in r.items() if k != "temps_c"}, "shell_c": r["temps_c"][:, -1], "hot_c": r["temps_c"][:, 0],
                  "snapshots": [{"hour": r["hours"][i], "temps_c": r["temps_c"][i]} for i in keep], "steady_interfaces_c": s["temps_c"][:, 0], "steady_radii_m": s["radii_m"][:, 0]})


class ReconcileRequest(Strict):
    case: ps.PlantCase = Field(default_factory=ps.PlantCase)
    seed: int = Field(default=3, ge=0, le=10 ** 6)
    gross_stream: Literal[tuple(estimation.VAR)] | None = None          # type: ignore[valid-type]
    gross_pct: float = Field(default=20, ge=-60, le=60)


@app.post("/api/v1/plant/reconcile")
def plant_reconcile(q: ReconcileRequest, _s: Slot):
    return clean(estimation.reconcile(q.case, q.seed, q.gross_stream, q.gross_pct))


class EstimateRequest(Strict):
    hours: float = Field(default=24, ge=6, le=48)
    lab_delay_min: float = Field(default=90, ge=15, le=480)
    lab_every_min: float = Field(default=120, ge=30, le=720)
    reducibility_drift: float = Field(default=-0.10, ge=-0.2, le=0.15)
    seed: int = Field(default=5, ge=0, le=10 ** 6)
    freeze_from_h: float | None = Field(default=None, ge=1, le=47)


@app.post("/api/v1/plant/estimate")
def plant_estimate(q: EstimateRequest, _s: Slot):
    return clean(estimation.estimate(q.hours, q.lab_delay_min, q.lab_every_min, q.reducibility_drift, q.seed, q.freeze_from_h))


@app.get("/api/v1/plant/thermo")
def plant_thermo():
    """Equilibrium curves and reaction enthalpies used by the kinetic model."""
    t = np.arange(400.0, 1101.0, 20.0) + 273.15
    lk = thermo.ln_k(t)
    ox = lambda n: 100 / (1 + np.exp(-lk[n]))
    low = t < 843.15
    hide = lambda v, m: [None if q else float(x) for x, q in zip(v, m)]
    return clean({"temp_c": t - 273.15,
                  "h2o_pct": {"Fe3O4/FeO": hide(ox("MW_H2"), low), "FeO/Fe": hide(ox("WF_H2"), low), "Fe3O4/Fe": hide(ox("MF_H2"), ~low)},
                  "co2_pct": {"Fe3O4/FeO": hide(ox("MW_CO"), low), "FeO/Fe": hide(ox("WF_CO"), low), "Fe3O4/Fe": hide(ox("MF_CO"), ~low)},
                  "log10_k": {n: lk[n] / math.log(10) for n in ("WGS", "SMR", "CRACK", "BOUD", "WF_H2", "WF_CO", "MW_H2", "MW_CO")},
                  "enthalpy_kj_mol": {"298 K": dict(zip(thermo.REACTIONS, thermo.reaction_enthalpy(298.15))), "1173 K": dict(zip(thermo.REACTIONS, thermo.reaction_enthalpy(1173.15)))},
                  "kinetics": {k: v for k, v in vars(plant.KS).items() if k != "extras"}})


SITE = site_routes.configured()
if SITE is not None:
    app.include_router(SITE)
