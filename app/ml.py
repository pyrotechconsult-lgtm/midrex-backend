"""Bounded ridge residual on metallization (master prompt section 6.1)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

ARTIFACT_SCHEMA = "dri-residual/1"
DEFAULT_ARTIFACT = str(Path(__file__).with_name("residual_v1.json"))
FEATURES = ("gas.temperature_c", "gas.nm3_per_t_wet_ore", "feed.pellet_fe_pct", "feed.lump_pct",
            "feed.moisture_pct", "gas.h2_co", "gas.ch4_pct", "feed.reducibility")
BOUND_PP = 0.65
N_BASIS = 12


class ArtifactError(ValueError):
    pass


def features(feed: Any, gas: Any) -> list[float]:
    return [gas.temperature_c, 1000 * gas.flow_knm3h / feed.wet_tph, feed.pellet_fe_pct, feed.lump_pct,
            feed.moisture_pct, gas.h2_co, gas.ch4_pct, feed.reducibility]


def scale(x, lo, hi):
    return (2 * x - lo - hi) / (hi - lo)


def basis(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    z = scale(x, lo, hi)
    one = np.ones(z.shape[:-1] + (1,))
    extra = np.stack([z[..., 0] * z[..., 1], z[..., 0] ** 2, z[..., 3] * z[..., 7]], -1)
    return np.concatenate([one, z, extra], -1)


def validate_artifact(a: dict) -> dict:
    if not isinstance(a, dict) or a.get("schema") != ARTIFACT_SCHEMA:
        raise ArtifactError("unsupported artifact schema")
    if tuple(a.get("features", ())) != FEATURES:
        raise ArtifactError("features are missing, renamed or in the wrong order")
    for key, n in (("low", 8), ("high", 8), ("coefficients", N_BASIS)):
        v = a.get(key)
        if not isinstance(v, list) or len(v) != n or not all(
                isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(q) for q in v):
            raise ArtifactError(f"{key} must hold {n} finite numbers")
    if any(h <= l for l, h in zip(a["low"], a["high"])):
        raise ArtifactError("feature bounds are not increasing")
    if a.get("bound_pp") != BOUND_PP:
        raise ArtifactError("correction bound differs from the engine")
    for key in ("model_version", "origin"):
        if not isinstance(a.get(key), str) or not a[key]:
            raise ArtifactError(f"{key} is missing")
    for key in ("train_count", "test_count", "holdout_mae_pp", "baseline_mae_pp"):
        if not isinstance(a.get(key), (int, float)) or not math.isfinite(a[key]) or a[key] < 0:
            raise ArtifactError(f"{key} is missing or invalid")
    return a


class ResidualModel:
    def __init__(self, artifact: dict):
        self.a = validate_artifact(artifact)
        self.lo, self.hi = np.array(artifact["low"]), np.array(artifact["high"])
        self.beta = np.array(artifact["coefficients"])

    @classmethod
    def load(cls, path: str | None = None) -> "ResidualModel":
        path = path or os.environ.get("RESIDUAL_JSON") or DEFAULT_ARTIFACT
        text = Path(path).read_text(encoding="utf-8")

        def no_const(x):
            raise ArtifactError(f"non-finite constant {x}")
        return cls(json.loads(text, parse_constant=no_const))

    def predict(self, x) -> tuple[np.ndarray, np.ndarray]:
        """Bounded correction in pp and an in-domain mask. Zero outside the domain."""
        x = np.asarray(x, float)
        inside = np.all((x >= self.lo) & (x <= self.hi), axis=-1)
        raw = basis(x, self.lo, self.hi) @ self.beta
        return np.where(inside, np.clip(raw, -BOUND_PP, BOUND_PP), 0.0), inside

    def report(self, feed: Any, gas: Any, requested: bool, physics_pct: float) -> dict:
        x = np.array(features(feed, gas))
        corr, inside = self.predict(x)
        outside = [FEATURES[i] for i in range(8) if not self.lo[i] <= x[i] <= self.hi[i]]
        applied = float(corr) if requested and bool(inside) else 0.0
        mode = "physics_only" if not requested else ("hybrid" if inside else "physics_fallback")
        reasons = []
        if not requested:
            reasons.append("ML correction disabled for this run")
        elif outside:
            reasons.append("Outside the fitted domain: " + ", ".join(outside))
        d2 = None
        if "inv_cov_z" in self.a:
            dz = scale(x, self.lo, self.hi) - np.array(self.a["center_z"])
            d2 = float(dz @ np.array(self.a["inv_cov_z"]) @ dz)
        return {
            "requested": requested, "mode": mode, "applied_pp": applied, "bound_pp": BOUND_PP,
            "raw_physics_met_pct": physics_pct, "in_domain": bool(inside), "outside_features": outside,
            "reasons": reasons, "model_version": self.a["model_version"], "origin": self.a["origin"],
            "limits": {f: {"value": float(v), "low": float(l), "high": float(h)}
                       for f, v, l, h in zip(FEATURES, x, self.lo, self.hi)},
            "distance2": d2, "distance2_p99": self.a.get("distance2_p99"),
            "metrics": {k: self.a.get(k) for k in ("train_count", "test_count", "holdout_mae_pp",
                                                   "holdout_rmse_pp", "baseline_mae_pp", "holdout_outside_domain")},
        }
