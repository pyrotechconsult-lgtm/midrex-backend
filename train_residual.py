"""Offline ridge trainer for the bounded metallization residual.

  python train_residual.py                         reproduce the shipped synthetic artifact
  python train_residual.py --csv aligned.csv --out my_residual.json

The CSV holds aligned steady records. residual = lab_met_pct - physics-only prediction.
Load a new artifact with RESIDUAL_JSON=/path/my_residual.json and restart the service.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from app import ml, shaft
from app.schema import Feed, Gas

LAMBDA = 0.5


def fit(x: np.ndarray, y: np.ndarray, n_train: int, origin: str, version: str) -> dict:
    lo, hi = x[:n_train].min(0), x[:n_train].max(0)
    if np.any(hi - lo < 1e-9):
        bad = [ml.FEATURES[i] for i in np.where(hi - lo < 1e-9)[0]]
        raise SystemExit(f"Insufficient variance in: {', '.join(bad)}")
    xb = ml.basis(x, lo, hi)
    a = xb[:n_train]
    beta = np.linalg.solve(a.T @ a + LAMBDA * np.eye(a.shape[1]), a.T @ y[:n_train])
    pred = np.clip(xb[n_train:] @ beta, -ml.BOUND_PP, ml.BOUND_PP)
    test = y[n_train:]
    outside = int(np.any((x[n_train:] < lo) | (x[n_train:] > hi), axis=1).sum())
    z = ml.scale(x[:n_train], lo, hi)
    cov = np.cov(z.T) + 1e-6 * np.eye(z.shape[1])
    d2 = np.einsum("ij,jk,ik->i", z - z.mean(0), np.linalg.inv(cov), z - z.mean(0))
    return {
        "schema": ml.ARTIFACT_SCHEMA, "model_version": version, "origin": origin,
        "features": list(ml.FEATURES), "low": lo.tolist(), "high": hi.tolist(),
        "coefficients": beta.tolist(), "bound_pp": ml.BOUND_PP, "ridge_lambda": LAMBDA,
        "train_count": int(n_train), "test_count": int(len(test)),
        "holdout_mae_pp": float(np.abs(pred - test).mean()),
        "holdout_rmse_pp": float(np.sqrt(((pred - test) ** 2).mean())),
        "baseline_mae_pp": float(np.abs(test).mean()), "holdout_outside_domain": outside,
        "center_z": z.mean(0).tolist(), "inv_cov_z": np.linalg.inv(cov).tolist(),
        "distance2_p99": float(np.quantile(d2, 0.99)),
    }


def synthetic() -> dict:
    rng = np.random.default_rng(482)
    lo = np.array([875, 1150, 65.5, 0, 0, 1.15, 1.8, 0.86])
    hi = np.array([980, 1680, 69, 25, 2.5, 2.1, 5.5, 1.12])
    x = np.column_stack([rng.uniform(a, b, 800) for a, b in zip(lo, hi)])
    z = (2 * x - lo - hi) / (hi - lo)
    y = (-0.22 + 0.15 * z[:, 0] - 0.09 * z[:, 3] - 0.12 * z[:, 4] + 0.09 * z[:, 0] * z[:, 1]
         - 0.12 * z[:, 0] ** 2 + rng.normal(0, 0.07, 800))
    return fit(x, y, 640, "synthetic software fixture (seed 482); no plant data", "residual-synthetic-1.0.0")


def from_csv(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) < 60:
        raise SystemExit(f"{len(rows)} records found; at least 60 aligned steady records are needed")
    need = ["timestamp", "lab_met_pct"] + [f"feed.{k}" for k in Feed.model_fields] + [f"gas.{k}" for k in Gas.model_fields]
    missing = [c for c in need if c not in rows[0]]
    unknown = [c for c in rows[0] if c not in need]
    if missing or unknown:
        raise SystemExit(f"Column mismatch. Missing: {missing}. Unknown: {unknown}")
    x, y, last = [], [], None
    for i, row in enumerate(rows, start=2):
        if any(row[c] is None or not row[c].strip() for c in need):
            raise SystemExit(f"Line {i}: blank input")
        ts = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
        if ts.tzinfo is None:
            raise SystemExit(f"Line {i}: timestamp needs a time-zone offset")
        if last is not None and ts <= last:
            raise SystemExit(f"Line {i}: timestamps must be unique and increasing")
        last = ts
        try:
            feed = Feed(**{k: float(row[f"feed.{k}"]) for k in Feed.model_fields})
            gas = Gas(**{k: float(row[f"gas.{k}"]) for k in Gas.model_fields})
            lab = float(row["lab_met_pct"])
            if not (math.isfinite(lab) and 45 <= lab <= 100):
                raise ValueError("lab_met_pct outside 45-100")
            fb = shaft.feed_basis(feed)
            inlet = shaft.inlet_gas_kmolh(gas.flow_knm3h, gas.h2_co, gas.ch4_pct, gas.h2o_pct, gas.co2_pct, gas.n2_pct)
            phys = shaft.steady_quality(feed, fb, inlet, gas.temperature_c, gas.h2_co)
        except ValueError as exc:
            raise SystemExit(f"Line {i}: {exc}") from exc
        if not bool(phys["valid"]):
            raise SystemExit(f"Line {i}: nonpositive reducing driving force")
        x.append(ml.features(feed, gas))
        y.append(lab - float(phys["met_physics_pct"]))
    n_train = int(0.8 * len(x))
    return fit(np.array(x), np.array(y), n_train, f"CSV {path.name}, ordered 80/20 split", "residual-site-candidate")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path(ml.DEFAULT_ARTIFACT))
    args = ap.parse_args()
    if args.csv and args.out == Path(ml.DEFAULT_ARTIFACT):
        raise SystemExit("Choose --out for a site artifact; the shipped fixture is not overwritten")
    art = from_csv(args.csv) if args.csv else synthetic()
    ml.validate_artifact(art)
    args.out.write_text(json.dumps(art, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}  holdout MAE {art['holdout_mae_pp']:.4f} pp, zero-correction {art['baseline_mae_pp']:.4f} pp", file=sys.stderr)


if __name__ == "__main__":
    main()
