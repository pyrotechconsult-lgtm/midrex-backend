"""Authenticated site routes. A shared key is a minimum; put site SSO in front for real use."""
from __future__ import annotations

import hmac
import os
from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import Field

from ..schema import Strict
from .contract import TAGS, Batch, Mapping, map_csv, validate
from .store import Store


class Decision(Strict):
    advice_snapshot: str = Field(min_length=4, max_length=64)
    decision: Literal["accepted", "rejected", "deferred"]
    reason: str = Field(min_length=3, max_length=500)
    operator: str = Field(min_length=2, max_length=80)


class CsvIn(Strict):
    csv_text: str = Field(max_length=2_000_000)
    mapping: Mapping
    receipt_utc: str


def build(key: str, path: str) -> APIRouter:
    store = Store(path)

    def auth(x_api_key: str = Header(default="")):
        if not hmac.compare_digest(x_api_key.encode(), key.encode()):
            raise HTTPException(401, "Missing or wrong X-API-Key")

    r = APIRouter(prefix="/site/v1", dependencies=[Depends(auth)], tags=["site (read-only edition)"])

    @r.get("/tags")
    def tags():
        return {t: dict(zip(("unit", "basis", "low", "high", "required", "stale_min"), v)) for t, v in TAGS.items()}

    @r.post("/telemetry")
    def telemetry(batch: Batch):
        raw = store.add("raw", batch.model_dump())
        rep = validate(batch)
        return {"raw": raw, "validated": store.add("validated", {**rep, "raw_snapshot": raw["snapshot"]}), "report": rep}

    @r.post("/telemetry/map-csv")
    def mapped(body: CsvIn):
        try:
            return map_csv(body.csv_text, body.mapping, body.receipt_utc)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @r.get("/history/{layer}")
    def history(layer: Literal["raw", "validated", "reconciled", "estimated", "predicted", "decision"], limit: int = Query(default=50, ge=1, le=500)):
        return {"layer": layer, "rows": store.list(layer, limit)}

    @r.post("/decisions")
    def decide(d: Decision):
        return {"recorded": store.add("decision", d.model_dump(), actor=d.operator), "note": "Recorded only. No equipment action follows from this entry"}

    return r


def configured():
    key = os.environ.get("SITE_API_KEY", "")
    if len(key) < 16:
        return None
    return build(key, os.environ.get("SITE_DB", "site_log.sqlite3"))
