"""Tag dictionary, record validation and explicit CSV mapping."""
from __future__ import annotations

import csv
import io
import math
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import Field, model_validator

from ..schema import Strict

# tag: (unit, basis, low, high, required for a balance, stale after minutes)
TAGS = {
    "charge.wet_feed_tph": ("t/h", "wet", 0, 700, True, 30), "charge.lump_share": ("%", "dry", 0, 100, True, 1440),
    "charge.moisture_pct": ("%", "wet", 0, 12, True, 720), "charge.FeT_dry": ("%", "dry", 50, 72, True, 1440),
    "charge.FeO_dry": ("%", "dry", 0, 15, True, 1440), "charge.coating_kg_t": ("kg/t", "dry", 0, 10, False, 240),
    "bustle.flow_knm3h": ("kNm3/h", "wet", 0, 800, True, 15), "bustle.T_C": ("degC", "-", 0, 1150, True, 15), "bustle.P_bara": ("bar", "abs", 0.9, 10, True, 15),
    "bustle.H2_pct": ("%", "wet", 0, 100, True, 30), "bustle.CO_pct": ("%", "wet", 0, 100, True, 30), "bustle.CO2_pct": ("%", "wet", 0, 100, True, 30),
    "bustle.H2O_pct": ("%", "wet", 0, 100, True, 30), "bustle.CH4_pct": ("%", "wet", 0, 100, True, 30), "bustle.N2_pct": ("%", "wet", 0, 100, True, 30),
    "shaft.dp_kpa": ("kPa", "diff", 0, 400, True, 15), "shaft.bed_max_C": ("degC", "-", 0, 1100, False, 15), "shaft.shell_max_C": ("degC", "-", -20, 500, False, 240),
    "top.T_C": ("degC", "-", 0, 800, True, 15), "top.flow_knm3h": ("kNm3/h", "wet", 0, 900, False, 15), "top.CO2_pct": ("%", "dry", 0, 100, False, 30),
    "product.DRI_tph": ("t/h", "-", 0, 500, False, 60), "product.Fe_met_pct": ("%", "-", 0, 100, False, 480), "product.Fe_total_pct": ("%", "-", 0, 100, False, 480),
    "product.carbon_pct": ("%", "-", 0, 6, False, 480), "product.T_C": ("degC", "-", 0, 850, False, 60),
}


class Record(Strict):
    tag: str
    event_utc: str
    receipt_utc: str
    value: float | None
    unit: str
    basis: str = "-"
    quality: Literal["good", "uncertain", "bad"] = "good"
    sigma: float | None = Field(default=None, ge=0)
    source: str = Field(min_length=1, max_length=120)
    calibration_id: str | None = Field(default=None, max_length=60)
    lab_sample_utc: str | None = None
    lab_published_utc: str | None = None


class Batch(Strict):
    as_of_utc: str
    records: list[Record] = Field(min_length=1, max_length=5000)


class MapRow(Strict):
    column: str
    tag: str
    scale: float = 1.0
    offset: float = 0.0
    unit: str
    basis: str = "-"
    kind: Literal["rate", "average", "integrated"]
    hours: float | None = Field(default=None, gt=0, description="Integration period, required for integrated quantities")
    required: bool = True

    @model_validator(mode="after")
    def _k(self):
        if self.kind == "integrated" and self.hours is None:
            raise ValueError("integrated columns need the integration period in hours")
        return self


class Mapping(Strict):
    timestamp_column: str
    source: str
    rows: list[MapRow] = Field(min_length=1, max_length=200)


def utc(text: str) -> datetime:
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("timestamp has no time-zone offset")
    return t.astimezone(timezone.utc)


def validate(batch: Batch) -> dict:
    """Quality report per tag. Raw values are never altered; zero is a measurement, null is missing."""
    asof = utc(batch.as_of_utc)
    issues, latest = [], {}

    def flag(i, r, reason, action):
        issues.append({"index": i, "tag": r.tag, "reason": reason, "action": action})
    hist: dict = {}
    for i, r in enumerate(batch.records):
        if r.tag not in TAGS:
            flag(i, r, "unknown tag", "Add it to the approved data dictionary or remove it")
            continue
        unit, basis, lo, hi, _req, stale = TAGS[r.tag]
        try:
            ev, rc = utc(r.event_utc), utc(r.receipt_utc)
        except ValueError as exc:
            flag(i, r, str(exc), "Send ISO 8601 with an offset")
            continue
        bad = False
        if r.unit != unit or r.basis != basis:
            flag(i, r, f"unit or basis is {r.unit}/{r.basis}, expected {unit}/{basis}", "Convert at the source mapping")
            bad = True
        if rc < ev:
            flag(i, r, "receipt precedes the event", "Check clock synchronization")
            bad = True
        if ev > asof:
            flag(i, r, "event is after the as-of time", "Future data cannot support this decision")
            continue
        if rc > asof or (r.lab_published_utc and utc(r.lab_published_utc) > asof):
            flag(i, r, "not yet available at the as-of time", "Wait for publication")
            continue
        if r.value is None:
            flag(i, r, "missing value", "Leave null; do not substitute zero")
            continue
        if not math.isfinite(r.value) or not lo <= r.value <= hi:
            flag(i, r, f"value {r.value:g} outside {lo:g} to {hi:g} {unit}", "Check the instrument")
            bad = True
        if r.quality != "good":
            flag(i, r, f"source quality is {r.quality}", "Repair or replace the signal")
            bad = True
        if asof - ev > timedelta(minutes=stale):
            flag(i, r, f"older than {stale} min", "Obtain a fresh value")
            bad = True
        hist.setdefault(r.tag, []).append((ev, r.value))
        if not bad and (r.tag not in latest or ev > latest[r.tag][0]):
            latest[r.tag] = (ev, r.value)
    for tag, h in hist.items():
        v = [x for _, x in sorted(h)]
        if len(v) >= 6 and max(v[-6:]) - min(v[-6:]) == 0 and tag.startswith(("bustle.", "top.T", "shaft.dp")):
            issues.append({"index": None, "tag": tag, "reason": "frozen for the last six samples", "action": "Check the transmitter"})
            latest.pop(tag, None)
    missing = [t for t, m in TAGS.items() if m[4] and t not in latest]
    gas = [latest.get(f"bustle.{g}_pct", (0, None))[1] for g in ("H2", "CO", "CO2", "H2O", "CH4", "N2")]
    closure = sum(gas) if all(g is not None for g in gas) else None
    if closure is not None and abs(closure - 100) > 1.5:
        issues.append({"index": None, "tag": "bustle", "reason": f"wet gas analysis sums to {closure:.2f} %", "action": "Correct the analyser; it is not rescaled"})
        missing.append("bustle gas analysis closure")
    return {"as_of_utc": asof.isoformat(), "accepted": {t: {"value": v, "event_utc": e.isoformat(), "unit": TAGS[t][0]} for t, (e, v) in latest.items()},
            "issues": issues, "missing_required": missing, "usable_for_advice": not missing, "wet_gas_sum_pct": closure}


def map_csv(text: str, mapping: Mapping, receipt_utc: str) -> dict:
    """Convert a CSV into tag records with an explicit mapping. Unmapped columns are listed, never guessed."""
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise ValueError("the CSV has no data rows")
    head = list(rows[0])
    absent = [r.column for r in mapping.rows if r.column not in head] + ([mapping.timestamp_column] if mapping.timestamp_column not in head else [])
    if absent:
        raise ValueError(f"mapped columns not found: {', '.join(absent)}")
    out = []
    for line, row in enumerate(rows, start=2):
        for m in mapping.rows:
            raw = (row[m.column] or "").strip()
            if raw == "":
                if m.required:
                    raise ValueError(f"line {line}: required column {m.column} is blank")
                val = None
            else:
                val = float(raw) * m.scale + m.offset
                if m.kind == "integrated":
                    val /= m.hours
            out.append(Record(tag=m.tag, event_utc=row[mapping.timestamp_column], receipt_utc=receipt_utc, value=val, unit=m.unit, basis=m.basis, source=mapping.source))
    return {"records": [r.model_dump() for r in out], "unmapped_columns": [c for c in head if c != mapping.timestamp_column and c not in {r.column for r in mapping.rows}]}
