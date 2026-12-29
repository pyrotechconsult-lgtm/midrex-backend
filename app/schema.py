"""Strict validation schemas for the reference demonstration (master prompt section 3)."""
from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    """Unknown keys, strings-as-numbers and non-finite values are rejected."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def num(lo: float, hi: float, default: float, unit: str, text: str):
    return Field(default=default, ge=lo, le=hi, description=f"{text} [{unit}]",
                 json_schema_extra={"unit": unit})


class Feed(Strict):
    wet_tph: float = num(180, 280, 238, "t/h wet", "Wet ore charge")
    pellet_fe_pct: float = num(63, 69.5, 67.4, "% dry mass", "Pellet total Fe")
    lump_pct: float = num(0, 35, 5, "% of dry ore", "Lump share")
    lump_fe_pct: float = num(60, 69, 65, "% dry mass", "Lump total Fe")
    feo_pct: float = num(0, 8, 0.6, "% dry blend", "FeO in dry blend")
    moisture_pct: float = num(0, 4, 0.7, "% wet", "Feed moisture")
    coating_kg_t: float = num(0, 8, 0, "kg/t dry", "Calcined coating solids")
    diameter_mm: float = num(8, 18, 12, "mm", "Effective particle diameter")
    reducibility: float = num(0.75, 1.20, 1, "-", "Relative reducibility")


class Gas(Strict):
    flow_knm3h: float = num(260, 410, 330, "kNm3/h wet", "Bustle gas flow")
    temperature_c: float = num(850, 1000, 930, "degC", "Bustle gas temperature")
    h2_co: float = num(0.9, 3, 1.55, "mol/mol", "H2/CO ratio")
    ch4_pct: float = num(1, 6, 3.6, "mol % wet", "CH4")
    h2o_pct: float = num(0.5, 6, 2, "mol % wet", "H2O")
    co2_pct: float = num(1, 8, 3, "mol % wet", "CO2")
    n2_pct: float = num(0, 8, 2, "mol % wet", "N2")
    pressure_bara: float = num(1.8, 4, 2.5, "bar abs", "Bustle pressure")


class Target(Strict):
    met_pct: float = num(88, 98, 95, "%", "Metallization target")
    carbon_pct: float = num(0.5, 3, 2.1, "wt %", "Carbon target")
    economy: float = num(0, 3, 0.4, "-", "Heat weight in the MPC cost")


class State(Strict):
    met_pct: Annotated[float, Field(ge=45, le=100)]
    carbon_pct: Annotated[float, Field(ge=0, le=5)]


class RunRequest(Strict):
    feed: Feed = Field(default_factory=Feed)
    gas: Gas = Field(default_factory=Gas)
    target: Target = Field(default_factory=Target)
    hdri_c: float = num(500, 750, 650, "degC", "Imposed hot discharge temperature")
    heat_loss_pct: float = num(0, 12, 4, "% inlet sensible heat", "Wall heat loss")
    use_ml: bool = True
    data_quality: Literal["good", "stale", "bad"] = "good"
    state: Optional[State] = None
