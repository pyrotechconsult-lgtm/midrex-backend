"""Validated inputs for the plant model. Ranges are software limits, not operating envelopes."""
from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import Field, model_validator

from ..schema import Strict, num
from . import geometry as geo
from . import refractory as rf

Material = Literal[tuple(rf.MATERIALS)]          # type: ignore[valid-type]


class Layer(Strict):
    material: Material
    thickness_mm: float = Field(ge=5, le=600)


def _lining(hot: str, hot_mm: float, ins_mm: float) -> list[Layer]:
    return [Layer(material=hot, thickness_mm=hot_mm), Layer(material="ifb_26", thickness_mm=ins_mm),
            Layer(material="calsil", thickness_mm=30.0), Layer(material="steel", thickness_mm=22.0)]


class Design(Strict):
    preset: str = "6.5m"
    diameter_m: float = num(3.5, 9, 6.5, "m", "Reduction zone inner diameter")
    reduction_height_m: float = num(6, 16, 11.0, "m", "Stockline to bustle")
    transition_height_m: float = num(1, 6, 2.8, "m", "Bustle to cooling-gas offtake")
    cooling_height_m: float = num(3, 10, 6.2, "m", "Cone height")
    bottom_diameter_m: float = num(1.2, 6, 3.1, "m", "Discharge diameter")
    lining_reduction: list[Layer] = Field(default_factory=lambda: _lining("alumina_60", 230.0, 150.0), min_length=2, max_length=6)
    lining_transition: list[Layer] = Field(default_factory=lambda: _lining("alumina_85", 230.0, 150.0), min_length=2, max_length=6)
    lining_cooling: list[Layer] = Field(default_factory=lambda: _lining("fireclay", 115.0, 75.0), min_length=2, max_length=6)
    wear_mm: float = num(0, 200, 0, "mm", "Hot-face wear, reduction and transition")
    ambient_c: float = num(-30, 55, 30, "degC", "Ambient temperature")
    wind_ms: float = num(0, 20, 2, "m/s", "Wind speed")
    emissivity: float = num(0.1, 1, 0.85, "-", "Shell emissivity")
    voidage: float = num(0.33, 0.55, 0.44, "-", "Bed voidage")
    bulk_density: float = num(1500, 2700, 2100, "kg dry/m3", "Charge bulk density")
    core_area_pct: float = num(0, 45, 23, "% of section", "Cool core share, 0 gives one uniform column")
    core_gas_ratio: float = num(0.3, 1.2, 0.83, "-", "Core gas flux relative to the mean")
    gas_reach: float = num(0.2, 3, 0.9, "radii", "Radial penetration length of the bustle gas")

    @model_validator(mode="after")
    def _check(self):
        if self.bottom_diameter_m >= self.diameter_m:
            raise ValueError("bottom_diameter_m must be smaller than diameter_m")
        for name in ("lining_reduction", "lining_transition", "lining_cooling"):
            layers = getattr(self, name)
            if layers[-1].material != "steel":
                raise ValueError(f"{name}: the outermost layer must be the steel shell")
        if self.lining_reduction[0].thickness_mm - self.wear_mm < 5 or self.lining_transition[0].thickness_mm - self.wear_mm < 5:
            raise ValueError("wear_mm leaves less than 5 mm of hot-face lining")
        return self


class Burden(Strict):
    wet_tph: float = num(15, 600, 275, "t/h wet", "Wet ore charge")
    pellet_fe_pct: float = num(60, 69.5, 67.4, "% dry", "Pellet total Fe")
    lump_pct: float = num(0, 40, 5, "% of dry ore", "Lump share")
    lump_fe_pct: float = num(58, 69, 65, "% dry", "Lump total Fe")
    feo_pct: float = num(0, 8, 0.6, "% dry", "FeO")
    moisture_pct: float = num(0, 6, 1.0, "% wet", "Moisture")
    coating_kg_t: float = num(0, 8, 2.0, "kg/t dry", "Lime or MgO coating, calcined basis")
    fines_pct: float = num(0, 5, 1.0, "% dry", "Charge carried out with the top gas")
    diameter_mm: float = num(6, 20, 13, "mm", "Mean particle diameter")
    pellet_density: float = num(2.8, 5.0, 3.6, "g/cm3", "Apparent pellet density")
    reducibility: float = num(0.5, 1.5, 1.0, "-", "Relative reducibility")
    temperature_c: float = num(-20, 60, 25, "degC", "Charge temperature")
    sio2_share: float = num(0, 1, 0.52, "-", "SiO2 share of gangue")
    al2o3_share: float = num(0, 1, 0.16, "-", "Al2O3 share of gangue")
    cao_share: float = num(0, 1, 0.22, "-", "CaO share of gangue")
    mgo_share: float = num(0, 1, 0.07, "-", "MgO share of gangue")

    @model_validator(mode="after")
    def _check(self):
        if self.sio2_share + self.al2o3_share + self.cao_share + self.mgo_share > 1 + 1e-9:
            raise ValueError("gangue oxide shares exceed 1")
        return self


class BustleGas(Strict):
    flow_knm3h: float = num(25, 750, 284, "kNm3/h wet", "Bustle gas flow")
    temperature_c: float = num(780, 1050, 925, "degC", "Bustle gas temperature")
    h2_co: float = num(0.8, 12, 1.55, "mol/mol", "H2/CO ratio")
    ch4_pct: float = num(0, 12, 5.5, "mol % wet", "CH4")
    h2o_pct: float = num(0.3, 10, 4.5, "mol % wet", "H2O")
    co2_pct: float = num(0, 10, 2.0, "mol % wet", "CO2")
    n2_pct: float = num(0, 12, 1.2, "mol % wet", "N2")
    pressure_bara: float = num(1.5, 8, 3.2, "bar abs", "Bustle pressure")


class Lower(Strict):
    mode: Literal["CDRI", "HDRI", "HBI"] = "CDRI"
    cooling_knm3h: float = num(0, 320, 128, "kNm3/h", "Cooling gas to the cone")
    cooling_c: float = num(20, 90, 40, "degC", "Cooling gas temperature")
    cooling_leak_pct: float = num(0, 40, 9, "%", "Cooling gas slipping up into the shaft")
    transition_ng_knm3h: float = num(0, 15, 3.5, "kNm3/h", "Natural gas to the transition zone")


class SiteFit(Strict):
    """Site calibration factors on the shipped kinetic set. 1 = shipped value; produced by /plant/calibrate."""
    hydrogen: float = num(0.1, 10, 1, "x", "Reduction by H2")
    monoxide: float = num(0.1, 10, 1, "x", "Reduction by CO")
    layer: float = num(0.1, 10, 1, "x", "Product-layer diffusion")
    residue: float = num(0.05, 4, 1, "x", "Hard-to-reduce iron share")
    reforming: float = num(0.02, 50, 1, "x", "Reforming on iron")
    carburizing: float = num(0.05, 20, 1, "x", "CH4 cracking on iron")
    label: str = Field(default="shipped calibration", max_length=80)


class Loop(Strict):
    closed: bool = Field(default=True, description="Iterate bustle N2 and H2O/CO2 split with the recycle loop")
    reformer_c: float = num(860, 1020, 960, "degC", "Reformed gas temperature")
    approach_k: float = num(0, 60, 15, "K", "Equilibrium approach")
    preheat_c: float = num(300, 650, 540, "degC", "Reformer feed preheat")
    air_preheat_c: float = num(100, 700, 600, "degC", "Combustion air preheat")
    bridgewall_c: float = num(950, 1200, 1080, "degC", "Flue gas leaving the reformer box")
    excess_air_pct: float = num(2, 40, 10, "%", "Excess combustion air")
    h2_makeup_knm3h: float = num(0, 300, 0, "kNm3/h", "Supplemental hydrogen")
    compressor_eff: float = num(0.5, 0.92, 0.76, "-", "Isentropic x mechanical efficiency")
    loop_dp_bar: float = num(0.3, 2.5, 1.0, "bar", "Reformer, ducts and scrubber pressure loss")


class Economics(Strict):
    currency: str = Field(default="INR", min_length=3, max_length=3)
    price_date: str = Field(default="illustrative, not a quotation", max_length=60)
    ore_per_t: float = num(0, 1e5, 11500, "/t dry", "Pellet and lump blend")
    gas_per_gj: float = num(0, 1e5, 850, "/GJ LHV", "Natural gas")
    hydrogen_per_kg: float = num(0, 1e5, 350, "/kg", "Hydrogen")
    power_per_kwh: float = num(0, 1000, 7.5, "/kWh", "Electricity")
    water_per_m3: float = num(0, 1e4, 60, "/m3", "Make-up water")
    coating_per_t: float = num(0, 1e6, 12000, "/t", "Coating")
    product_per_t: float = num(0, 1e6, 30000, "/t DRI", "DRI value or transfer price")
    fixed_per_t: float = num(0, 1e5, 2200, "/t DRI", "Labour, maintenance, consumables")
    co2_per_t: float = num(0, 1e5, 0, "/t CO2", "Carbon price")
    grid_kgco2_kwh: float = num(0, 2, 0.71, "kg CO2/kWh", "Imported power emission factor")


class PlantCase(Strict):
    design: Design = Field(default_factory=Design)
    burden: Burden = Field(default_factory=Burden)
    gas: BustleGas = Field(default_factory=BustleGas)
    lower: Lower = Field(default_factory=Lower)
    site: SiteFit = Field(default_factory=SiteFit)
    loop: Loop = Field(default_factory=Loop)
    economics: Economics = Field(default_factory=Economics)


def preset_case(name: str) -> PlantCase:
    """A complete case for one size class."""
    p = geo.PRESETS[name]
    return PlantCase(
        design=Design(preset=name, **{k: p[k] for k in ("diameter_m", "reduction_height_m", "transition_height_m",
                                                        "cooling_height_m", "bottom_diameter_m")}),
        burden=Burden(wet_tph=p["feed_tph"]), gas=BustleGas(flow_knm3h=p["bustle_knm3h"], pressure_bara=p["pressure_bara"]),
        lower=Lower(cooling_knm3h=p["cooling_knm3h"], transition_ng_knm3h=p["transition_ng_knm3h"]))


class ZoneState(Strict):
    c: list[list[float]] = Field(min_length=20, max_length=200)
    ts: list[float]
    g: list[list[float]]
    tg: list[float]
    p: list[float]
    uw: list[float]

    @model_validator(mode="after")
    def _shape(self):
        n = len(self.c)
        if any(len(r) != 8 for r in self.c) or any(len(r) != 6 for r in self.g) or not all(
                len(v) == n for v in (self.ts, self.g, self.tg, self.p, self.uw)):
            raise ValueError("state arrays have inconsistent shapes")
        if min(self.ts) < 200 or max(self.ts) > 2000 or min(self.tg) < 200 or max(self.tg) > 2000 or min(self.p) < 0.9 or max(self.p) > 12:
            raise ValueError("state temperatures or pressures are outside physical limits")
        return self


class SavedState(Strict):
    """Bed state returned by an earlier call; lets a client continue a run without server memory."""
    t_h: float = Field(ge=0, le=1e6)
    zones: list[ZoneState] = Field(min_length=1, max_length=2, description="Annulus, then core when the bed has one")


Tag = Literal["burden.wet_tph", "burden.pellet_fe_pct", "burden.lump_pct", "burden.moisture_pct", "burden.reducibility",
              "burden.diameter_mm", "burden.pellet_density", "burden.temperature_c", "gas.flow_knm3h", "gas.temperature_c", "gas.h2_co",
              "gas.ch4_pct", "gas.h2o_pct", "gas.co2_pct", "gas.n2_pct", "gas.pressure_bara",
              "lower.cooling_knm3h", "lower.transition_ng_knm3h", "design.ambient_c", "design.wind_ms", "design.core_area_pct", "design.core_gas_ratio"]


class Event(Strict):
    at_h: float = Field(ge=0, le=48)
    tag: Tag
    value: float
    ramp_min: float = Field(default=0, ge=0, le=600)


class TransientRequest(Strict):
    case: PlantCase = Field(default_factory=PlantCase)
    events: list[Event] = Field(default_factory=list, max_length=20)
    duration_h: float = Field(default=12, gt=0, le=24)
    step_min: float = Field(default=10, ge=2, le=30)
    state: Optional[SavedState] = None


class MapRequest(Strict):
    case: PlantCase = Field(default_factory=PlantCase)
    x_tag: Tag = "gas.temperature_c"
    y_tag: Tag = "gas.flow_knm3h"
    x_values: Annotated[list[float], Field(min_length=2, max_length=7)] = [890, 910, 930, 950, 970]
    y_values: Annotated[list[float], Field(min_length=2, max_length=7)] = [285, 305, 325, 345, 365]


class Targets(Strict):
    met_pct: float = Field(default=94.5, ge=85, le=99)
    carbon_pct: float = Field(default=2.2, ge=0.3, le=4)
    top_c_max: float = Field(default=520, ge=250, le=700)
    dp_kpa_max: float = Field(default=95, ge=10, le=300)
    bed_c_max: float = Field(default=895, ge=750, le=1000)
    economy: float = Field(default=0.3, ge=0, le=3)


class SupervisoryRequest(Strict):
    case: PlantCase = Field(default_factory=PlantCase)
    targets: Targets = Field(default_factory=Targets)
    disturbances: list[Event] = Field(default_factory=lambda: [Event(at_h=1.0, tag="burden.reducibility", value=0.88, ramp_min=30.0)], max_length=8)
    duration_h: float = Field(default=12, ge=3, le=24)
    data_quality: Literal["good", "stale", "bad"] = "good"
    noise_seed: int = Field(default=7, ge=0, le=10 ** 6)


Measured = Literal["met_pct", "carbon_pct", "top_c", "dp_kpa", "dri_tph", "top_CO2_dry", "top_CO_dry", "top_H2_dry", "top_CH4_dry"]
Parameter = Literal["reduction", "layer", "residue", "carburizing", "reforming", "core_area_pct", "voidage", "top_offset"]


class Period(Strict):
    """Averages over a steady operating period of at least one residence time."""
    label: str = Field(min_length=1, max_length=40)
    use: Literal["fit", "check"] = "fit"
    inputs: dict[Tag, float] = Field(default_factory=dict)
    measured: dict[Measured, float] = Field(min_length=1)


class CalibrateRequest(Strict):
    case: PlantCase = Field(default_factory=PlantCase)
    label: str = Field(default="site calibration", min_length=1, max_length=80)
    periods: list[Period] = Field(min_length=2, max_length=24)
    parameters: list[Parameter] = Field(default=["reduction", "residue", "carburizing", "core_area_pct", "voidage", "top_offset"], min_length=1, max_length=8)
    sigma: dict[Measured, Annotated[float, Field(gt=0, le=100)]] = Field(default_factory=dict)
    max_iter: int = Field(default=6, ge=1, le=10)

    @model_validator(mode="after")
    def _u(self):
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError("a parameter is listed twice")
        if not any(p.use == "fit" for p in self.periods):
            raise ValueError("at least one period must be marked fit")
        return self


class LogRow(Strict):
    t_h: float = Field(ge=0, le=1e5)
    inputs: dict[Tag, float] = Field(default_factory=dict)
    measured: dict[Measured, float] = Field(default_factory=dict)


class ReplayRequest(Strict):
    case: PlantCase = Field(default_factory=PlantCase)
    rows: list[LogRow] = Field(min_length=4, max_length=200)
    lab_delay_h: float = Field(default=1.5, ge=0, le=12)
    bias_gain: float = Field(default=0.35, ge=0, le=1)
    top_offset_k: float = Field(default=0, ge=-200, le=200)


class Limits(Strict):
    met_pct_min: float = Field(default=94.0, ge=85, le=99)
    core_met_pct_min: float = Field(default=75.0, ge=0, le=99)
    carbon_pct_min: float = Field(default=1.6, ge=0.2, le=4)
    carbon_pct_max: float = Field(default=2.4, ge=0.3, le=5)
    top_c_max: float = Field(default=450, ge=250, le=700)
    dp_kpa_max: float = Field(default=90, ge=10, le=300)
    bed_c_max: float = Field(default=885, ge=750, le=1000)
    dri_c_max: float = Field(default=55, ge=30, le=100)
    reformer_duty_pct_max: float = Field(default=105, ge=50, le=200, description="Percent of the duty at the starting point")
    compressor_pct_max: float = Field(default=108, ge=50, le=200, description="Percent of process compressor power at the starting point")

    @model_validator(mode="after")
    def _b(self):
        if self.carbon_pct_min >= self.carbon_pct_max:
            raise ValueError("carbon_pct_min must be below carbon_pct_max")
        return self


class OptimiseRequest(Strict):
    case: PlantCase = Field(default_factory=PlantCase)
    objective: Literal["margin", "cost", "output"] = "margin"
    move: list[Literal["gas.temperature_c", "gas.flow_knm3h", "gas.ch4_pct", "burden.wet_tph", "lower.transition_ng_knm3h", "lower.cooling_knm3h"]] = Field(
        default=["gas.temperature_c", "gas.flow_knm3h", "gas.ch4_pct", "burden.wet_tph", "lower.transition_ng_knm3h", "lower.cooling_knm3h"], min_length=1, max_length=6)
    limits: Limits = Field(default_factory=Limits)
    max_iter: int = Field(default=14, ge=1, le=20)
