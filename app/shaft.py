"""Reference demonstration physics (master prompt section 4).

Versioned pure functions. Every function accepts Python floats or NumPy arrays, so the
MPC evaluates its candidates with exactly the code used for the displayed balance.
Units are carried in names: kmolh = kmol/h, kgh = kg/h, gjh = GJ/h.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

BENCHMARK_VERSION = "benchmark-1.0.0"

FE, O, H, C, N = 55.845, 15.999, 1.008, 12.011, 14.007
SPECIES = ("H2", "CO", "H2O", "CO2", "CH4", "N2")
MW_GAS = np.array([2 * H, C + O, 2 * H + O, C + 2 * O, C + 4 * H, 2 * N])
MW_FEO, MW_FE2O3, MW_H2O = FE + O, 2 * FE + 3 * O, 2 * H + O
HF_GAS = np.array([0.0, -110.53, -241.83, -393.51, -74.87, 0.0])      # MJ/kmol
CP_GAS = np.array([29.5, 31.5, 36.8, 45.5, 55.0, 31.0])               # kJ/(kmol K)
HF_FE2O3, HF_FEO, HF_H2O_L = -824.2, -272.04, -285.83                  # MJ/kmol
CP_PRODUCT = 0.77                                                     # kJ/(kg K)
NM3_PER_KMOL = 22.414
BED_LENGTH_M, BED_AREA_M2, VOIDAGE, MU_PA_S = 12.0, np.pi * 3.5 ** 2, 0.41, 3.5e-5
# element rows H, C, O, N by gas column
GAS_ELEMENTS = np.array([[2, 0, 2, 0, 4, 0], [0, 1, 0, 1, 1, 0],
                         [0, 1, 1, 2, 0, 0], [0, 0, 0, 0, 0, 2]], float)


class ModelError(ValueError):
    """Infeasible or malformed material state. Rendered as a structured HTTP 422."""

    def __init__(self, field: str, reason: str, action: str):
        super().__init__(reason)
        self.field, self.reason, self.action = field, reason, action


@dataclass(frozen=True)
class FeedBasis:
    wet_tph: float
    dry_kgh: float
    water_kmolh: float
    coating_kgh: float
    fe_kmolh: float
    feo_kmolh: float
    fe2o3_kmolh: float
    oxide_o_kmolh: float
    gangue_kgh: float


def feed_basis(feed: Any) -> FeedBasis:
    """Section 4.1 items 1 and 2."""
    dry = 1000 * feed.wet_tph * (1 - feed.moisture_pct / 100)
    water = 1000 * feed.wet_tph * feed.moisture_pct / 100 / MW_H2O
    lump = feed.lump_pct / 100
    fe = dry * ((1 - lump) * feed.pellet_fe_pct + lump * feed.lump_fe_pct) / 100 / FE
    feo = dry * feed.feo_pct / 100 / MW_FEO
    fe2o3 = (fe - feo) / 2
    oxide_o = 3 * fe2o3 + feo
    gangue = dry - fe * FE - oxide_o * O
    if fe <= 0 or feo < 0 or fe2o3 < 0:
        raise ModelError("feed", "Iron phase inventory is negative or zero",
                         "Correct the Fe total and FeO assays")
    if gangue < 0:
        raise ModelError("feed", f"Assay leaves negative gangue ({gangue / 1000:.3f} t/h)",
                         "Lower the Fe assay or raise the FeO assay; the ore cannot exceed pure oxide")
    return FeedBasis(feed.wet_tph, dry, water, dry * feed.coating_kg_t / 1000, fe, feo,
                     fe2o3, oxide_o, gangue)


def inlet_gas_kmolh(flow_knm3h, h2_co, ch4_pct, h2o_pct, co2_pct, n2_pct) -> np.ndarray:
    """Wet bustle species flows, last axis in SPECIES order."""
    n = 1000 * np.asarray(flow_knm3h, float) / NM3_PER_KMOL
    v, b, m, z = (n * np.asarray(x, float) / 100 for x in (h2o_pct, co2_pct, ch4_pct, n2_pct))
    rest = n - v - b - m - z
    co = rest / (1 + np.asarray(h2_co, float))
    return np.stack(np.broadcast_arrays(rest - co, co, v, b, m, z), axis=-1)


def steady_quality(feed: Any, fb: FeedBasis, inlet: np.ndarray, temperature_c, h2_co,
                   residual_pp=0.0) -> dict:
    """Section 4.2 synthetic response surface. Every coefficient is illustrative."""
    t_k = np.asarray(temperature_c, float) + 273.15
    h, o, v, b, m = (inlet[..., i] for i in range(5))
    driving = (h + o - 1.4 * (v + b)) / fb.fe_kmolh
    positive = np.maximum(driving, 1e-9)
    e = (2.91 * feed.reducibility * np.exp(5300 * (1 / 1203.15 - 1 / t_k))
         * (positive / 4.28) ** 0.64 * (238 / feed.wet_tph) ** 0.27 * (12 / feed.diameter_mm) ** 0.36
         * np.exp(-0.003 * feed.lump_pct - 0.022 * (feed.moisture_pct - 0.7))
         * (1 + 0.045 * (np.asarray(h2_co, float) - 1.55)))
    m_phys = 100 * (1 - np.exp(-e))
    m_ss = np.clip(m_phys + residual_pp, 0, 99.95)
    dep = m * MW_C * np.minimum(0.86, 0.585 * np.exp(2100 * (1 / 1203.15 - 1 / t_k)) * m_ss / 94)
    p0 = fb.fe_kmolh * FE + fb.fe_kmolh * (1 - m_ss / 100) * O + fb.gangue_kgh + fb.coating_kgh
    return {"driving": driving, "exponent": e, "met_physics_pct": m_phys, "met_ss_pct": m_ss,
            "carbon_ss_pct": 100 * dep / (p0 + dep), "valid": driving > 0}


MW_C = C


def balance(feed: Any, fb: FeedBasis, inlet: np.ndarray, temperature_c, pressure_bara,
            met_pct, carbon_pct, hdri_c: float, heat_loss_pct: float) -> dict:
    """Mass, atom, enthalpy and pressure snapshot at a given quality (4.1, 4.2, 4.3)."""
    met, c = np.asarray(met_pct, float) / 100, np.asarray(carbon_pct, float) / 100
    fe_i = fb.fe_kmolh
    feo_out, fe_met = fe_i * (1 - met), fe_i * met
    q = fb.oxide_o_kmolh - feo_out
    product = (fe_i * FE + feo_out * O + fb.gangue_kgh + fb.coating_kgh) / (1 - c)
    k = product * c / C
    h, o, v, b, m, z = (inlet[..., i] for i in range(6))
    q_h = q * h / (h + o)
    q_co = q - q_h
    top = np.stack(np.broadcast_arrays(h - q_h + 2 * k, o - q_co, v + q_h + fb.water_kmolh,
                                       b + q_co, m - k, z), axis=-1)
    n_in, n_top = inlet.sum(-1), top.sum(-1)
    dry_top = n_top - top[..., 2]

    # enthalpy, 25 degC reference, MJ/h
    t_b = np.asarray(temperature_c, float)
    h_in = (inlet @ CP_GAS) * (t_b - 25) / 1000
    h_chem = ((top - inlet) @ HF_GAS + HF_FEO * feo_out - HF_FE2O3 * fb.fe2o3_kmolh
              - HF_FEO * fb.feo_kmolh - HF_H2O_L * fb.water_kmolh)
    h_product = CP_PRODUCT * product * (hdri_c - 25) / 1000
    h_wall = h_in * heat_loss_pct / 100
    h_top = h_in - h_chem - h_product - h_wall
    t_top = 25 + 1000 * h_top / (top @ CP_GAS)

    # Ergun screen
    m_dot = (inlet @ MW_GAS) / 3600
    mw_mix = (inlet @ MW_GAS) / n_in / 1000
    rho = np.asarray(pressure_bara, float) * 1e5 * mw_mix / (8.31446 * 0.78 * (t_b + 273.15))
    u = m_dot / (rho * BED_AREA_M2)
    dp = feed.diameter_mm / 1000
    grad = (150 * MU_PA_S * (1 - VOIDAGE) ** 2 * u / (VOIDAGE ** 3 * dp ** 2)
            + 1.75 * rho * (1 - VOIDAGE) * u * np.abs(u) / (VOIDAGE ** 3 * dp))

    d_kgh = fb.dry_kgh
    return {
        "met_pct": met * 100, "carbon_pct": c * 100, "feo_out_kmolh": feo_out,
        "fe_met_kmolh": fe_met, "oxygen_removed_kmolh": q, "product_kgh": product,
        "carbon_kmolh": k, "q_h2_kmolh": q_h, "q_co_kmolh": q_co, "top_kmolh": top,
        "n_in_kmolh": n_in, "n_top_kmolh": n_top, "n_top_dry_kmolh": dry_top,
        "h_in_mjh": h_in, "h_chem_mjh": h_chem, "h_product_mjh": h_product,
        "h_wall_mjh": h_wall, "h_top_mjh": (top @ CP_GAS) * (t_top - 25) / 1000,
        "top_c": t_top, "dp_kpa": grad * BED_LENGTH_M / 1000, "grad_pa_m": grad,
        "velocity_ms": u, "utilization_pct": 100 * q / (h + o),
        "energy_gjt": h_in / product,
        "mass_error_kgh": product - (d_kgh + fb.coating_kgh - q * O + k * C),
        "valid": (top.min(-1) >= 0) & (q >= 0) & (c < 1) & np.isfinite(t_top),
    }


def limiting_reactant(bal: dict) -> str | None:
    top = np.asarray(bal["top_kmolh"])
    if top.ndim != 1 or top.min() >= 0:
        return None
    return SPECIES[int(np.argmin(top))]


def reject_infeasible(bal: dict) -> None:
    who = limiting_reactant(bal)
    if who:
        need = -float(np.asarray(bal["top_kmolh"])[SPECIES.index(who)])
        field = "gas.ch4_pct" if who == "CH4" else "gas"
        raise ModelError(field, f"{who} is exhausted: the imposed quality needs {need:.1f} kmol/h more than supplied",
                         "Lower the imposed carbon or metallization state, or supply more of this reactant")
    if not bool(bal["valid"]):
        raise ModelError("state", "The material snapshot is not physically feasible",
                         "Check the previous state and gas analysis")


def atom_errors(fb: FeedBasis, inlet: np.ndarray, bal: dict) -> dict:
    """Reactive atom residuals (in - out), kmol atoms/h. Inert oxides excluded on both sides."""
    top = bal["top_kmolh"]
    g_in, g_out = GAS_ELEMENTS @ inlet, GAS_ELEMENTS @ top
    return {
        "Fe": float(2 * fb.fe2o3_kmolh + fb.feo_kmolh - bal["fe_met_kmolh"] - bal["feo_out_kmolh"]),
        "H": float(g_in[0] + 2 * fb.water_kmolh - g_out[0]),
        "C": float(g_in[1] - g_out[1] - bal["carbon_kmolh"]),
        "O": float(g_in[2] + fb.oxide_o_kmolh + fb.water_kmolh - g_out[2] - bal["feo_out_kmolh"]),
        "N": float(g_in[3] - g_out[3]),
    }


def ratio(a: float, b: float) -> float | None:
    return float(a) / float(b) if abs(b) > 1e-12 else None


def composition(flows: np.ndarray, dry: bool) -> dict:
    flows = np.asarray(flows, float).copy()
    if dry:
        flows[2] = 0.0
    total = flows.sum()
    return {s: float(100 * x / total) for s, x in zip(SPECIES, flows) if not (dry and s == "H2O")}


def dry_to_wet(dry_pct: dict, y_h2o: float) -> dict:
    """Recover a wet analysis from a dry one with a known wet water fraction."""
    if not 0 <= y_h2o < 1:
        raise ValueError("wet water fraction must be in [0, 1)")
    out = {k: v * (1 - y_h2o) for k, v in dry_pct.items()}
    out["H2O"] = 100 * y_h2o
    return out


def basicity(cao, mgo, sio2, al2o3) -> float | None:
    """(CaO+MgO)/(SiO2+Al2O3) by mass; None when the denominator is zero."""
    return ratio(cao + mgo, sio2 + al2o3)


def report(feed: Any, gas: Any, fb: FeedBasis, inlet: np.ndarray, bal: dict,
           hdri_c: float) -> dict:
    """Operator-facing snapshot with explicit bases."""
    p = float(bal["product_kgh"])
    top = bal["top_kmolh"]
    gj = lambda key: float(bal[key]) / 1000
    heat = {
        "inlet_sensible": gj("h_in_mjh"), "chemistry": gj("h_chem_mjh"),
        "hot_product": gj("h_product_mjh"), "wall_loss": gj("h_wall_mjh"),
        "top_gas": gj("h_top_mjh"),
    }
    closure = heat["inlet_sensible"] - heat["chemistry"] - heat["hot_product"] - heat["wall_loss"] - heat["top_gas"]
    feo_kgh = float(bal["feo_out_kmolh"]) * MW_FEO
    fem_kgh = float(bal["fe_met_kmolh"]) * FE
    return {
        "basis": "Hot DRI shaft envelope, wet feed and bustle to hot product and wet top gas",
        "dry_ore_tph": fb.dry_kgh / 1000, "moisture_tph": fb.wet_tph - fb.dry_kgh / 1000,
        "coating_tph": fb.coating_kgh / 1000, "gangue_tph": fb.gangue_kgh / 1000,
        "dri_tph": p / 1000, "met_pct": float(bal["met_pct"]), "carbon_pct": float(bal["carbon_pct"]),
        "oxygen_removed_tph": float(bal["oxygen_removed_kmolh"]) * O / 1000,
        "oxygen_removal_pct": 100 * float(bal["oxygen_removed_kmolh"]) / fb.oxide_o_kmolh,
        "carbon_deposited_kmolh": float(bal["carbon_kmolh"]),
        "product": {
            "fe_total_pct": 100 * fb.fe_kmolh * FE / p, "fe_metallic_pct": 100 * fem_kgh / p,
            "feo_pct": 100 * feo_kgh / p, "carbon_pct": float(bal["carbon_pct"]),
            "gangue_pct": 100 * (fb.gangue_kgh + fb.coating_kgh) / p,
            "constituent_sum_pct": 100 * (fem_kgh + feo_kgh + fb.gangue_kgh + fb.coating_kgh) / p
            + float(bal["carbon_pct"]),
            "note": "Total Fe overlaps metallic and oxidized iron and is excluded from the sum",
        },
        "bustle": {"wet_knm3h": float(bal["n_in_kmolh"]) * NM3_PER_KMOL / 1000,
                   "wet_pct": composition(inlet, False), "dry_pct": composition(inlet, True),
                   "nm3_wet_per_t": 1000 * NM3_PER_KMOL * float(bal["n_in_kmolh"]) / p},
        "top_gas": {"wet_knm3h": float(bal["n_top_kmolh"]) * NM3_PER_KMOL / 1000,
                    "dry_knm3h": float(bal["n_top_dry_kmolh"]) * NM3_PER_KMOL / 1000,
                    "wet_pct": composition(top, False), "dry_pct": composition(top, True),
                    "h2_co": ratio(top[0], top[1]),
                    "reductant_oxidant": ratio(top[0] + top[1], top[2] + top[3]),
                    "temperature_c": float(bal["top_c"]), "temperature_status": "solved"},
        "extents_kmolh": {"H2_reduction": float(bal["q_h2_kmolh"]), "CO_reduction": float(bal["q_co_kmolh"]),
                          "CH4_cracking": float(bal["carbon_kmolh"])},
        "utilization_pct": float(bal["utilization_pct"]),
        "utilization_note": "Share of incoming H2+CO consumed by ore reduction; not the top-gas oxidant fraction",
        "pressure_drop_kpa": float(bal["dp_kpa"]), "pressure_gradient_pa_m": float(bal["grad_pa_m"]),
        "gas_velocity_ms": float(bal["velocity_ms"]),
        "pressure_note": "Aggregate Ergun screen; it cannot show local sticking or channelling",
        "hdri_c": hdri_c, "hdri_status": "assumed",
        "energy_gjt": float(bal["energy_gjt"]),
        "heat_gjh": heat, "heat_gjt": {k_: v_ * 1000 / p for k_, v_ in heat.items()},
        "closure": {"mass_kgh": float(bal["mass_error_kgh"]), "energy_gjh": closure,
                    "atoms_kmolh": atom_errors(fb, inlet, bal),
                    "note": "Algebraic closure tests internal consistency, not agreement with a plant"},
    }
