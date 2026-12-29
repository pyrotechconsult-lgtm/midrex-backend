"""Local reaction rates, kmol extent / (m3 bed h).

Three-interface shrinking-core with gas film, product-layer diffusion and interfacial chemistry
in series for each oxide step and reductant, plus gas/carbon reactions catalysed by iron.
Constants start from published three-interface values and carry calibration multipliers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import thermo as th

T_REF = 1173.15
T_EUTECTOID = 843.15
P0 = 1.0                       # bar standard state
RBAR = 0.0831446               # bar m3/(kmol K)
RHO_REF = 3.6                  # g/cm3, pellet density at which the kinetic multipliers apply

#        k(1173 K) m/h, activation energy kJ/kmol  (steps HM, MW, WF, MF)
K_H2 = np.array([[105.0, 33.4e3], [75.0, 58.2e3], [110.0, 57.1e3], [35.0, 65.0e3]])
K_CO = np.array([[4.9, 50.2e3], [4.8, 40.0e3], [15.0, 61.4e3], [5.0, 65.0e3]])


@dataclass(frozen=True)
class KineticSet:
    """Calibration set 2: fitted to three published furnaces with bounded priors. See docs/LITERATURE_CHECK.md."""
    m_h2: float = 0.614
    m_co: float = 14.9
    pore_factor: float = 0.263     # porosity / tortuosity of the reduced layer
    tail: float = 0.05
    residue: float = 0.0465         # hard-to-reduce iron share: trapped wustite, size spread, uneven gas contact
    wgs: float = 8780.0           # kmol/(m3 h bar) at T_REF
    oxide_wgs: float = 0.5
    smr: float = 1500.0
    crack: float = 216.0
    boud: float = 2.05
    cem: float = 4.0               # 1/h
    ea_wgs: float = 60.0e3
    ea_smr: float = 110.0e3
    ea_crack: float = 90.0e3
    ea_boud: float = 60.0e3
    ea_cem: float = 60.0e3
    dry: float = 40.0
    direct: float = 6.0            # 1/h at T_REF, carbon with wustite
    ea_direct: float = 120.0e3
    methanation: float = 0.02      # reverse-reforming activity relative to forward
    gate: float = 0.50             # reduction degree at which iron starts to catalyse reforming
    extras: dict = field(default_factory=dict)


def _arr(ea, t):
    return np.exp(np.clip(-ea / th.R * (1 / t - 1 / T_REF), -60, 8))


def hydro(y, tg, p_bar, u0_ms, dp_m, voidage):
    """Gas properties and transfer coefficients in the packed bed (Wakao form)."""
    mw = y @ th.MW_G
    rho = p_bar * 1e5 * mw / 1000 / (8.314462618 * tg)
    mu, lam = th.viscosity(y, tg), th.conductivity(y, tg)
    cp = (y * th.cp_gas(tg)).sum(-1) / mw * 1000        # J/kg/K
    re = rho * u0_ms * dp_m / mu
    pr = cp * mu / lam
    nu = 2 + 1.1 * re ** 0.6 * np.cbrt(pr)
    d_h2, d_co = th.diffusivity(tg, p_bar)
    sc_h, sc_c = mu / rho / d_h2, mu / rho / d_co
    kf_h = (2 + 1.1 * re ** 0.6 * np.cbrt(sc_h)) * d_h2 / dp_m * 3600
    kf_c = (2 + 1.1 * re ** 0.6 * np.cbrt(sc_c)) * d_co / dp_m * 3600
    return {"rho": rho, "mu": mu, "lam": lam, "re": re, "cp": cp, "nu": nu, "h_gs": nu * lam / dp_m,
            "kf_h2": kf_h, "kf_co": kf_c, "d_h2": d_h2, "d_co": d_co}


def density_factors(rho_pellet: float) -> tuple[float, float]:
    """Interface-rate and product-layer diffusion factors for pellet density, g/cm3.

    Published one-column fits to two plants give rate constants about 2x and layer diffusivity 3x lower
    for 4.7 g/cm3 pellets than for 3.4 g/cm3 (Chem. Eng. J. 104 (2004) 35). Log-linear between them.
    """
    x = (rho_pellet - RHO_REF) / 1.3
    return 2.0 ** -x, 3.0 ** -x


def rates(c_s, ts, flow_g, tg, p_bar, area_m2, dp_m, voidage, red, ks: KineticSet, detail=False, layer=1.0):
    """c_s solid concentration kmol/m3 bed (..., 8); flow_g kmol/h (..., 6). Smooth for small negatives."""
    tot = np.maximum(flow_g.sum(-1), 1e-9)
    y = flow_g / tot[..., None]
    yp = np.maximum(y, 0.0)
    yp = yp / yp.sum(-1, keepdims=True)
    u0 = tot * RBAR * tg / p_bar / area_m2 / 3600
    hy = hydro(yp, tg, p_bar, u0, dp_m, voidage)
    a_ext = 6 * (1 - voidage) / dp_m
    ct = p_bar / (RBAR * tg)
    lk = th.ln_k(ts)

    fe = np.maximum(2 * c_s[..., 0] + 3 * c_s[..., 1] + th.WUSTITE_Y * c_s[..., 2] + c_s[..., 3] + 3 * c_s[..., 4], 1e-9)
    xh, xm = 2 * c_s[..., 0] / fe, 3 * c_s[..., 1] / fe
    xw = th.WUSTITE_Y * c_s[..., 2] / fe
    xf = np.maximum(1 - xh - xm - xw, 0.0)
    core = [np.clip(v, 1e-6, 1.0) for v in (xh, xh + xm, xh + xm + xw)]
    rc = [np.cbrt(v) for v in core]
    low = 1 / (1 + np.exp(np.clip((ts - T_EUTECTOID) / 8.0, -50, 50)))
    res = ks.residue * red ** -1.5 * np.sqrt(dp_m / 0.013) * np.clip(1 + (1123 - ts) / 450, 0.7, 1.6)
    d = xw - res
    acc = 0.5 * (d + np.sqrt(d * d + 4 * 0.004 ** 2))          # accessible wustite, smooth and positive
    avail = [xh / (np.abs(xh) + 0.02), xm / (np.abs(xm) + 0.02), acc / (acc + ks.tail) * xw / (np.abs(xw) + 0.01)]
    r0 = dp_m / 2

    out = [None] * len(th.REACTIONS)
    resist = {}
    for k, (tag, ix, ixo, kk, mult, kf, dm) in enumerate((
            ("H2", 0, 2, K_H2, ks.m_h2, hy["kf_h2"], hy["d_h2"]),
            ("CO", 1, 3, K_CO, ks.m_co, hy["kf_co"], hy["d_co"]))):
        de = dm * ks.pore_factor * layer * 3600
        for s, name in enumerate(("HM", "MW", "WF", "MF")):
            front = 2 if s == 3 else s
            keq = np.exp(np.clip(lk[f"{name}_{tag}"], -30, 30))
            kc = kk[s, 0] * _arr(kk[s, 1], ts) * mult * red
            back = 1 + 1 / keq            # equimolar counter-diffusion of XO
            r_f = back / kf
            r_d = back * r0 * (1 - rc[front]) / (rc[front] * de)
            r_c = 1 / (kc * rc[front] ** 2)
            drive = ct * (y[..., ix] - y[..., ixo] / keq)
            # re-oxidation needs the reduced phase to be present
            product = (1 - xh) if s == 0 else ((xw + xf) if s == 1 else xf)
            rev = product / (np.abs(product) + 0.01)
            gate = np.where(drive >= 0, avail[1 if s == 3 else s], rev)
            sw = low if s == 3 else ((1 - low) if s == 1 else 1.0)
            out[4 * k + s] = a_ext * drive / (r_f + r_d + r_c) * gate * sw
            if detail and s in (0, 1, 2):
                resist[f"{name}_{tag}"] = (r_f, r_d, r_c)

    pg = y * np.asarray(p_bar)[..., None]
    kw = {n: np.exp(np.clip(lk[n], -60, 60)) for n in ("WGS", "SMR", "CRACK", "BOUD", "CEM")}
    cat = 0.02 + xf
    # reforming needs well-reduced iron: it is not observed on oxide, so it switches on near 50 % reduction
    degree = 1 - xh - xm * 8 / 9 - xw * 2 / 3
    active = xf / (1 + np.exp(np.clip((ks.gate - degree) / 0.03, -50, 50)))
    cat_wgs = cat + ks.oxide_wgs * (xm + xw)      # magnetite and wustite also catalyse the shift
    # K/(1+K) scaling keeps forward and reverse rates bounded at both temperature extremes
    f = {n: v / (1 + v) for n, v in kw.items()}
    pos = np.maximum(pg, 0)
    out[8] = ks.wgs * cat_wgs * _arr(ks.ea_wgs, ts) * f["WGS"] * (
        pg[..., 1] * pg[..., 2] - pg[..., 3] * pg[..., 0] / kw["WGS"]) / (1 + p_bar) ** 2
    d9 = f["SMR"] * pg[..., 4] * pg[..., 2] - pg[..., 1] * pos[..., 0] ** 3 / (1 + kw["SMR"])
    # methane formation on product iron is far slower than reforming; the switch is smooth through equilibrium
    ahead = ks.methanation + (1 - ks.methanation) / (1 + np.exp(np.clip(-d9 / 0.004, -50, 50)))
    out[9] = ks.smr * active * _arr(ks.ea_smr, ts) * d9 * ahead / p_bar
    cc = c_s[..., 5]
    ca = cc / (np.abs(cc) + 0.05)
    d10 = f["CRACK"] * pg[..., 4] - pos[..., 0] ** 2 / (1 + kw["CRACK"])
    out[10] = ks.crack * active * _arr(ks.ea_crack, ts) * np.where(d10 >= 0, d10, d10 * ca) / p_bar
    d11 = f["BOUD"] * pg[..., 1] * np.abs(pg[..., 1]) - pg[..., 3] / (1 + kw["BOUD"])
    out[11] = ks.boud * xf * _arr(ks.ea_boud, ts) * np.where(d11 >= 0, d11, d11 * ca) / p_bar
    # cementite forms while free iron and carbon coexist, limited to a C/Fe of 1/3
    out[12] = ks.cem * cc * xf * np.clip(1 - 3 * c_s[..., 4] / fe, 0, 1) * _arr(ks.ea_cem, ts)
    w = c_s[..., 6]
    dryd = th.psat_bar(np.minimum(ts, 500.0)) - pg[..., 2]
    out[13] = ks.dry * a_ext / 100 * dryd * np.where(dryd >= 0, w / (np.abs(w) + 0.05), 0.0)
    # carbon on fresh iron reduces the wustite beside it, which holds carbon activity down at the front
    k14 = np.exp(np.clip(lk["WF_CO"] - lk["BOUD"], -60, 60))             # C + FeO = Fe + CO, bar
    d14 = k14 / (1 + k14) - pos[..., 1] / (1 + k14)
    out[14] = ks.direct * _arr(ks.ea_direct, ts) * np.maximum(d14, 0.0) * cc * xw / (np.abs(xw) + 0.05)
    r = np.stack(out, -1)
    if detail:
        return r, {"y": y, "u0": u0, "a_ext": a_ext, "resist": resist, "lk": lk, "xfe": xf, **hy}
    return r, a_ext * hy["h_gs"] * 3.6e-3        # MJ/(m3 h K)
