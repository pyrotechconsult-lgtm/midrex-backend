"""Vessel presets, lining and finite-volume grid. z increases downward from the stockline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Size classes follow diameters and capacities published for shaft modules of this type.
# Heights, cone and lining are engineering estimates, not licensor drawings.
PRESETS = {
    "4.26m": dict(label="4.26 m class, 0.2 Mt/y", capacity_mtpa=0.21, diameter_m=4.26, reduction_height_m=9.75,
                  transition_height_m=2.0, cooling_height_m=4.5, bottom_diameter_m=2.2,
                  feed_tph=37.3, bustle_knm3h=38.5, pressure_bara=2.4, cooling_knm3h=17.0, transition_ng_knm3h=0.5),
    "5.0m": dict(label="5.0 m class, 0.8 Mt/y", capacity_mtpa=0.80, diameter_m=5.0, reduction_height_m=10.0,
                 transition_height_m=2.3, cooling_height_m=5.2, bottom_diameter_m=2.5,
                 feed_tph=138.0, bustle_knm3h=142.0, pressure_bara=2.5, cooling_knm3h=64.0, transition_ng_knm3h=1.8),
    "5.5m": dict(label="5.5 m class, 1.0 Mt/y", capacity_mtpa=1.0, diameter_m=5.5, reduction_height_m=10.0,
                 transition_height_m=2.5, cooling_height_m=5.5, bottom_diameter_m=2.7,
                 feed_tph=172.0, bustle_knm3h=177.0, pressure_bara=2.6, cooling_knm3h=80.0, transition_ng_knm3h=2.2),
    "6.5m": dict(label="6.5 m class, 1.6 Mt/y", capacity_mtpa=1.6, diameter_m=6.5, reduction_height_m=11.0,
                 transition_height_m=2.8, cooling_height_m=6.2, bottom_diameter_m=3.1,
                 feed_tph=275.0, bustle_knm3h=284.0, pressure_bara=3.2, cooling_knm3h=128.0, transition_ng_knm3h=3.5),
    "7.15m": dict(label="7.15 m class, 2.0 Mt/y", capacity_mtpa=2.0, diameter_m=7.15, reduction_height_m=11.5,
                  transition_height_m=3.0, cooling_height_m=6.8, bottom_diameter_m=3.4,
                  feed_tph=344.0, bustle_knm3h=355.0, pressure_bara=3.5, cooling_knm3h=160.0, transition_ng_knm3h=4.4),
    "7.5m": dict(label="7.5 m class, 2.5 Mt/y", capacity_mtpa=2.5, diameter_m=7.5, reduction_height_m=12.8,
                 transition_height_m=3.2, cooling_height_m=7.2, bottom_diameter_m=3.6,
                 feed_tph=430.0, bustle_knm3h=444.0, pressure_bara=4.0, cooling_knm3h=200.0, transition_ng_knm3h=5.5),
}
OPERATING_HOURS = 8000


@dataclass(frozen=True)
class Grid:
    z_top: np.ndarray      # m, cell top
    dz: np.ndarray
    z: np.ndarray          # m, cell centre
    diameter: np.ndarray   # m at centre
    volume: np.ndarray     # m3
    area: np.ndarray       # m2, volume-consistent
    wall: np.ndarray       # m2 inner wall area
    zone: np.ndarray       # 0 reduction, 1 transition, 2 cooling
    i_bustle: int
    i_offtake: int
    i_transition_ng: int

    @property
    def n(self) -> int:
        return len(self.z)


def make_grid(d_m: float, h_red: float, h_tr: float, h_cool: float, d_bot: float, refine: int = 1) -> Grid:
    """Cylinder for reduction and transition, frustum for cooling. Finer cells at the charge end."""
    def section(h, n, ratio):
        w = np.geomspace(1.0, ratio, n)
        return h * w / w.sum()

    dz = np.concatenate([section(h_red, 34 * refine, 3.0 if refine == 1 else 3.0),
                         section(h_tr, 6 * refine, 1.0), section(h_cool, 10 * refine, 1.0)])
    zone = np.concatenate([np.zeros(34 * refine, int), np.ones(6 * refine, int), np.full(10 * refine, 2)])
    zb = np.concatenate([[0.0], np.cumsum(dz)])
    z_cone = h_red + h_tr

    def dia(z):
        return np.where(z <= z_cone, d_m, d_m + (d_bot - d_m) * (z - z_cone) / h_cool)

    d1, d2 = dia(zb[:-1]), dia(zb[1:])
    vol = np.pi * dz * (d1 ** 2 + d1 * d2 + d2 ** 2) / 12
    slant = np.sqrt(dz ** 2 + ((d1 - d2) / 2) ** 2)
    wall = np.pi * (d1 + d2) / 2 * slant
    nr, nt = 34 * refine, 6 * refine
    return Grid(zb[:-1], dz, (zb[:-1] + zb[1:]) / 2, (d1 + d2) / 2, vol, vol / dz, wall, zone,
                i_bustle=nr - 1, i_offtake=nr + nt, i_transition_ng=nr + nt - 1)
