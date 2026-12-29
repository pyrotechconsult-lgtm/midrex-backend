# Data dictionary

Accepted ranges are software limits. They are not operating envelopes. Gas volumes are normal cubic metres at 273.15 K and 101.325 kPa, 22.414 Nm³/kmol. Tonnes are metric. Pressure is absolute.

## Reference benchmark, `POST /api/v1/run`

| Field | Unit and basis | Accepted | Default | Meaning |
|---|---|---|---|---|
| `feed.wet_tph` | t/h wet | 180 to 280 | 238 | Wet ore charge |
| `feed.pellet_fe_pct` | % dry mass | 63 to 69.5 | 67.4 | Pellet total Fe |
| `feed.lump_pct` | % of dry ore | 0 to 35 | 5 | Lump share |
| `feed.lump_fe_pct` | % dry mass | 60 to 69 | 65 | Lump total Fe |
| `feed.feo_pct` | % dry blend | 0 to 8 | 0.6 | FeO in dry blend |
| `feed.moisture_pct` | % wet | 0 to 4 | 0.7 | Feed moisture |
| `feed.coating_kg_t` | kg/t dry | 0 to 8 | 0 | Calcined coating solids |
| `feed.diameter_mm` | mm | 8 to 18 | 12 | Effective particle diameter |
| `feed.reducibility` | - | 0.75 to 1.2 | 1 | Relative reducibility |
| `gas.flow_knm3h` | kNm3/h wet | 260 to 410 | 330 | Bustle gas flow |
| `gas.temperature_c` | degC | 850 to 1000 | 930 | Bustle gas temperature |
| `gas.h2_co` | mol/mol | 0.9 to 3 | 1.55 | H2/CO ratio |
| `gas.ch4_pct` | mol % wet | 1 to 6 | 3.6 | CH4 |
| `gas.h2o_pct` | mol % wet | 0.5 to 6 | 2 | H2O |
| `gas.co2_pct` | mol % wet | 1 to 8 | 3 | CO2 |
| `gas.n2_pct` | mol % wet | 0 to 8 | 2 | N2 |
| `gas.pressure_bara` | bar abs | 1.8 to 4 | 2.5 | Bustle pressure |
| `target.met_pct` | % | 88 to 98 | 95 | Metallization target |
| `target.carbon_pct` | wt % | 0.5 to 3 | 2.1 | Carbon target |
| `target.economy` | - | 0 to 3 | 0.4 | Heat weight in the MPC cost |
| `hdri_c` | degC | 500 to 750 | 650 | Imposed hot discharge temperature |
| `heat_loss_pct` | % inlet sensible heat | 0 to 12 | 4 | Wall heat loss |
| `use_ml` | flag | true or false | true | Apply the bounded residual |
| `data_quality` | flag | good, stale, bad | good | Demonstration quality flag |
| `state` | %, wt % | null, or both met_pct 45 to 100 and carbon_pct 0 to 5 | null | Previous quality for a resumed run |

## Plant model, `/api/v1/plant/*`

| Field | Unit and basis | Accepted | Default | Meaning |
|---|---|---|---|---|
| `design.diameter_m` | m | 3.5 to 9 | 6.5 | Reduction zone inner diameter |
| `design.reduction_height_m` | m | 6 to 16 | 11.0 | Stockline to bustle |
| `design.transition_height_m` | m | 1 to 6 | 2.8 | Bustle to cooling-gas offtake |
| `design.cooling_height_m` | m | 3 to 10 | 6.2 | Cone height |
| `design.bottom_diameter_m` | m | 1.2 to 6 | 3.1 | Discharge diameter |
| `design.wear_mm` | mm | 0 to 200 | 0 | Hot-face wear, reduction and transition |
| `design.ambient_c` | degC | -30 to 55 | 30 | Ambient temperature |
| `design.wind_ms` | m/s | 0 to 20 | 2 | Wind speed |
| `design.emissivity` | - | 0.1 to 1 | 0.85 | Shell emissivity |
| `design.voidage` | - | 0.33 to 0.55 | 0.44 | Bed voidage |
| `design.bulk_density` | kg dry/m3 | 1500 to 2700 | 2100 | Charge bulk density |
| `design.core_area_pct` | % of section | 0 to 45 | 23 | Cool core share, 0 gives one uniform column |
| `design.core_gas_ratio` | - | 0.3 to 1.2 | 0.83 | Core gas flux relative to the mean |
| `design.gas_reach` | radii | 0.2 to 3 | 0.9 | Radial penetration length of the bustle gas |
| `burden.wet_tph` | t/h wet | 15 to 600 | 275 | Wet ore charge |
| `burden.pellet_fe_pct` | % dry | 60 to 69.5 | 67.4 | Pellet total Fe |
| `burden.lump_pct` | % of dry ore | 0 to 40 | 5 | Lump share |
| `burden.lump_fe_pct` | % dry | 58 to 69 | 65 | Lump total Fe |
| `burden.feo_pct` | % dry | 0 to 8 | 0.6 | FeO |
| `burden.moisture_pct` | % wet | 0 to 6 | 1.0 | Moisture |
| `burden.coating_kg_t` | kg/t dry | 0 to 8 | 2.0 | Lime or MgO coating, calcined basis |
| `burden.fines_pct` | % dry | 0 to 5 | 1.0 | Charge carried out with the top gas |
| `burden.diameter_mm` | mm | 6 to 20 | 13 | Mean particle diameter |
| `burden.pellet_density` | g/cm3 | 2.8 to 5 | 3.6 | Apparent pellet density |
| `burden.reducibility` | - | 0.5 to 1.5 | 1.0 | Relative reducibility |
| `burden.temperature_c` | degC | -20 to 60 | 25 | Charge temperature |
| `burden.sio2_share` | - | 0 to 1 | 0.52 | SiO2 share of gangue |
| `burden.al2o3_share` | - | 0 to 1 | 0.16 | Al2O3 share of gangue |
| `burden.cao_share` | - | 0 to 1 | 0.22 | CaO share of gangue |
| `burden.mgo_share` | - | 0 to 1 | 0.07 | MgO share of gangue |
| `gas.flow_knm3h` | kNm3/h wet | 25 to 750 | 284 | Bustle gas flow |
| `gas.temperature_c` | degC | 780 to 1050 | 925 | Bustle gas temperature |
| `gas.h2_co` | mol/mol | 0.8 to 12 | 1.55 | H2/CO ratio |
| `gas.ch4_pct` | mol % wet | 0 to 12 | 5.5 | CH4 |
| `gas.h2o_pct` | mol % wet | 0.3 to 10 | 4.5 | H2O |
| `gas.co2_pct` | mol % wet | 0 to 10 | 2.0 | CO2 |
| `gas.n2_pct` | mol % wet | 0 to 12 | 1.2 | N2 |
| `gas.pressure_bara` | bar abs | 1.5 to 8 | 3.2 | Bustle pressure |
| `lower.cooling_knm3h` | kNm3/h | 0 to 320 | 128 | Cooling gas to the cone |
| `lower.cooling_c` | degC | 20 to 90 | 40 | Cooling gas temperature |
| `lower.cooling_leak_pct` | % | 0 to 40 | 9 | Cooling gas slipping up into the shaft |
| `lower.transition_ng_knm3h` | kNm3/h | 0 to 15 | 3.5 | Natural gas to the transition zone |
| `site.hydrogen` | x | 0.1 to 10 | 1 | Reduction by H2 |
| `site.monoxide` | x | 0.1 to 10 | 1 | Reduction by CO |
| `site.layer` | x | 0.1 to 10 | 1 | Product-layer diffusion |
| `site.residue` | x | 0.05 to 4 | 1 | Hard-to-reduce iron share |
| `site.reforming` | x | 0.02 to 50 | 1 | Reforming on iron |
| `site.carburizing` | x | 0.05 to 20 | 1 | CH4 cracking on iron |
| `loop.reformer_c` | degC | 860 to 1020 | 960 | Reformed gas temperature |
| `loop.approach_k` | K | 0 to 60 | 15 | Equilibrium approach |
| `loop.preheat_c` | degC | 300 to 650 | 540 | Reformer feed preheat |
| `loop.air_preheat_c` | degC | 100 to 700 | 600 | Combustion air preheat |
| `loop.bridgewall_c` | degC | 950 to 1200 | 1080 | Flue gas leaving the reformer box |
| `loop.excess_air_pct` | % | 2 to 40 | 10 | Excess combustion air |
| `loop.h2_makeup_knm3h` | kNm3/h | 0 to 300 | 0 | Supplemental hydrogen |
| `loop.compressor_eff` | - | 0.5 to 0.92 | 0.76 | Isentropic x mechanical efficiency |
| `loop.loop_dp_bar` | bar | 0.3 to 2.5 | 1.0 | Reformer, ducts and scrubber pressure loss |
| `economics.ore_per_t` | /t dry | 0 to 100000.0 | 11500 | Pellet and lump blend |
| `economics.gas_per_gj` | /GJ LHV | 0 to 100000.0 | 850 | Natural gas |
| `economics.hydrogen_per_kg` | /kg | 0 to 100000.0 | 350 | Hydrogen |
| `economics.power_per_kwh` | /kWh | 0 to 1000 | 7.5 | Electricity |
| `economics.water_per_m3` | /m3 | 0 to 10000.0 | 60 | Make-up water |
| `economics.coating_per_t` | /t | 0 to 1000000.0 | 12000 | Coating |
| `economics.product_per_t` | /t DRI | 0 to 1e+06 | 30000 | DRI value or transfer price |
| `economics.fixed_per_t` | /t DRI | 0 to 100000.0 | 2200 | Labour, maintenance, consumables |
| `economics.co2_per_t` | /t CO2 | 0 to 100000.0 | 0 | Carbon price |
| `economics.grid_kgco2_kwh` | kg CO2/kWh | 0 to 2 | 0.71 | Imported power emission factor |

`design.lining_reduction`, `design.lining_transition` and `design.lining_cooling` hold 2 to 6 layers of `{material, thickness_mm}` from the hot face outward. The last layer must be `steel`.

## Calibration and replay files

`POST /api/v1/plant/calibrate` and `/replay`. The operator desk reads the same columns from CSV. Input columns use the plant-model field names above, for example `gas.flow_knm3h`. `examples/demo_periods.csv` and `examples/demo_log.csv` are synthetic samples.

Calibration rows also need `label` and `use` (`fit` or `check`). Replay rows need `t_h`, rising, with gaps of 6 h or less.

| Measured column | Unit | Default 1σ | Meaning |
|---|---|---:|---|
| `met_pct` | % | 0.4 | Metallization |
| `carbon_pct` | wt % | 0.08 | Carbon |
| `top_c` | degC | 8 | Top gas temperature |
| `dp_kpa` | kPa | 3 | Bed pressure drop |
| `dri_tph` | t/h | 3 | DRI rate |
| `top_CO2_dry` | % dry | 0.5 | Top gas CO2 |
| `top_CO_dry` | % dry | 0.5 | Top gas CO |
| `top_H2_dry` | % dry | 0.6 | Top gas H2 |
| `top_CH4_dry` | % dry | 0.3 | Top gas CH4 |

A blank cell means not measured.

## Site tags, `/site/v1/telemetry`

| Tag | Unit | Basis | Accepted | Required for advice | Stale after, min |
|---|---|---|---|---|---|
| `charge.wet_feed_tph` | t/h | wet | 0 to 700 | yes | 30 |
| `charge.lump_share` | % | dry | 0 to 100 | yes | 1440 |
| `charge.moisture_pct` | % | wet | 0 to 12 | yes | 720 |
| `charge.FeT_dry` | % | dry | 50 to 72 | yes | 1440 |
| `charge.FeO_dry` | % | dry | 0 to 15 | yes | 1440 |
| `charge.coating_kg_t` | kg/t | dry | 0 to 10 | no | 240 |
| `bustle.flow_knm3h` | kNm3/h | wet | 0 to 800 | yes | 15 |
| `bustle.T_C` | degC | - | 0 to 1150 | yes | 15 |
| `bustle.P_bara` | bar | abs | 0.9 to 10 | yes | 15 |
| `bustle.H2_pct` | % | wet | 0 to 100 | yes | 30 |
| `bustle.CO_pct` | % | wet | 0 to 100 | yes | 30 |
| `bustle.CO2_pct` | % | wet | 0 to 100 | yes | 30 |
| `bustle.H2O_pct` | % | wet | 0 to 100 | yes | 30 |
| `bustle.CH4_pct` | % | wet | 0 to 100 | yes | 30 |
| `bustle.N2_pct` | % | wet | 0 to 100 | yes | 30 |
| `shaft.dp_kpa` | kPa | diff | 0 to 400 | yes | 15 |
| `shaft.bed_max_C` | degC | - | 0 to 1100 | no | 15 |
| `shaft.shell_max_C` | degC | - | -20 to 500 | no | 240 |
| `top.T_C` | degC | - | 0 to 800 | yes | 15 |
| `top.flow_knm3h` | kNm3/h | wet | 0 to 900 | no | 15 |
| `top.CO2_pct` | % | dry | 0 to 100 | no | 30 |
| `product.DRI_tph` | t/h | - | 0 to 500 | no | 60 |
| `product.Fe_met_pct` | % | - | 0 to 100 | no | 480 |
| `product.Fe_total_pct` | % | - | 0 to 100 | no | 480 |
| `product.carbon_pct` | % | - | 0 to 6 | no | 480 |
| `product.T_C` | degC | - | 0 to 850 | no | 60 |

Each record also carries `event_utc`, `receipt_utc`, `quality`, `sigma`, `source`, `calibration_id` and, for laboratory values, sample and publication times. Null means missing. Zero is a measurement.
