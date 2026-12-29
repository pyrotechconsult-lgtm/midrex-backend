# Check against published shafts

Run `python -m tools.literature_check`. The test suite holds these results inside fixed bounds. Plants are anonymised.

| Quantity | Industry-A | Model | Industry-B | Model | Industry-C | Model |
|---|---:|---:|---:|---:|---:|---:|
| DRI, t/h | 119.2 | 120.1 | 26.4 | 27.4 | 100.0 | 100.0 |
| Metallization, % | 93.8 | 93.4 | 93.0 | 93.5 | 93.7 | 95.6 |
| Carbon, wt % | 2.00 | 1.96 | 2.00 | 0.87 | not given |  |
| Top gas, kNm³/h | 193.0 | 193.0 | not given |  | not given |  |
| Top gas temperature, °C | 285 | 367 | not given | 473 | not given | 361 |
| Top H₂, % wet | 40.3 | 38.0 | 37.0 | 40.7 | not given |  |
| Top CO, % wet | 19.6 | 17.8 | 18.9 | 20.5 | not given |  |
| Top H₂O, % wet | 19.0 | 21.5 | 21.2 | 18.7 | not given |  |
| Top CO₂, % wet | 17.1 | 16.8 | 14.3 | 14.3 | not given |  |
| Top CH₄, % wet | 2.95 | 4.89 | not given | 2.86 | not given | 1.77 |
| Top H₂, % dry | not given |  | not given |  | 49.0 | 47.7 |
| Top CO, % dry | not given |  | not given |  | 23.6 | 24.3 |
| Top CO₂, % dry | not given |  | not given |  | 21.3 | 24.2 |

**What changed from version 1.** Metallization error on Industry-B fell from +6.1 to +0.5 points. Top-gas error on Industry-A fell from +118 to +82 °C.

**Sources.** Industry-A: geometry and bustle flows from Metals 2020, 10, 367, Tables 2 and 3; outlet from Materials 2018, 11, 1865, Table 4. Industry-B and Industry-C: Chemical Engineering Journal 104 (2004) 35, re-tabulated in Materials 2018, 11, 1865 and Journal of Cleaner Production 427 (2023) 139081.

**Assumed, because the sources do not state it.** Bustle pressure 2.4 bar abs, bustle N₂, CH₄ and N₂ split for B and C, voidage, ore moisture 0.5 to 1 %, charge temperature 25 °C, cooling gas flow and composition, transition gas (none).

## Plants left out of the fit

One kinetic set and one gas distribution serve all three plants. Only pellet density, pellet size, vessel and operating data differ. To see how well this travels, the fit was repeated with plants held out:

| Test | Metallization error, points |
|---|---:|
| Industry-B, fitted on A | +2.6 |
| Industry-C, fitted on A | +2.3 |
| Industry-B, fitted on A and C | +3.3 |
| Industry-C, fitted on A and B | +2.2 |

**Expect an uncalibrated error of 2 to 3 points on a new plant.** That is why site calibration comes before any advice.

## Why the top gas is still too hot

1. The Industry-A data are sound. A reconciliation that allows every reading its own error closes H, C, O, N and heat with χ² of about 9 and no correction above 1.3 standard deviations. It settles at 3.2 % CH₄ and 279 °C.
2. In the model CH₄ is at reforming equilibrium along the reaction front. Faster reforming does not lower it. More than 20 variants of rates and gas distribution stayed between 353 and 372 °C.
3. Magnetite sets a pinch. With this gas it cannot reduce below about 600 °C, so the gas leaves that level hot and only the cold charge cools it further.
4. A wet or cold charge closes part of the gap: -34 K for moisture from 1 to 3 %, -13 K for charge at −10 °C. The papers give neither.
5. Other published models of the same plant leave 3.9 and 4.2 % CH₄ and report 284 to 312 °C. The remaining difference from them is not explained.

At a site, the fitted top-gas offset absorbs this bias and is shown openly. Do not read it as a measurement error.
