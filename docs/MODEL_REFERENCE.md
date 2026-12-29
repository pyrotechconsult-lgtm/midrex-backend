# Technical reference: DRI shaft twin

Version 2.0.0. Extractmet Private Limited.

This document describes what the software solves, with units, so that a reviewer can check it against the source. The shaft is a solid-state reactor. No slag or liquid metal forms, so there is no dissolution of solids into a melt and no melt kinetics. Carbon pickup into iron is modelled as cementite formation.

## 1. Boundaries

The shaft model runs from the stockline to the discharge: reduction zone, transition zone and cone. Bustle gas enters at the bottom of the reduction zone. Natural gas can enter the transition zone. In cold-DRI mode cooling gas enters at the cone bottom and most of it leaves at the top of the cone, while a chosen share slips upward. In hot-DRI and HBI mode the cone receives only nitrogen seal gas.

The loop model takes top gas from the shaft and returns bustle gas. It covers dust and water removal, recycle split, compression, natural gas addition, feed preheat, reforming, burners, heat recovery and stack.

Depth z increases downward. Solids flow down, gas flows up. Pressures are absolute. Gas volumes are at 273.15 K and 101.325 kPa.

## 2. Shaft furnace

### 2.1 Two zones

A real shaft does not have one temperature across its width. Bustle gas enters at the wall and fades inward, while a share of the cooling gas rises through the middle. The model therefore solves two moving beds side by side:

| Zone | Share of section | Gas it receives |
|---|---|---|
| Ring | 77 % | Bustle gas, transition natural gas, 30 % of the rising cooling gas |
| Core | 23 % | 70 % of the rising cooling gas, then ring gas that turns inward |

Solids descend at one speed. The core share of the gas grows with height h above the bustle, for core area share φ, flux ratio γ, penetration length λ in shaft radii R and the starting share s₀ set by the rising cooling gas:

```text
s(h) = φγ - (φγ - s0) exp[-h/(λR)]        shipped values φ = 0.23, γ = 0.83, λ = 0.9
```

The inward flow carries the ring gas at its local composition and temperature. It runs one way, so ring and core are solved in turn at each step, and every element and the enthalpy still close over the whole shaft. Radial mixing by dispersion is left out: for these pellets and velocities it is below 1 % of the core flow per metre. A core share of zero returns the single column.

### 2.2 Unknowns

In each zone, each of the 50 finite volumes has 16 unknowns: concentrations of Fe₂O₃, Fe₃O₄, FeO, Fe, Fe₃C, free C, liquid H₂O and inert gangue; solids temperature; upward flows of H₂, CO, H₂O, CO₂, CH₄ and N₂; and gas temperature. That gives 1,600 equations per step.

### 2.3 Conservation

For solid species i in cell j with volume V and volumetric solids flow q:

```text
V (c[i,j] - c_old[i,j]) / dt = q (c[i,j-1] - c[i,j]) + V Σ_r ν[i,r] R[r,j]
```

For gas species, with injection S and drawn fraction w:

```text
G[i,j] = (1 - w[j+1]) G[i,j+1] + S[i,j] + V Σ_r ν[i,r] R[r,j]
```

Solids enthalpy U uses formation plus sensible enthalpy, so reaction heat appears once and only once:

```text
V (U[j] - U_old[j]) / dt = q (U[j-1] - U[j]) - V E[j] - Q_wall[j]
gas:   H[j] = (1 - w[j+1]) H[j+1] + H_inj[j] + V E[j]
E = -h_gs a (Tg - Ts) + Σ_i ω[i] h[i](T*)      T* = Ts if gas i is formed, Tg if consumed
```

Gas is quasi-steady. The code reports the ratio of gas moles to solids moles in the bed, about 0.1 %.

### 2.4 Numerical method

Upwind finite volumes, implicit Euler in time. The gas and solid equations are solved together by Newton iteration on a block-tridiagonal Jacobian with backtracking. Bed pressure and wall conductance are updated between solves. A failed or negative solution is rejected and the step is halved. Nothing is clipped to hide an error.

The steady state uses the same equations with a growing pseudo-time step, then a full Newton solve and repeated coefficient updates until they stop changing.

| Check | Result |
|---|---|
| Element closure, worst step of a 12 h transient, 10 min steps | about 3×10⁻¹⁰ kmol/h |
| Mass closure, worst step | about 8×10⁻⁹ kg/h |
| Energy closure, worst step | about 3×10⁻⁷ MJ/h |
| Metallization, 50, 100 and 200 cells | 94.9, 95.7, 96.0 % |
| Metallization at 12 h with 20, 10 and 5 min steps | agree within 0.002 pp |
| Cold start against warm start, solids temperature | agree within 10⁻⁷ K |
| Same inputs reached by different paths | same state within 10⁻³ K |

Closure proves that the arithmetic is consistent. It does not show agreement with a plant.

## 3. Reactions

| Reaction | Heat at 298 K, kJ/mol |
|---|---:|
| 3 Fe₂O₃ + H₂ ⇌ 2 Fe₃O₄ + H₂O | −7 |
| Fe₃O₄ + H₂ ⇌ 3 FeO + H₂O | +63 |
| FeO + H₂ ⇌ Fe + H₂O | +30 |
| ¼ Fe₃O₄ + H₂ ⇌ ¾ Fe + H₂O, below about 570 °C | +38 |
| 3 Fe₂O₃ + CO ⇌ 2 Fe₃O₄ + CO₂ | −48 |
| Fe₃O₄ + CO ⇌ 3 FeO + CO₂ | +22 |
| FeO + CO ⇌ Fe + CO₂ | −11 |
| ¼ Fe₃O₄ + CO ⇌ ¾ Fe + CO₂, below about 570 °C | −3 |
| CO + H₂O ⇌ CO₂ + H₂ | −41 |
| CH₄ + H₂O ⇌ CO + 3 H₂ | +206 |
| CH₄ ⇌ C + 2 H₂ | +75 |
| 2 CO ⇌ C + CO₂ | −172 |
| 3 Fe + C ⇌ Fe₃C | +25 |
| H₂O(l) ⇌ H₂O(g) | +44 |
| C + FeO → Fe + CO | +162 |

The 15 rate paths have stoichiometric rank 8. They are kinetic paths that share one consistent set of equilibrium constants, so a closed cycle cannot create energy. Dry reforming is steam reforming minus the shift, so it is not listed separately.

### 3.1 Equilibrium and enthalpy

Gas heat capacities are fitted to NIST Shomate equations (`tools/fit_thermo.py`). Hematite, magnetite, wüstite and iron enthalpies are fitted to NIST-JANAF tables (`tools/fit_solids.py`) within 3 % at 600, 800 and 1,000 K.

```text
ln K(Fe2O3→Fe3O4) = 4.91 + 6235/T
ln K(Fe3O4→FeO)   = 4.678 - 3969/T
ln K(FeO→Fe)      = -2.700 + 2252/T
ln K with H2      = ln K with CO - ln K(water-gas shift)
```

The last two lines cross at 570 °C with CO₂/CO near 1. The magnetite line is drawn through that triple point and the wüstite-magnetite oxygen buffer at 900 °C, where it gives 78.5 % CO₂. A textbook free energy (29,790 − 38.28 T J/mol) gives about 82 % there.

**Corrected in version 2.** Version 1 used ln K = 2.13 − 2050/T for magnetite, which gives 59 % CO₂ at 900 °C, and heat capacities that left magnetite about 16 % and hematite 8 % short of enthalpy at 800 K. Both errors made the top gas too hot.

### 3.2 Oxide reduction rate

Each step uses a shrinking interface with three resistances in series, per external pellet area:

```text
R = a_ext (C_X - C_XO/K) / [ (1 + 1/K)/k_f + (1 + 1/K) r0 (1 - ρ)/(ρ D_e) + 1/(k ρ²) ] × availability × reducibility and pellet density in k
ρ  = cube root of the unreacted fraction inside the interface
k_f from Sh = 2 + 1.1 Re^0.6 Sc^(1/3)       D_e = D_m × porosity/tortuosity
k  = k(1173 K) exp[-Ea/R (1/T - 1/1173)] × fitted multiplier
```

Reverse reaction follows from the sign of the driving force and needs the reduced phase to be present. The last 4.7 % of iron, adjusted for size, reducibility and temperature, reduces slowly. This lumps trapped wüstite and size spread.

Dense pellets reduce more slowly. From published fits to 3.4 and 4.7 g/cm³ pellets, the interface rate is halved and layer diffusion is divided by three over that range, with a log-linear rule between them.

### 3.3 Gas and carbon reactions

Shift, reforming, cracking and Boudouard rates are proportional to reduced iron, with a contribution from iron oxides for the shift. Each uses a driving force scaled by K/(1+K), which keeps both directions bounded. Reforming and cracking start only near 50 % reduction, because they are not observed on oxide. Methane formation, the reverse of reforming, is held to 2 % of the forward activity: at full activity it ignites cell by cell in the cone and gives several steady states for one set of inputs. Carbon beside wüstite reacts directly to iron and CO. Cementite forms from free carbon and iron up to a C/Fe ratio of one third. Drying follows the vapour-pressure difference.

### 3.4 Pressure and heat transfer

```text
dP/dz = 150 μ (1-ε)² u/(ε³ d²) + 1.75 ρ (1-ε) u²/(ε³ d)
Nu    = 2 + 1.1 Re^0.6 Pr^(1/3)
```

## 4. Lining and shell

Heat leaves the bed through the hot face, each lining layer and the shell, then by natural and wind convection plus radiation. Radial conduction uses ln(r₂/r₁)/k with temperature-dependent k. The shell balance is iterated:

```text
h_conv = (h_free³ + h_forced³)^(1/3)      h_free = 1.31 ΔT^(1/3)      h_forced = 4.3 v^0.8
h_rad  = ε σ (Ts² + Ta²)(Ts + Ta)
```

The loss enters the solids enthalpy balance, so a worn or thinner lining changes the bed solution. Wear is subtracted from the hot face in the reduction and transition zones. A separate implicit solver shows the warm-up of the wall over days.

## 5. Gas loop

Four actions are solved so that the reformed gas meets the bustle flow, CH₄, H₂O+CO₂ and H₂/CO: recycle split, process natural gas, enrichment gas and scrubber exit temperature. The reformer outlet is at shift equilibrium and at steam-reforming equilibrium with a chosen approach. Burners use unrecycled top gas first, then natural gas. Heat recovery supplies feed and air preheat, and the stack temperature follows from the balance.

In closed mode the nitrogen level and the H₂O to CO₂ split are fed back to the shaft until they change by less than 0.01 %. The plant carbon balance is reported with its residual.

Reference 6.5 m case: 9.33 GJ/t net energy, 84 kWh/t, 459 kg direct CO₂/t saleable DRI. These are model results, not guarantees.

## 6. Supervisory controller

| Item | Setting |
|---|---|
| Inputs | Bustle temperature, bustle flow, CH₄, ore charge |
| Controlled | Metallization at the bustle, carbon after transition |
| Limited | Top gas temperature, pressure drop, hottest solids, minimum metallization |
| Interval, horizon | 15 min, 10 h |
| Moves | At 0, 0.25, 0.5, 1, 2 and 4 h |
| Solver | Quadratic program as a least-distance problem, solved by non-negative least squares |

Step responses come from the exact Jacobian of the bed at the starting point. The controller is then tested on the nonlinear bed with a disturbance it cannot see, sensor noise, rate limits and saturation. Input limits are hard. Output limits are soft with a high penalty and a safety back-off, because a disturbance can make a hard output limit impossible.

Reference test, reducibility falling to 0.88 after one hour, 12 h:

| Measure | Controller | Unchanged inputs |
|---|---:|---:|
| Metallization error, pp h | 3.52 | 31.92 |
| Carbon error, wt % h | 1.04 | 5.89 |
| Final metallization error, pp | −0.02 | −2.81 |
| Mean production, t/h | 197.6 | 198.5 |
| Gas energy consumed, GJ/t | 5.27 | 5.07 |

The run starts 2.1 points below the 94.5 % target at the bustle, and the ore change costs about another 0.7. The controller recovers quality and uses 0.20 GJ/t more gas energy to do it. This tests software behaviour. It is not a savings claim. The process and controller share the same physics, and the metallization at the bustle is assumed to be measurable with small noise, which a site must establish.

A recommendation is blocked when data are stale or bad, when the current point breaks a limit or when no solution exists.

## 7. Data and estimation

**Reconciliation.** Weighted least squares on 17 streams with H, C, O and N balances. A chi-square test finds inconsistent data and a measurement test names suspects. Streams with the same balance signature are named together.

**Estimation.** An extended Kalman filter tracks metallization, carbon and reducibility. A laboratory result corrects the state at its sample time and later steps are replayed. Displayed estimates use only what was available at that moment. In the reference test the mean metallization error is 0.15 pp, against 0.29 pp when using the last laboratory value.

Both use simulated instruments.

## 8. Working with plant data

### 8.1 Site calibration

Input is a table of steady periods, each marked *fit* or *check*. The fit minimises squared errors divided by measurement variance, plus a penalty for leaving the shipped value:

```text
J(x) = Σ [(model - measured)/σ]² + Σ (x/σ_prior)²
```

Steps use Gauss-Newton with sensitivities from the exact Jacobian. Reported ranges are ±1.96 posterior standard deviations. *Learned from data* is 1 − (posterior/prior variance); below 50 % the data did not identify that parameter. Strongly correlated pairs are listed. The *check* periods never enter the fit, and only they decide acceptance: metallization 0.6 %, carbon 0.12 wt %, top gas 15 °C, pressure drop 5 kPa.

### 8.2 Log replay

The dynamic bed follows the logged inputs. A slow bias learns from laboratory results only after their stated delay. The score compares three things on the same samples: the model, the model with that bias, and the last laboratory value simply held.

### 8.3 Set-point search

Sequential quadratic programming on the full plant model, with a trust region and the recycle composition settled again at the answer. For each active limit the search reports what one more unit would be worth per hour.

### 8.4 Test on a synthetic plant

`tools/make_demo_plant.py` builds a hidden plant by changing kinetics, core size and voidage, adding a top-gas offset, unmeasured ore drift and noise.

| Test | Before | After |
|---|---:|---:|
| Metallization, held-out periods, mean error | 1.58 % | 0.16 % |
| Carbon, held-out periods | 0.08 wt % | 0.03 wt % |
| Top gas, held-out periods | 58.6 °C | 2.6 °C |
| Metallization in a 72 h replay, against 0.36 % for the held laboratory value | 0.35 % with bias only | 0.26 % |

The hidden plant shares the model's equations, so a real plant will do worse. The test shows that the workflow finds the right parameters and rejects weak data.

## 9. Reference benchmark

Sections 3 to 7.1 of the master prompt are implemented separately in `app/shaft.py`, `app/ml.py` and `app/control.py`. Every value of its regression table is reproduced within tolerance and is locked by `tests/test_twin.py`.

## 10. References

1. Parisi D.R., Laborde M.A. (2004). Modeling of counter current moving bed gas-solid reactor used in direct reduction of iron ore. *Chemical Engineering Journal* 104(1-3), 35-43. https://doi.org/10.1016/j.cej.2004.08.001
2. Hamadeh H., Mirgaux O., Patisson F. (2018). Detailed Modeling of the Direct Reduction of Iron Ore in a Shaft Furnace. *Materials* 11(10), 1865. https://doi.org/10.3390/ma11101865
3. Béchara R., Hamadeh H., Mirgaux O., Patisson F. (2018). Optimization of the Iron Ore Direct Reduction Process through Multiscale Process Modeling. *Materials* 11(7), 1094. https://doi.org/10.3390/ma11071094
4. Béchara R., Hamadeh H., Mirgaux O., Patisson F. (2020). Carbon Impact Mitigation of the Iron Ore Direct Reduction Process through Computer-Aided Optimization and Design Changes. *Metals* 10(3), 367. https://doi.org/10.3390/met10030367
5. Shams A., Moazeni F. (2015). Modeling and Simulation of the MIDREX Shaft Furnace: Reduction, Transition and Cooling Zones. *JOM* 67(11), 2681-2689. https://doi.org/10.1007/s11837-015-1588-0
6. Quatravaux T., Barros J., Gardin P., Lucena G. (2021). Adaptation of the Rist Operating Diagram as a Graphical Tool for the Direct Reduction Shaft. *Metals* 11(12), 1953. https://doi.org/10.3390/met11121953
7. Dutta S.K., Chokshi Y.B. (2020). Thermodynamics of Reduction, in *Basic Concepts of Iron and Steel Making*. Springer. https://doi.org/10.1007/978-981-15-2437-0_10
8. Ribeiro T.R. et al. (2021). Steam Reforming of Methane on Sponge Iron: Influence of Gas Composition on Reaction Rate. *ISIJ International* 61(1), 182-189. https://doi.org/10.2355/isijinternational.ISIJINT-2019-477
9. NIST-JANAF Thermochemical Tables, Fe-030 and Fe-032. https://janaf.nist.gov/tables/Fe-032.html
10. NIST Chemistry WebBook, SRD 69. https://webbook.nist.gov/chemistry/
11. *Journal of Cleaner Production* 427 (2023) 139081. Re-tabulated plant data.
12. *Kobelco Technology Review* 29 (2010). Shaft diameters and capacities.
