# Model card

## Models in this service

| Model | Version | Purpose | Evidence |
|---|---|---|---|
| Reference benchmark | benchmark-1.0.0 | Reproducible algebraic snapshot, quality lags, MPC demonstration | Regression table reproduced within every tolerance |
| Residual learner | residual-synthetic-1.0.0 | Bounded ±0.65 pp correction on benchmark metallization | Seed 482, 640 training and 160 test rows. Holdout MAE 0.057 pp against 0.259 pp with no correction |
| Two-zone plant model | plant-2.0.0 | Dynamic ring and core, lining, gas loop | Balances, mesh and step refinement, three published plants with hold-out tests |
| Supervisory controller | plant-2.0.0 | Advisory inputs for the simulated plant | Closed-loop tests against the nonlinear bed |
| Estimators | plant-2.0.0 | Reconciliation and delayed-lab filtering | Simulated instruments with known truth |
| Site calibration, replay, set-point search | plant-2.0.0 | Fit to a plant, score against its laboratory, propose targets | Hidden synthetic plant recovered inside its 95 % ranges |

## Intended use

Training, process studies, controller development and preparation of a site project. **Not for** setting equipment, trip values, guarantees, licensing design or safety decisions. No model here has been calibrated on your plant.

## Residual learner

Trained on an invented bias function. Its accuracy says nothing about a real furnace. Outside its fitted bounds the correction is zero and hybrid advice is blocked. The API reports a multivariate distance for drift monitoring. Artifacts are JSON, checked for schema, order, finiteness and bound. A site artifact needs contiguous campaign validation and written approval before use, and `RESIDUAL_JSON` can be pointed back at the previous file to roll back.

## Shaft calibration

Rate constants start from published three-interface values. Multipliers, core share and gas penetration were fitted together to three published shafts with bounded priors. Held-out plants show metallization errors of +2.2 to +3.3 points. Top gas is 82 °C too hot for the one plant that reports it. See `docs/LITERATURE_CHECK.md`.

The fit belongs to the 50-cell grid. Refining to 200 cells raises discharge metallization by about 1.2 points, so refit after changing the grid.

## Known limits

- Two zones, not a smooth radial profile. Channelling, solids speed differences and size segregation are not resolved.
- Industry-B carbon is 1.1 wt % low, probably because its cooling-zone gas is not published.
- FeO is stoichiometric, which matches the usual laboratory basis. Real wüstite is iron deficient.
- Gas is quasi-steady. Gas holdup is about 0.1 % of solids moles.
- Natural gas is CH₄ with small CO₂ and N₂. Heavier hydrocarbons, sulphur, catalyst ageing and oxygen injection are left out.
- Cooling-gas composition is an input, and its make-up is counted as purchased energy and carbon.
- Clustering, pressure-drop and quality screens are illustrative.
- Hydrogen shares far above the natural gas case extrapolate the kinetics. Pure hydrogen needs its own validation.

## Monitoring and change control

Record the model version, artifact version and input snapshot with every result. Predefine drift thresholds with the site. Never promote a retrained model on its test score alone.
