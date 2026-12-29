# Assumptions register

Status: S = synthetic choice, L = literature, E = engineering estimate, N = needs site data. Owner names the discipline that should replace the value.

| ID | Assumption | Value | Status | Consequence if wrong | Owner |
|---|---|---|---|---|---|
| A01 | Benchmark quality surface and lags | Prompt section 4.2 and 5 | S | Benchmark predictions are not plant predictions | Process |
| A02 | Preset diameters and capacities | 4.26 to 7.5 m, 0.2 to 2.5 Mt/y | L | Class label only | Engineering |
| A03 | Preset heights, cone, lining | `app/plant/geometry.py` | E, N | Residence time, pressure drop, wall loss | Mechanical |
| A04 | Kinetic multipliers | `KineticSet` | L, N | Metallization, gas use, controller gains | Metallurgy |
| A05 | Hard-to-reduce iron share | 4.7 % at reference size, reducibility and 850 °C | E, N | Upper limit of metallization | Metallurgy |
| A06 | Oxide equilibria | Triple point at 570 °C, oxygen buffers, H₂ from water-gas shift | L | Gas utilization | Metallurgy |
| A07 | Bed voidage, bulk density | 0.44, 2,100 kg/m³ | E, N | Pressure drop, residence | Raw materials |
| A08 | Hot-face heat transfer | 60 W/m²K | E | Small effect, lining controls | Refractory |
| A09 | Refractory properties | Generic | E, N | Shell temperature, wall loss | Refractory |
| A10 | Cooling gas composition | 45 H₂, 25 CO, 3 H₂O, 10 CO₂, 12 CH₄, 5 N₂ % | E, N | Carbon pickup, make-up energy | Process |
| A11 | Natural gas | 97 CH₄, 1 CO₂, 2 N₂ % | E, N | Loop balance, carbon | Utilities |
| A12 | Reformer approach, preheats, bridgewall | 15 K, 540, 600, 1,080 °C | E, N | Fuel balance, stack loss | Utilities |
| A13 | Auxiliary electricity | 38 kWh/t plus calculated compressors | E, N | Power use | Utilities |
| A14 | Product yield | 98.5 % screened, 96.5 % briquetted | E, N | Saleable output, cost | Operations |
| A15 | Clustering screen | 865 °C plus 12 °C per kg/t coating up to 5 | S, N | Controller limit | Metallurgy |
| A16 | Prices and grid factor | Inputs, INR defaults | S, N | Every cost figure | Commercial |
| A17 | Sensor noise in tests | See `supervisory.py`, `estimation.py` | S, N | Controller and estimator performance | Instrumentation |
| A18 | Gas quasi-steady | Holdup 0.1 % of solids moles | E | Seconds-scale gas transients are not shown | Control |
| A19 | Exported surplus fuel gas | Credited at its heating value | E, N | Net energy when hydrogen is high | Utilities |
| A20 | Core share, core gas ratio, penetration | 23 %, 0.83, 0.9 radii | L, N | Average metallization, core quality | Metallurgy |
| A21 | Cooling gas rising into the shaft | 9 %, of which 70 % takes the core | L, N | Core temperature, carbon | Process |
| A22 | Pellet density rule | Rate ×½, diffusion ×⅓ from 3.4 to 4.7 g/cm³ | L | Metallization with dense pellets | Raw materials |
| A23 | Methane formation on product iron | 2 % of reforming activity | E | Several steady states if set near 1 | Metallurgy |
| A24 | Calibration priors and acceptance limits | `app/plant/sitework.py` | E, N | Trust given to weak data | Process |
| A25 | DRI value in the set-point search | 30,000 INR/t | S, N | Balance of output against cost | Commercial |
