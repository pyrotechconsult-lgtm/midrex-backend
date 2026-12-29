# DRI shaft twin, backend

FastAPI service for a synthetic digital twin of a gas-based moving-bed DRI shaft. It solves a dynamic two-zone furnace, lining, recycle loop and reformer, runs advisory controllers, and calibrates to a plant's own data. It has no route that writes to equipment.

MIDREX is a trademark of Midrex Technologies, Inc. This software is independent and uses no licensor design data.

## Run it

Python 3.12. From this folder:

```bash
python3.12 -m venv .venv && . .venv/bin/activate          # Windows: py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:8080,http://127.0.0.1:8080` | Exact browser origins, comma separated. `*` is refused |
| `RESIDUAL_JSON` | shipped synthetic artifact | Residual model file |
| `MAX_PARALLEL_RUNS` | 2 | Compute slots. Extra requests wait, then get 429 |
| `QUEUE_SECONDS` | 8 | Longest wait for a slot |
| `SITE_API_KEY` | unset | 16 or more characters mounts the authenticated `/site/v1` routes. Leave unset on a public service |
| `SITE_DB` | `site_log.sqlite3` | Append-only log for the site edition |

## Endpoints

| Route | Purpose |
|---|---|
| `GET /health` | Status, versions, loaded models |
| `GET /api/v1/defaults`, `POST /api/v1/run` | Reference benchmark with ML residual and MPC |
| `GET /api/v1/plant/options`, `GET /api/v1/plant/thermo` | Presets, input metadata, equilibrium curves |
| `POST /api/v1/plant/steady` | Shaft, lining, loop, balances, cost |
| `POST /api/v1/plant/transient` | Time trajectory with closure at every step, resumable from a returned state |
| `POST /api/v1/plant/supervisory` | Closed-loop controller test and first move |
| `POST /api/v1/plant/map`, `/compare` | Operating map, up to four cases |
| `POST /api/v1/plant/calibrate` | Fit site factors to operating periods and judge them on held-out periods |
| `POST /api/v1/plant/replay` | Follow a plant log and score against the laboratory |
| `POST /api/v1/plant/optimise` | Steady set-points for best margin, cost or output, with the worth of each limit |
| `POST /api/v1/plant/lining-warmup` | Transient wall conduction |
| `POST /api/v1/plant/reconcile`, `/estimate` | Reconciliation, Kalman filter |

`{}` runs the defaults. Invalid or infeasible input returns 422 with field, reason and action. A valid case with unsafe conditions returns 200 with a blocked recommendation.

## Layout

```text
app/shaft.py ml.py control.py schema.py    reference benchmark
app/plant/thermo.py kinetics.py            equilibria, enthalpies, rates
app/plant/bed.py zoned.py                  moving bed, ring and core
app/plant/geometry.py refractory.py        vessel and lining
app/plant/loop.py model.py                 gas loop, results
app/plant/supervisory.py estimation.py     control and estimation
app/plant/sitework.py literature.py        calibration, replay, set-points, published plants
app/site/                                  optional tag contract, mapping, append-only log
tools/                                     constants fit, warm starts, literature check, example export
```

After changing kinetics or geometry run `python tools/build_warm_states.py`, `python -m tools.build_literature`, then the tests.

## Train a residual

```bash
python train_residual.py --csv aligned.csv --out my_residual.json
RESIDUAL_JSON=my_residual.json python -m uvicorn app.main:app
```

`examples/aligned_template.csv` gives the columns. It holds no data. Records need unique, increasing timestamps with offsets, and at least 60 aligned steady rows.

See `MODEL_CARD.md`, `docs/MODEL_REFERENCE.md`, `docs/ASSUMPTIONS.md`, `docs/DATA_DICTIONARY.md` and `docs/LITERATURE_CHECK.md`.
