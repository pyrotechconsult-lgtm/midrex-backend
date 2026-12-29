"""Reference demonstration: regression table, balances, ML, MPC and acceptance scenarios 1-6."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import train_residual
from app import control, ml, shaft
from app.schema import RunRequest

MODEL = ml.ResidualModel.load()


def go(**groups):
    base = RunRequest().model_dump()
    for k, v in groups.items():
        base[k] = {**base[k], **v} if isinstance(v, dict) and isinstance(base[k], dict) else v
    return control.run(RunRequest.model_validate(base), MODEL)


class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = go()

    def test_table(self):
        c, m, p = self.r["current"], self.r["mpc"], self.r["mpc"]["predicted"][-1]
        for got, want, tol in (
                (c["dry_ore_tph"], 236.334, .001), (c["oxygen_removed_tph"], 65.5080, .002), (self.r["ml"]["raw_physics_met_pct"], 94.2642, .002),
                (self.r["ml"]["applied_pp"], -.1127, .002), (c["met_pct"], 94.1516, .002), (c["carbon_pct"], 2.1370, .002), (c["dri_tph"], 174.5562, .003),
                (c["top_gas"]["wet_knm3h"], 339.0338, .003), (c["top_gas"]["dry_knm3h"], 274.5766, .003), (c["top_gas"]["temperature_c"], 465.59, .05),
                (c["energy_gjt"], 2.42547, .001), (m["first"]["temperature_c"], 938, .001), (m["first"]["flow_knm3h"], 336, .001), (m["first"]["ch4_pct"], 3.45, .001),
                (p["met_pct"], 95.1668, .003), (p["carbon_pct"], 2.0750, .003)):
            self.assertAlmostEqual(got, want, delta=tol)
        self.assertEqual(p["minute"], 180)

    def test_closure(self):
        z = self.r["current"]["closure"]
        self.assertLess(abs(z["mass_kgh"]), 1e-6)
        self.assertLess(abs(z["energy_gjh"]), 1e-8)
        for e, v in z["atoms_kmolh"].items():
            self.assertLess(abs(v), 1e-7, e)
        for part in ("bustle", "top_gas"):
            for basis in ("wet_pct", "dry_pct"):
                d = self.r["current"][part][basis]
                self.assertAlmostEqual(sum(d.values()), 100, places=9)
                self.assertGreaterEqual(min(d.values()), 0)
        self.assertAlmostEqual(self.r["current"]["product"]["constituent_sum_pct"], 100, places=9)

    def test_independent_iron_and_oxygen(self):
        """Hand balance that does not call the model's balance function."""
        dry = 238 * 0.993
        fe = dry * (0.95 * 0.674 + 0.05 * 0.65)
        c = self.r["current"]
        self.assertAlmostEqual(c["dri_tph"] * c["product"]["fe_total_pct"] / 100, fe, places=9)
        o_in = (fe / 55.845 - dry * .006 / 71.844) * 1.5 * 15.999 + dry * .006 / 71.844 * 15.999
        o_out = c["dri_tph"] * c["product"]["feo_pct"] / 100 * 15.999 / 71.844
        self.assertAlmostEqual(o_in - o_out, c["oxygen_removed_tph"], places=9)

    def test_steady_and_metallization_differ_from_oxygen_removal(self):
        c = self.r["current"]
        self.assertGreater(c["oxygen_removal_pct"], c["met_pct"] + 1)

    def test_deterministic(self):
        a, b = copy.deepcopy(self.r), go()
        a["mpc"].pop("wall_ms"), b["mpc"].pop("wall_ms")
        self.assertEqual(json.dumps(a), json.dumps(b))


class Bases(unittest.TestCase):
    def test_dry_wet_round_trip(self):
        n = np.array([100, 60, 20, 10, 5, 5.0])
        wet = shaft.composition(n, False)
        back = shaft.dry_to_wet(shaft.composition(n, True), wet["H2O"] / 100)
        for k in wet:
            self.assertAlmostEqual(wet[k], back[k], places=10)

    def test_coating_enters_product_once(self):
        a, b = go()["current"], go(feed={"coating_kg_t": 5})["current"]
        self.assertAlmostEqual(b["coating_tph"], 236.334 * 5 / 1000, places=9)
        self.assertGreater(b["product"]["gangue_pct"], a["product"]["gangue_pct"])
        self.assertLess(abs(b["closure"]["mass_kgh"]), 1e-6)

    def test_high_gangue(self):
        r = go(feed={"pellet_fe_pct": 63.0})
        self.assertGreater(r["current"]["product"]["gangue_pct"], 9)

    def test_water_phase_change_cools_top_gas(self):
        self.assertLess(go(feed={"moisture_pct": 2.4})["current"]["top_gas"]["temperature_c"], go()["current"]["top_gas"]["temperature_c"])

    def test_basicity(self):
        self.assertIsNone(shaft.basicity(1, 1, 0, 0))
        self.assertAlmostEqual(shaft.basicity(1, 1, 3, 1), .5)

    def test_pressure_drop_trends(self):
        f = lambda **g: go(**g)["current"]["pressure_drop_kpa"]
        self.assertGreater(f(feed={"diameter_mm": 9}), f())
        self.assertGreater(f(gas={"flow_knm3h": 360}), f())
        self.assertLess(f(gas={"pressure_bara": 3.2}), f())

    def test_random_inputs_close(self):
        rng = np.random.default_rng(11)
        n = 0
        for _ in range(150):
            try:
                r = go(feed={"wet_tph": rng.uniform(190, 270), "pellet_fe_pct": rng.uniform(64, 69), "lump_pct": rng.uniform(0, 30), "moisture_pct": rng.uniform(0, 3), "reducibility": rng.uniform(.8, 1.15)},
                       gas={"flow_knm3h": rng.uniform(280, 400), "temperature_c": rng.uniform(860, 990), "h2_co": rng.uniform(1, 2.8), "ch4_pct": rng.uniform(1.5, 5.5)})
            except shaft.ModelError:
                continue
            n += 1
            z = r["current"]["closure"]
            self.assertLess(abs(z["mass_kgh"]), 1e-6)
            self.assertLess(max(abs(v) for v in z["atoms_kmolh"].values()), 1e-7)
        self.assertGreater(n, 120)


class Acceptance(unittest.TestCase):
    def test_1_wet_burden(self):
        r, b = go(feed={"moisture_pct": 2.2, "lump_pct": 18}), go()
        self.assertLess(r["current"]["dry_ore_tph"], b["current"]["dry_ore_tph"])
        self.assertGreater(r["current"]["moisture_tph"], 3 * b["current"]["moisture_tph"])
        self.assertLess(r["current"]["met_pct"], b["current"]["met_pct"])
        self.assertEqual(r["mpc"]["status"], "ok")
        if not r["mpc"]["target_attainment"]["reached"]:
            self.assertTrue(r["mpc"]["reasons"])

    def test_2_low_reducibility(self):
        r, b = go(feed={"reducibility": .88}), go()
        self.assertLess(r["ml"]["raw_physics_met_pct"], b["ml"]["raw_physics_met_pct"] - 1)
        self.assertGreaterEqual(r["mpc"]["first"]["temperature_c"], 930)

    def test_3_pressure_and_quality_blocks(self):
        for r in (go(feed={"diameter_mm": 8}, gas={"pressure_bara": 1.8}), go(data_quality="stale"), go(data_quality="bad")):
            self.assertEqual(r["mpc"]["status"], "blocked")
            self.assertIsNone(r["mpc"]["first"])
            self.assertIsNone(r["mpc"]["predicted"])
            self.assertTrue(r["mpc"]["reasons"])

    def test_4_ml_domain(self):
        r = go(feed={"moisture_pct": 3.2})
        self.assertEqual(r["ml"]["applied_pp"], 0)
        self.assertIn("feed.moisture_pct", r["ml"]["outside_features"])
        self.assertEqual(r["mpc"]["status"], "blocked")
        p = go(feed={"moisture_pct": 3.2}, use_ml=False)
        self.assertEqual(p["ml"]["mode"], "physics_only")
        self.assertEqual(p["mpc"]["status"], "ok")

    def test_5_impossible_carbon(self):
        with self.assertRaises(shaft.ModelError) as e:
            go(gas={"ch4_pct": 1}, state={"met_pct": 94, "carbon_pct": 5})
        self.assertIn("CH4", e.exception.reason)

    def test_negative_gangue(self):
        with self.assertRaises(shaft.ModelError):
            shaft.feed_basis(RunRequest().feed.model_copy(update={"pellet_fe_pct": 71.0, "lump_pct": 0.0}))

    def test_6_selected_path(self):
        r = go()
        m = r["mpc"]
        prev = np.array([930, 330, 3.6])
        for j, row in enumerate(m["predicted"]):
            u = np.array([row[k] for k in control.INPUTS])
            self.assertTrue(np.all(np.abs(u - prev) <= control.SLEW + 1e-9))
            self.assertTrue(np.all((u >= control.ABS_LO) & (u <= control.ABS_HI)))
            if j >= 2:
                self.assertTrue(np.allclose(u, prev))
            for k, (lo, hi, *_x) in control.LIMITS.items():
                self.assertTrue(lo <= row[k] <= hi, k)
            prev = u
        self.assertLessEqual(m["objective"], m["hold_objective"] + 1e-9)
        self.assertEqual(m["next_state"]["met_pct"], m["predicted"][0]["met_pct"])
        self.assertLessEqual(m["evaluated"], 729)

    def test_6_receding_horizon(self):
        gas, state = {}, None
        errs = []
        for _ in range(16):
            r = go(gas=gas, state=state)
            self.assertEqual(r["mpc"]["status"], "ok")
            gas, state = r["mpc"]["first"], r["mpc"]["next_state"]
            errs.append(abs(state["met_pct"] - 95))
        self.assertLess(errs[-1], .3)

    def test_no_feasible_candidate(self):
        """The current point passes, but every trajectory crosses a temporary 78-82 % window."""
        keep = control.LIMITS["met_pct"]
        try:
            control.LIMITS["met_pct"] = (78, 82, *keep[2:])
            r = go(state={"met_pct": 80, "carbon_pct": 2})
        finally:
            control.LIMITS["met_pct"] = keep
        self.assertGreater(r["mpc"]["evaluated"], 100)
        self.assertEqual(r["mpc"]["status"], "blocked")
        self.assertIsNone(r["mpc"]["first"])


class Residual(unittest.TestCase):
    def test_reproducible_artifact(self):
        a = train_residual.synthetic()
        np.testing.assert_allclose(a["coefficients"], MODEL.a["coefficients"], rtol=1e-9)
        self.assertLess(a["holdout_mae_pp"], a["baseline_mae_pp"] / 3)

    def test_artifact_rejection(self):
        good = train_residual.synthetic()
        for change in ({"schema": "x"}, {"features": good["features"][::-1]}, {"coefficients": good["coefficients"][:-1]}, {"low": good["high"]},
                       {"coefficients": [float("nan")] * 12}, {"bound_pp": 5}, {"holdout_mae_pp": None}):
            with self.assertRaises(ml.ArtifactError):
                ml.validate_artifact({**good, **change})

    def test_bound(self):
        a = train_residual.synthetic()
        a["coefficients"] = [9.0] + [0.0] * 11
        x = [930, 1386, 67.4, 5, .7, 1.55, 3.6, 1]
        self.assertEqual(float(ml.ResidualModel(a).predict(x)[0]), ml.BOUND_PP)

    def test_csv_trainer(self):
        rng = np.random.default_rng(2)
        need = ["timestamp", "lab_met_pct"] + [f"feed.{k}" for k in train_residual.Feed.model_fields] + [f"gas.{k}" for k in train_residual.Gas.model_fields]
        d = RunRequest().model_dump()
        rows = []
        for i in range(80):
            row = {f"feed.{k}": v for k, v in d["feed"].items()} | {f"gas.{k}": v for k, v in d["gas"].items()}
            for k, lo, hi in (("gas.temperature_c", 900, 960), ("gas.flow_knm3h", 300, 360), ("feed.pellet_fe_pct", 66, 68.5), ("feed.lump_pct", 0, 15), ("feed.moisture_pct", .2, 2),
                              ("gas.h2_co", 1.3, 1.9), ("gas.ch4_pct", 2.5, 4.5), ("feed.reducibility", .9, 1.1)):
                row[k] = rng.uniform(lo, hi)
            row |= {"timestamp": f"2026-01-{1 + i // 4:02d}T{6 * (i % 4):02d}:00:00+05:30", "lab_met_pct": rng.uniform(93, 95)}
            rows.append(row)
        with tempfile.TemporaryDirectory() as t:
            def write(rs, name="a.csv"):
                p = Path(t) / name
                with p.open("w", newline="") as fh:
                    w = csv.DictWriter(fh, need)
                    w.writeheader()
                    w.writerows(rs)
                return p
            art = train_residual.from_csv(write(rows))
            ml.validate_artifact(art)
            for bad in ({"lab_met_pct": ""}, {"timestamp": rows[2]["timestamp"]}, {"timestamp": "2026-02-01T00:00:00"}, {"gas.co2_pct": 40}):
                r2 = copy.deepcopy(rows)
                r2[3] |= bad
                with self.assertRaises(SystemExit):
                    train_residual.from_csv(write(r2, "b.csv"))


if __name__ == "__main__":
    unittest.main()
