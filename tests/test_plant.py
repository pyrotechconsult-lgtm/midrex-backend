"""Plant model: thermochemistry, bed balances, refinement, wall, loop, control, estimation, literature check."""
import unittest

import numpy as np

from app.plant import bed as bd, estimation as es, geometry as geo, kinetics as kin, loop as lp, model as m, refractory as rf, schema as s, sitework as sw, supervisory as sv, thermo as th, zoned as zn
from tools import literature_check as lit


class Thermo(unittest.TestCase):
    def test_stoichiometry(self):
        self.assertLess(np.abs(th.A_ALL @ th.NU.T).max(), 1e-12)

    def test_rank_is_documented(self):
        self.assertEqual(np.linalg.matrix_rank(th.NU), 8)

    def test_equilibrium_temperatures(self):
        t = np.linspace(600, 1300, 7001)
        k = th.ln_k(t)
        for n, want, tol in (("WGS", 823, 15), ("SMR", 620, 10), ("CRACK", 545, 15), ("BOUD", 703, 10)):
            self.assertAlmostEqual(t[np.argmin(np.abs(k[n]))] - 273.15, want, delta=tol)

    def test_vant_hoff_gas_reactions(self):
        t, d = 1173.15, 0.5
        h = th.reaction_enthalpy(t)
        for i, n in ((8, "WGS"), (9, "SMR"), (10, "CRACK"), (11, "BOUD")):
            slope = (th.ln_k(t + d)[n] - th.ln_k(t - d)[n]) / (2 * d) * th.R * t * t / 1000
            self.assertAlmostEqual(slope, h[i], delta=0.05)

    def test_cycle_consistency(self):
        k = th.ln_k(np.array([900.0, 1100.0, 1200.0]))
        for st in ("HM", "MW", "WF", "MF"):
            np.testing.assert_allclose(k[f"{st}_CO"] - k[f"{st}_H2"], k["WGS"], atol=1e-10)


class Bed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = s.PlantCase()
        cls.r = m.steady_run(cls.case)
        cls.work, cls.bed, cls.b, cls.st = cls.r["_objects"]

    def test_steady_closure(self):
        c = self.r["closure"]
        self.assertLess(abs(c["mass_kgh"]["residual"]), 1e-3)
        self.assertLess(abs(c["energy_mjh"]["residual"]), 1e-2)
        for e, v in c["elements"].items():
            self.assertLess(abs(v["residual"]), 1e-4, e)
        self.assertLess(abs(self.r["heat"]["residual_gjh"]), 1e-5)

    def test_physical_ranges(self):
        k = self.r["kpi"]
        self.assertTrue(92 < k["met_pct"] < 98 and 1 < k["carbon_pct"] < 3 and 300 < k["top_c"] < 500 and 20 < k["dri_c"] < 60)
        self.assertTrue(8 < k["energy_gj_t"] < 11.5 and 350 < k["co2_direct_kg_t"] < 600)
        self.assertGreaterEqual(min(self.st.ann.c.min(), self.st.core.c.min()), -1e-6 * self.bed.ann.cr)
        self.assertGreater(self.st.g.min(), 0)
        self.assertTrue(np.all(np.diff(self.st.p) > 0))
        self.assertLess(self.r["solver"]["gas_holdup_ratio"], 0.01)

    def test_stream_tables_sum(self):
        for q in self.r["streams"]["solids"]:
            self.assertAlmostEqual(sum(q["pct"].values()), 100, places=6)
        dri = next(q for q in self.r["streams"]["solids"] if q["name"] == "DRI")
        self.assertAlmostEqual(dri["tph"], self.r["kpi"]["dri_tph"], places=6)
        self.assertAlmostEqual(self.r["product"]["sum_pct"], 100, places=8)

    def test_loop_closes(self):
        l = self.r["loop"]
        self.assertTrue(l["converged"])
        self.assertLess(max(abs(v) for v in l["residual"].values()), 0.02)
        self.assertLess(abs(l["carbon_balance"]["residual"]) / l["carbon_balance"]["gas_in"], 2e-3)

    def test_cold_start_equals_warm_start(self):
        grid = m.grid_of(self.work)
        cold, info = zn.make(grid, m.kinetics_of(self.work), self.b).steady(self.b)
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(cold.ts, self.st.ts, atol=0.05)

    def test_mesh_refinement(self):
        met = [m.outputs(*(lambda x: (x[0], x[2], x[1]))(m.solve_bed(self.case, refine=k)))["met_exit"] for k in (1, 2, 4)]
        self.assertLess(abs(met[2] - met[1]), abs(met[1] - met[0]))
        self.assertLess(abs(met[2] - met[0]), 1.6)

    def test_transient_steps(self):
        ev = [s.Event(at_h=0.5, tag="gas.temperature_c", value=905.0)]
        out = [m.transient_run(s.TransientRequest(case=self.case, events=ev, duration_h=6.0, step_min=dt)) for dt in (20.0, 10.0, 5.0)]
        met = [o["series"]["met_bustle_pct"][-1] for o in out]
        self.assertLess(abs(met[2] - met[1]), abs(met[1] - met[0]) + 0.02)
        w = out[1]["solver"]["worst_residual"]
        self.assertLess(w["mass_kgh"], 1e-2)
        self.assertLess(w["energy_mjh"], 0.1)
        self.assertLess(max(w["elements"].values()), 1e-3)
        self.assertLess(met[1], out[1]["series"]["met_bustle_pct"][0])

    def test_transient_resume(self):
        ev = [s.Event(at_h=0.0, tag="burden.reducibility", value=0.85)]
        one = m.transient_run(s.TransientRequest(case=self.case, events=ev, duration_h=2.0, step_min=10.0))
        a = m.transient_run(s.TransientRequest(case=self.case, events=ev, duration_h=1.0, step_min=10.0))
        c2 = m.set_tag(self.case, "burden.reducibility", 0.85)
        b = m.transient_run(s.TransientRequest(case=c2, duration_h=1.0, step_min=10.0, state=s.SavedState.model_validate(a["state"])))
        self.assertAlmostEqual(b["series"]["t_h"][-1], 2.0)
        self.assertAlmostEqual(b["series"]["met_pct"][-1], one["series"]["met_pct"][-1], delta=0.01)

    def test_directional_response(self):
        base = self.r["kpi"]
        f = lambda tag, v: m.steady_run(m.set_tag(self.case, tag, v), with_loop=False, detail=False)["kpi"]
        self.assertGreater(f("gas.flow_knm3h", 300)["met_pct"], base["met_pct"])
        self.assertLess(f("gas.temperature_c", 890)["met_pct"], base["met_pct"])
        self.assertLess(f("burden.reducibility", 0.85)["met_pct"], base["met_pct"])
        self.assertGreater(f("burden.diameter_mm", 9)["dp_kpa"], base["dp_kpa"])

    def test_every_preset_and_mode(self):
        for name in geo.PRESETS:
            for mode in ("CDRI", "HDRI"):
                c = s.preset_case(name)
                c.lower.mode = mode
                k = m.steady_run(c, detail=False)["kpi"]
                self.assertTrue(90 < k["met_pct"] < 99, (name, mode, k["met_pct"]))
                self.assertTrue(k["dri_c"] > 550 if mode == "HDRI" else k["dri_c"] < 65)

    def test_hydrogen_makeup_cuts_carbon(self):
        c = self.case.model_copy(deep=True)
        c.gas.h2_co, c.gas.ch4_pct, c.loop.h2_makeup_knm3h = 3.5, 4.0, 90.0
        k = m.steady_run(c, detail=False)["kpi"]
        self.assertLess(k["co2_direct_kg_t"], self.r["kpi"]["co2_direct_kg_t"] - 60)

    def test_impossible_assay(self):
        with self.assertRaises(m.PlantError):
            m.steady_run(self.case.model_copy(update={"burden": self.case.burden.model_copy(update={"pellet_fe_pct": 71.5, "lump_pct": 0.0})}))


class Wall(unittest.TestCase):
    LAY = [("alumina_60", 230), ("ifb_26", 150), ("calsil", 30), ("steel", 22)]

    def test_flux_continuity(self):
        w = rf.solve_wall(850, 3.25, self.LAY, 0, 60, 30, 2, .85)
        t, r = w["temps_c"][:, 0], w["radii_m"][:, 0]
        q = w["q_w_m2"][0] * 3.25
        for i, (k, _t) in enumerate(self.LAY):
            self.assertAlmostEqual(rf.conductivity(k, (t[i] + t[i + 1]) / 2) * (t[i] - t[i + 1]) / np.log(r[i + 1] / r[i]), q, delta=1e-3 * q)
        self.assertAlmostEqual((w["h_conv"][0] + w["h_rad"][0]) * (t[-1] - 30) * r[-1], q, delta=1e-3 * q)

    def test_wear_and_thickness(self):
        q = lambda wear: rf.solve_wall(850, 3.25, self.LAY, wear, 60, 30, 2, .85)["q_w_m2"][0]
        self.assertGreater(q(120), q(0))

    def test_warmup_reaches_steady(self):
        r = rf.warmup(850, 3.25, self.LAY, 0, 60, 30, 2, .85, hours=240, steps=240)
        w = rf.solve_wall(850, 3.25, self.LAY, 0, 60, 30, 2, .85)
        self.assertAlmostEqual(r["temps_c"][-1][-1], w["temps_c"][-1][0], delta=2)
        self.assertLess(r["balance_error_w_m"], 1e-3)


class LoopUnits(unittest.TestCase):
    def test_reformer_equilibrium_and_atoms(self):
        feed = np.array([3000, 1500, 900, 1200, 1400, 100.0])
        out, x, e = lp.reform(feed, 1233.15, 3.5, 0.0)
        np.testing.assert_allclose(th.A_G @ feed, th.A_G @ out, rtol=1e-10)
        y = out / out.sum()
        lk = th.ln_k(1233.15)
        self.assertAlmostEqual(np.log(y[1] * y[0] ** 3 * 3.5 ** 2 / (y[4] * y[2])), float(lk["SMR"]), delta=1e-4)
        self.assertAlmostEqual(np.log(y[3] * y[0] / (y[1] * y[2])), float(lk["WGS"]), delta=1e-6)


class Control(unittest.TestCase):
    def test_qp_against_scipy(self):
        from scipy.optimize import minimize
        rng = np.random.default_rng(4)
        for _ in range(8):
            a = rng.normal(size=(6, 6))
            h, f = a @ a.T + np.eye(6), rng.normal(size=6) * 3
            g, r = rng.normal(size=(10, 6)), rng.uniform(.1, 1, 10)
            x = sv.solve_qp(h, f, g, r)
            y = minimize(lambda z: .5 * z @ h @ z + f @ z, np.zeros(6), jac=lambda z: h @ z + f, constraints={"type": "ineq", "fun": lambda z: r - g @ z, "jac": lambda z: -g}, method="SLSQP", options={"ftol": 1e-13, "maxiter": 400}).x
            np.testing.assert_allclose(x, y, atol=2e-5)

    def test_qp_infeasible(self):
        self.assertIsNone(sv.solve_qp(np.eye(1), np.zeros(1), np.array([[1.0], [-1.0]]), np.array([-2.0, 1.0])))

    def test_linear_model_matches_nonlinear(self):
        c = s.PlantCase()
        bed, b, st, _ = m.solve_bed(c)
        g = sv.step_model(c, bed, st, b)[:, 0, 0]
        b2 = m.boundary(m.set_tag(c, "gas.temperature_c", 927.0), bed.grid)
        y0, x = m.outputs(bed, st, b)["met_bustle"], st
        for _ in range(16):
            x, _i = bed.advance(x, b2, sv.DT_H)
        self.assertAlmostEqual(m.outputs(bed, x, b2)["met_bustle"] - y0, 2 * g[15], delta=0.12 * abs(2 * g[15]))

    def test_closed_loop_beats_hold(self):
        r = sv.run(s.SupervisoryRequest())
        a, h = r["scores"]["mpc"], r["scores"]["hold"]
        self.assertLess(a["iae_met_pp_h"], 0.4 * h["iae_met_pp_h"])
        self.assertEqual(a["hours_over_bed_limit"], 0)
        u = np.array([r["closed_loop"][k] for k in sv.MV]).T
        slew = np.array([r["slew"][k] for k in sv.MV])
        self.assertTrue(np.all(np.abs(np.diff(u, axis=0)) <= slew + 1e-9))
        for i, k in enumerate(sv.MV):
            self.assertTrue(r["bounds"][k][0] - 1e-9 <= u[:, i].min() and u[:, i].max() <= r["bounds"][k][1] + 1e-9)

    def test_blocked(self):
        for kw in ({"data_quality": "stale"}, {"targets": s.Targets(dp_kpa_max=30)}, {"targets": s.Targets(bed_c_max=780)}):
            r = sv.run(s.SupervisoryRequest(**kw))
            self.assertEqual(r["status"], "blocked")
            self.assertIsNone(r["first"])
            self.assertIsNone(r["closed_loop"])
            self.assertTrue(r["reasons"])


class Estimation(unittest.TestCase):
    def test_reconciliation(self):
        c = s.PlantCase()
        fa = [es.reconcile(c, k, None, 0) for k in range(40)]
        self.assertLessEqual(sum(not q["global_test"]["passed"] for q in fa), 6)
        self.assertLess(np.mean([q["rms_error_sigma"]["reconciled"] for q in fa]), np.mean([q["rms_error_sigma"]["measured"] for q in fa]))
        q = es.reconcile(c, 3, "Top CO2", 20)
        self.assertFalse(q["global_test"]["passed"])
        self.assertIn("Top CO2", q["suspect"])
        self.assertLess(max(abs(v) for v in q["balance_after_kmolh"].values()), 1e-6)

    def test_estimator(self):
        e = es.estimate(24, 90, 120, -.1, 5, None)
        self.assertEqual(e["metrics"]["observability_rank"], 3)
        self.assertLess(e["metrics"]["met_mae_pp"], e["metrics"]["last_lab_mae_pp"])
        self.assertGreater(e["metrics"]["coverage_95_pct"]["met_pct"], 80)

    def test_no_future_leak(self):
        a, b = es.estimate(24, 90, 120, -.1, 5, None), es.estimate(24, 480, 120, -.1, 5, None)
        k = 8 + 6                                     # first lab sampled at 2 h, published 1.5 h later
        self.assertEqual(a["estimate"]["met_pct"][:k], b["estimate"]["met_pct"][:k])
        self.assertNotEqual(a["estimate"]["met_pct"][k], b["estimate"]["met_pct"][k])

    def test_frozen_signal_flagged(self):
        e = es.estimate(24, 90, 120, -.1, 5, 12)
        self.assertIn("soft sensor frozen", e["flags"])


class TwoZone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = s.PlantCase()
        cls.bed, cls.b, cls.st, _ = m.solve_bed(cls.case)

    def test_oxide_equilibria_against_independent_data(self):
        """Lines cross at 570 degC near CO2/CO = 1; wustite-magnetite buffer gives 78.5 % CO2 at 900 degC, iron-wustite 31 to 35 %."""
        k = th.ln_k(np.array([843.15, 1173.15]))
        co2 = lambda n: 100 / (1 + np.exp(-k[n]))
        self.assertAlmostEqual(co2("MW_CO")[0], co2("WF_CO")[0], places=6)
        self.assertAlmostEqual(co2("MW_CO")[0], 49.5, delta=1.0)
        self.assertAlmostEqual(co2("MW_CO")[1], 78.5, delta=1.0)
        self.assertTrue(30 < co2("WF_CO")[1] < 35)

    def test_solid_enthalpies_against_janaf(self):
        for t, want in ((600.0, (37.713, 54.671, 15.87, 8.61)), (800.0, (67.658, 101.214, 27.09, 15.29)), (1000.0, (100.52, 147.594, 38.76, 24.00))):
            got = th.h_solid(t)[:4] - th.HF_S[:4]
            np.testing.assert_allclose(got, want, rtol=0.03, err_msg=str(t))

    def test_one_way_gas_split_conserves_everything(self):
        c = self.bed.closure(None, self.st, self.b, None)
        self.assertLess(max(abs(v["residual"]) for v in c["elements"].values()), 1e-5)
        self.assertLess(abs(c["energy_mjh"]["residual"]), 1e-2)
        f = self.bed.flows(self.st, self.b)
        self.assertAlmostEqual(f["top"].sum(), (self.st.ann.g[0] * (1 - self.bed.divert(self.b)[0]) + self.st.core.g[0]).sum(), places=6)

    def test_core_is_colder_and_less_reduced(self):
        o = m.outputs(self.bed, self.st, self.b)
        self.assertLess(o["met_core"] + 5, o["met_ring"])
        i = self.bed.grid.i_bustle
        self.assertLess(self.st.core.ts[i], self.st.ann.ts[i] - 50)

    def test_zero_core_is_one_column(self):
        c = m.set_tag(self.case, "design.core_area_pct", 0.0)
        bed, b, st, _ = m.solve_bed(c)
        self.assertIsInstance(bed, bd.Bed)
        self.assertGreater(m.outputs(bed, st, b)["met_exit"], m.outputs(self.bed, self.st, self.b)["met_exit"])

    def test_no_path_dependence(self):
        """The same inputs give the same steady state after a detour in ore rate."""
        st = self.st
        for v in (285.0, 295.0, 285.0, 275.0):
            _bed, _b, st, _ = m.solve_bed(m.set_tag(self.case, "burden.wet_tph", v), st)
        self.assertLess(np.abs(st.ts - self.st.ts).max(), 1e-3)

    def test_dense_pellets_reduce_slower(self):
        bed, b, st, _ = m.solve_bed(m.set_tag(self.case, "burden.pellet_density", 4.4))
        self.assertLess(m.outputs(bed, st, b)["met_exit"], m.outputs(self.bed, self.st, self.b)["met_exit"] - 1)

    def test_linear_response_carries_the_core(self):
        out = lambda q, bb, frac=0.0, base=None: np.array([m.outputs(self.bed, q, self.b)[k] for k in ("met_core", "met_ring")])
        c2 = m.set_tag(self.case, "gas.temperature_c", 926.0)
        r = self.bed.linear_response(self.st, self.b, [(m.boundary(c2, self.bed.grid), 1.0)], out, 1e5, 1)[0, :, 0]
        bed, b, st, _ = m.solve_bed(c2, self.st)
        o, o0 = m.outputs(bed, st, b), m.outputs(self.bed, self.st, self.b)
        self.assertAlmostEqual(r[0], o["met_core"] - o0["met_core"], delta=0.01)
        self.assertAlmostEqual(r[1], o["met_ring"] - o0["met_ring"], delta=0.005)


class SiteWork(unittest.TestCase):
    def test_calibration_recovers_a_hidden_plant(self):
        hidden = {"carburizing": np.log(1.5), "voidage": -0.02, "top_offset": 0.0}
        truth, per = sw.apply(s.PlantCase(), {k: v for k, v in hidden.items() if k != "top_offset"}), []
        for i, (t, w) in enumerate(((925.0, 275.0), (905.0, 268.0), (940.0, 285.0), (915.0, 280.0))):
            bed, b, st, _ = m.solve_bed(m.set_tag(m.set_tag(truth, "gas.temperature_c", t), "burden.wet_tph", w))
            y = dict(zip(sw.MEASURED, sw.measured_vector(bed, st, b)))
            y["top_c"] -= 30
            per.append(s.Period(label=str(i), use="check" if i == 3 else "fit", inputs={"gas.temperature_c": t, "burden.wet_tph": w}, measured=y))
        r = sw.calibrate(s.CalibrateRequest(periods=per, parameters=["carburizing", "voidage", "top_offset"]))
        p = {q["name"]: q for q in r["parameters"]}
        self.assertAlmostEqual(p["carburizing"]["value"], 1.5, delta=0.08)
        self.assertAlmostEqual(p["voidage"]["value"], -0.02, delta=0.003)
        self.assertAlmostEqual(p["top_offset"]["value"], -30, delta=2)
        self.assertTrue(r["accepted"])
        s.PlantCase.model_validate(sw.m_plain(r["case"]))

    def test_calibration_refuses_too_little_data(self):
        with self.assertRaises(m.PlantError):
            sw.calibrate(s.CalibrateRequest(periods=[s.Period(label="a", measured={"met_pct": 94}), s.Period(label="b", measured={"met_pct": 94})]))

    def test_replay_uses_no_future_laboratory_value(self):
        rows = [s.LogRow(t_h=float(h), inputs={"gas.temperature_c": 925.0 - 2 * h}, measured={"met_pct": 90.0} if h >= 4 else {}) for h in range(8)]
        r = sw.replay(s.ReplayRequest(rows=rows, lab_delay_h=2.0))
        c, raw = r["compare"]["met_pct"]["corrected"], r["series"]["met_pct"]
        self.assertEqual(c[:6], raw[:6])
        self.assertNotEqual(c[6], raw[6])

    def test_optimiser_respects_limits_and_improves(self):
        r = sw.optimise(s.OptimiseRequest(objective="cost"))
        self.assertTrue(r["feasible"])
        self.assertGreater(r["objective_after"], r["objective_before"])
        self.assertGreaterEqual(r["after"]["met_pct"], 93.95)
        self.assertLessEqual(r["after"]["bed_max_c"], r["bed_cap_c"] + 0.3)
        self.assertTrue(all(q["worth_per_unit"] >= 0 for q in r["worth"]))


class Literature(unittest.TestCase):
    """Bounds on the shipped calibration. They document the error, they do not certify a plant."""

    def test_metallization_on_three_plants(self):
        for k, tol in (("A", 0.8), ("B", 0.8), ("C", 2.2)):
            self.assertLess(abs(lit.compare(k)["met_pct"]["error"]), tol, k)

    def test_plant_a_gas(self):
        r = lit.compare("A")
        self.assertLess(abs(r["carbon_pct"]["error"]), 0.2)
        self.assertLess(abs(r["top_knm3h"]["error"]), 3)

    def test_known_top_temperature_bias_is_not_hidden(self):
        e = lit.compare("A")["top_c"]["error"]
        self.assertTrue(60 < e < 100, e)


if __name__ == "__main__":
    unittest.main()
