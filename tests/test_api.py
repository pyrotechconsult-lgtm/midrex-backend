"""HTTP contract, security and site edition."""
import json
import tempfile


import unittest
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import main
from app.site import routes
from app.site.contract import TAGS

C = TestClient(main.app, raise_server_exceptions=False)
DEF = C.get("/api/v1/defaults").json()


class Benchmark(unittest.TestCase):
    def test_health(self):
        h = C.get("/health")
        self.assertEqual(h.json()["status"], "ok")
        self.assertFalse(h.json()["equipment_writes"])
        self.assertEqual(h.headers["x-api-version"], "1")

    def test_empty_equals_defaults(self):
        a, b = C.post("/api/v1/run", json={}).json(), C.post("/api/v1/run", json=DEF).json()
        self.assertEqual(a["inputs"], b["inputs"])
        self.assertEqual(a["current"], b["current"])

    def test_valid_finite_json(self):
        def bad(x):
            raise AssertionError(x)
        for path in ("run", "plant/steady", "plant/estimate"):
            json.loads(C.post(f"/api/v1/{path}", json={}).text, parse_constant=bad)

    def test_rejections(self):
        def post(change, group=None):
            d = json.loads(json.dumps(DEF))
            (d[group] if group else d).update(change)
            return C.post("/api/v1/run", json=d)
        for ch, g in (({"surprise": 1}, None), ({"wet_tph": -1}, "feed"), ({"wet_tph": "238"}, "feed"), ({"n2_pct": 9}, "gas"), ({"state": {"met_pct": 94}}, None), ({"use_ml": "yes"}, None), ({"wet_tph": True}, "feed")):
            r = post(ch, g)
            self.assertEqual(r.status_code, 422, ch)
            i = r.json()["error"]["issues"][0]
            self.assertTrue(i["field"] and i["reason"] and i["action"])
        for raw in ('{"feed":{"wet_tph":NaN}}', '{"feed":{"wet_tph":Infinity}}', "{"):
            self.assertEqual(C.post("/api/v1/run", content=raw, headers={"content-type": "application/json"}).status_code, 422)

    def test_infeasible_is_structured(self):
        r = C.post("/api/v1/run", json={"gas": {"ch4_pct": 1}, "state": {"met_pct": 94, "carbon_pct": 5}})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.json()["error"]["code"], "infeasible")

    def test_blocked_is_200(self):
        r = C.post("/api/v1/run", json={"data_quality": "stale"})
        self.assertEqual((r.status_code, r.json()["mpc"]["status"]), (200, "blocked"))

    def test_wrong_method_and_path(self):
        self.assertEqual(C.get("/api/v1/run").status_code, 405)
        self.assertEqual(C.get("/run").status_code, 404)

    def test_cors(self):
        h = {"Origin": "http://localhost:8080", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
        ok = C.options("/api/v1/run", headers=h)
        self.assertEqual(ok.headers["access-control-allow-origin"], "http://localhost:8080")
        bad = C.options("/api/v1/run", headers={**h, "Origin": "https://evil.example"})
        self.assertNotIn("access-control-allow-origin", bad.headers)

    def test_body_limit(self):
        self.assertEqual(C.post("/api/v1/run", content="x" * 1_600_000, headers={"content-type": "application/json"}).status_code, 413)

    def test_busy(self):
        n = 0
        while main.SLOTS.acquire(blocking=False):
            n += 1
        main.os.environ["QUEUE_SECONDS"] = "0.05"
        try:
            r = C.post("/api/v1/run", json={})
        finally:
            main.os.environ.pop("QUEUE_SECONDS")
            for _ in range(n):
                main.SLOTS.release()
        self.assertEqual(r.status_code, 429)
        self.assertEqual(C.post("/api/v1/run", json={}).status_code, 200)


class Plant(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(len(C.get("/api/v1/plant/options").json()["presets"]), 6)
        self.assertEqual(C.get("/api/v1/plant/thermo").status_code, 200)
        r = C.post("/api/v1/plant/steady", json={}).json()
        self.assertEqual(r["model_version"], "plant-2.0.0")
        t = C.post("/api/v1/plant/transient", json={"duration_h": 1, "step_min": 10, "state": r["state"]})
        self.assertEqual(t.status_code, 200)
        self.assertEqual(len(t.json()["series"]["t_h"]), 7)
        self.assertEqual(C.post("/api/v1/plant/map", json={"x_values": [900, 930], "y_values": [280, 300]}).status_code, 200)
        self.assertEqual(C.post("/api/v1/plant/lining-warmup", json={"layers": [{"material": "alumina_60", "thickness_mm": 230}, {"material": "steel", "thickness_mm": 20}]}).status_code, 200)
        self.assertEqual(C.post("/api/v1/plant/reconcile", json={"gross_stream": "Top CO2"}).status_code, 200)
        d = C.get("/api/v1/plant/options").json()["default"]
        self.assertEqual(len(C.post("/api/v1/plant/compare", json={"cases": [d, d], "names": ["a", "b"]}).json()["cases"]), 2)

    def test_site_functions(self):
        per = [{"label": str(i), "use": u, "inputs": {"gas.temperature_c": t}, "measured": {"met_pct": 94.5, "carbon_pct": 1.8, "top_c": 330}} for i, (u, t) in enumerate((("fit", 925), ("fit", 910), ("check", 918)))]
        r = C.post("/api/v1/plant/calibrate", json={"periods": per, "parameters": ["reduction", "top_offset"], "max_iter": 2})
        self.assertEqual(r.status_code, 200)
        self.assertIn("check", r.json()["errors"])
        self.assertEqual(C.post("/api/v1/plant/steady", json=r.json()["case"]).status_code, 200)
        q = C.post("/api/v1/plant/replay", json={"rows": [{"t_h": h, "measured": {"met_pct": 94}} for h in range(5)]})
        self.assertEqual(q.status_code, 200)
        o = C.post("/api/v1/plant/optimise", json={"move": ["gas.temperature_c"], "max_iter": 2})
        self.assertEqual(o.status_code, 200)
        self.assertEqual(len(o.json()["moves"]), 1)
        self.assertEqual(C.post("/api/v1/plant/replay", json={"rows": [{"t_h": 0}, {"t_h": 0}, {"t_h": 1}, {"t_h": 2}]}).status_code, 422)

    def test_bad_plant_inputs(self):
        for body in ({"design": {"bottom_diameter_m": 6.0, "diameter_m": 5.0}}, {"burden": {"sio2_share": 0.9, "al2o3_share": 0.5}}, {"design": {"wear_mm": 200, "lining_reduction": [{"material": "fireclay", "thickness_mm": 100}, {"material": "steel", "thickness_mm": 20}]}}):
            self.assertEqual(C.post("/api/v1/plant/steady", json=body).status_code, 422)
        self.assertEqual(C.post("/api/v1/plant/transient", json={"events": [{"at_h": 1, "tag": "plc.valve", "value": 1}]}).status_code, 422)
        r = C.post("/api/v1/plant/transient", json={"duration_h": 1, "events": [{"at_h": 0, "tag": "gas.temperature_c", "value": 5000}]})
        self.assertEqual(r.status_code, 422)
        s = C.post("/api/v1/plant/steady", json={}).json()["state"]
        s["zones"][1]["ts"].pop()
        self.assertEqual(C.post("/api/v1/plant/transient", json={"duration_h": 1, "state": s}).status_code, 422)

    def test_no_write_routes(self):
        for p in main.app.openapi()["paths"]:
            self.assertFalse(any(w in p.lower() for w in ("actuat", "write", "set-point", "setpoint", "command", "plc", "dcs")), p)


class Site(unittest.TestCase):
    KEY = "k" * 24

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        app = FastAPI()
        app.include_router(routes.build(self.KEY, f"{self.tmp.name}/s.sqlite3"))
        self.c = TestClient(app, headers={"X-API-Key": self.KEY})
        self.now = datetime(2026, 1, 5, 6, 0, tzinfo=timezone.utc)

    def tearDown(self):
        self.tmp.cleanup()

    def batch(self, drop=(), change=None, minutes=5):
        v = {"charge.wet_feed_tph": 275, "charge.lump_share": 5, "charge.moisture_pct": 1, "charge.FeT_dry": 67.3, "charge.FeO_dry": .6, "bustle.flow_knm3h": 284, "bustle.T_C": 925, "bustle.P_bara": 3.2,
             "bustle.H2_pct": 52.7, "bustle.CO_pct": 34, "bustle.CO2_pct": 2, "bustle.H2O_pct": 4.5, "bustle.CH4_pct": 5.5, "bustle.N2_pct": 1.3, "shaft.dp_kpa": 64, "top.T_C": 400}
        rec = []
        for t, x in v.items():
            if t in drop:
                continue
            e = (self.now - timedelta(minutes=minutes)).isoformat()
            rec.append({"tag": t, "event_utc": e, "receipt_utc": self.now.isoformat(), "value": x, "unit": TAGS[t][0], "basis": TAGS[t][1], "source": "test", **((change or {}).get(t, {}))})
        return {"as_of_utc": self.now.isoformat(), "records": rec}

    def post(self, b):
        return self.c.post("/site/v1/telemetry", json=b).json()["report"]

    def test_auth(self):
        self.assertEqual(self.c.get("/site/v1/tags", headers={"X-API-Key": "wrong"}).status_code, 401)
        self.assertEqual(C.get("/site/v1/tags").status_code, 404)          # not mounted on the public app

    def test_quality(self):
        self.assertTrue(self.post(self.batch())["usable_for_advice"])
        for b in (self.batch(drop=("bustle.CO_pct",)), self.batch(minutes=300), self.batch(change={"bustle.T_C": {"unit": "K"}}), self.batch(change={"bustle.CO_pct": {"value": 44.0}}),
                  self.batch(change={"top.T_C": {"quality": "bad"}}), self.batch(change={"bustle.H2_pct": {"value": None}}), self.batch(change={"bustle.T_C": {"event_utc": "2026-01-05T09:00:00+00:00"}})):
            r = self.post(b)
            self.assertFalse(r["usable_for_advice"])
            self.assertTrue(r["issues"] or r["missing_required"])

    def test_append_only_and_decisions(self):
        r = self.c.post("/site/v1/decisions", json={"advice_snapshot": "abcd1234", "decision": "rejected", "reason": "lab pending", "operator": "shift A"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.c.get("/site/v1/history/decision").json()["rows"][0]["body"]["decision"], "rejected")
        import sqlite3
        db = sqlite3.connect(f"{self.tmp.name}/s.sqlite3")
        with self.assertRaises(sqlite3.DatabaseError):
            db.execute("DELETE FROM log")
        db.close()

    def test_csv_mapping(self):
        mp = {"timestamp_column": "time", "source": "daily.csv", "rows": [{"column": "ore_t_day", "tag": "charge.wet_feed_tph", "unit": "t/h", "basis": "wet", "kind": "integrated", "hours": 24}]}
        body = {"csv_text": "time,ore_t_day,mystery\n2026-01-04T00:00:00+05:30,6600,1\n", "mapping": mp, "receipt_utc": self.now.isoformat()}
        r = self.c.post("/site/v1/telemetry/map-csv", json=body).json()
        self.assertAlmostEqual(r["records"][0]["value"], 275)
        self.assertEqual(r["unmapped_columns"], ["mystery"])
        mp["rows"][0].pop("hours")
        self.assertEqual(self.c.post("/site/v1/telemetry/map-csv", json=body).status_code, 422)



if __name__ == "__main__":
    unittest.main()
