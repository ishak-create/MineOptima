from itertools import product
import unittest

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from simulator import assess, readings, routes, simulate
from src.features import build_features, FEATURE_COLUMNS
from src.optimizer import dispatch
from src.train import MODEL_PATH, ROOT, clean_data, TARGET


class TestOptimization(unittest.TestCase):
    def test_additional_crusher(self):
        sites = ["C1", "C2", "C3", "C4"]
        distances = routes(3, sites=sites)
        self.assertEqual(distances.shape, (3, 4))
        classic, optimal = dispatch(
            distances, [0, 0, 0, 12], [0, 0, 0, 0], site_names=sites)
        self.assertEqual(classic.Destination.tolist(), ["C4"]*3)
        self.assertEqual(optimal.Destination.tolist(), ["C4"]*3)

    def test_exhaustive(self):
        d = routes(5)
        rates = [5, 12, 8]
        queues = [0, 2, 1]
        for a, b in [(0, 1), (1, 0), (1, 2), (.1, 8)]:
            def objective(plan):
                minutes = sum((queues[j]*plan.count(j) + plan.count(j)*(plan.count(j)-1)/2)
                              * 60/rates[j] for j in range(3))
                liters = minutes*.1 + sum(2*d[i, j] for i, j in enumerate(plan))
                return a*minutes + b*liters

            classic, best = dispatch(d, rates, queues, a, b)
            self.assertAlmostEqual(best["Coût"].sum(), min(map(objective, product(range(3), repeat=5))))
            self.assertLessEqual(best["Coût"].sum(), classic["Coût"].sum()+1e-8)
            self.assertEqual(best.Camion.nunique(), 5)

    def test_closed(self):
        for plan in dispatch(routes(3), [0, 12, 0], [1, 1, 0]):
            self.assertEqual(plan.Destination.tolist(), ["C2"]*3)
            self.assertEqual(plan["Attente (min)"].tolist(), [5, 10, 15])
        for rates in [[0, 0, 0], [-1, 2, 4], [1, np.nan, 0]]:
            with self.assertRaises(ValueError):
                dispatch(routes(1), rates, [0]*3)
        with self.assertRaises(ValueError):
            dispatch(routes(1), [1]*3, [0]*3, 0, 0)


class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = joblib.load(MODEL_PATH)

    def test_clean_and_features(self):
        raw = readings()
        raw[TARGET] = [1, 0, 0]
        raw.loc["C3", "torque_nm"] = np.nan
        clean = clean_data(pd.concat([raw, raw]))
        self.assertEqual(len(clean), 2)
        x = build_features(clean)
        self.assertEqual(list(x), FEATURE_COLUMNS)
        self.assertAlmostEqual(x.iloc[0].power_w, 62*1280*np.pi/30)
        self.assertEqual(x.iloc[0].temp_diff_k, 7)

    def test_models(self):
        for name in ["Random Forest", "Régression logistique"]:
            risk, effects = assess(self.artifact, name, readings())
            self.assertTrue(np.all((risk >= 0) & (risk <= 1)))
            self.assertEqual(effects.shape, (3, 5))
            self.assertGreater(risk[0], assess(self.artifact, name, readings(profile="Normal"))[0][0])

    def test_reroute(self):
        def run(profile):
            return simulate(self.artifact, "Random Forest", readings(profile=profile), [12]*3, [1, 0, 0])
        normal, critical = run("Normal"), run("Critique")
        self.assertLess(critical[2][0], normal[2][0])
        self.assertLess(sum(critical[-1].Destination == "C1"), sum(normal[-1].Destination == "C1"))


class TestDashboard(unittest.TestCase):
    def test_add_crusher(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value, "C4")
        self.assertEqual(len(app.session_state["sensor_frame"]), 4)

    def test_interactions(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 8)
        initial = app.metric[0].value
        app.radio[0].set_value("Normal").run()
        self.assertNotEqual(initial, app.metric[0].value)
        app.selectbox[1].select("Régression logistique").run()
        self.assertFalse(app.exception)
        app.slider[1].set_value(0.).run()
        app.slider[2].set_value(0.).run()
        self.assertIn("poids", app.warning[0].value)
