import unittest

import pandas as pd

from src.agent.sentinel import run
from src.preprocessing.features import FIELDS, features
from src.utils.paths import MODEL

ROW = dict(zip(FIELDS, [300, 310, 1500, 40, 90]), Type="M")


class Checks(unittest.TestCase):
    def test_leakage(self):
        x = features(pd.DataFrame([ROW]))
        extra = dict(ROW, UDI=3, HDF=1, TWF=1, **{"Machine failure": 1})
        pd.testing.assert_frame_equal(x, features(pd.DataFrame([extra])))
        self.assertEqual(x["Temperature gap K"][0], 10)

    def test_invalid(self):
        self.assertTrue(run({"Type": "Q"})["errors"])

    def test_routing(self):
        result = run(note="Machine M-42 has a worn crane drum.")
        self.assertNotIn("diagnosis", result)
        self.assertEqual(result["technician"]["machine_id"], "M-42")
        self.assertEqual(result["technician"]["symptoms"], ["worn"])
        self.assertEqual(len(result["maintenance"]["evidence"]), 1)
        self.assertFalse(result["maintenance"]["generated"])

    def test_unknown(self):
        report = run(note="Motor overheating")
        self.assertIsNone(report["technician"]["machine_id"])
        self.assertIn("Insufficient", report["maintenance"]["advice"])

    @unittest.skipUnless(MODEL.exists(), "Train first")
    def test_prediction(self):
        result = run(ROW, guidance=False)
        self.assertFalse(result["errors"], result)
        self.assertNotIn("maintenance", result)
        self.assertTrue(0 <= result["diagnosis"]["probability"] <= 1)
        self.assertEqual(len(result["diagnosis"]["shap_log_odds"]), 11)
