"""Offline checks for Artifact Lab with the shipped model and schema."""
import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from predictor import COLUMNS, META

ROOT = Path(__file__).resolve().parents[1]


class ArtifactLab(unittest.TestCase):
    def test_inspecting_a_tile_preserves_results_but_editing_resets_consent(self):
        cases = json.loads((ROOT / "tests/cases.json").read_text())
        case = next(item for item in cases if item["index"] == 7)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        app.radio[0].set_value("Manual").run()
        app.multiselect[0].set_value(case["positive"]).run()
        self.assertTrue(app.button[0].disabled)
        app.checkbox[0].check().run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["prediction"][0], "Malware")
        app.selectbox(key="review_lookup").select("CAMERA").run()
        self.assertEqual(len(app.metric), 3)
        app.multiselect[0].unselect(case["positive"][0]).run()
        self.assertTrue(app.button[0].disabled)
        self.assertFalse(app.checkbox[0].value)
        self.assertFalse(app.metric)

    def test_sections_and_schema(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertEqual([t.label for t in app.tabs], ["01 / Laboratory", "02 / Intelligence",
                                                     "03 / Artifacts", "04 / System"])
        self.assertEqual(app.selectbox(key="schema_lookup").options, COLUMNS)
        self.assertEqual(app.selectbox[1].value, META["selected"])
        app.selectbox[1].select("Logistic Regression").run()
        self.assertFalse(app.exception)
        self.assertIn("99<small>True negative", "".join(item.proto.body for item in app.get("html")))
