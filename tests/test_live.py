"""Offline checks of the live runner. No network or real files are used."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import live_eval
from live_report import score


class LiveChecks(unittest.TestCase):
    def test_resume_after_limit(self):
        sample = {"index": 123, "text": "Camera permission"}
        answer = dict(present_features=["CAMERA"], absent_features=[], unmapped_features=[], ambiguities=[])
        limited = RuntimeError("limit")
        limited.__context__ = HTTPError("", 429, "", {"Retry-After": "35"}, None)
        with tempfile.TemporaryDirectory() as folder, patch.object(live_eval, "OUT", Path(folder)), \
                patch.object(live_eval.time, "sleep") as sleep, \
                patch.object(live_eval, "extract", side_effect=[limited, answer]) as call, \
                patch.dict(live_eval.os.environ, GROQ_API_KEY="dummy-token"):
            live_eval.collect([sample])
            live_eval.collect([sample])
            self.assertEqual(call.call_count, 2)
            sleep.assert_called_once_with(36)
            saved = (Path(folder) / "123.json").read_text()
            self.assertNotIn("dummy-token", saved)
            self.assertEqual(json.loads(saved)["result"], answer)

    def test_partial_and_rejected(self):
        sample = {"index": 1, "complete": False, "mentioned": ["CAMERA"], "negative": "READ_SMS",
                  "text": "I might also request record audio, but I am unsure."}
        data = {"attempts": [{"status": "unsupported", "seconds": .1}]}
        self.assertTrue(score(sample, data, None)["failed"])
        data["attempts"].append({"status": "ok", "seconds": .2})
        data["result"] = dict(present_features=["CAMERA"], absent_features=["READ_SMS"],
                              unmapped_features=[], ambiguities=["RECORD_AUDIO"])
        row = score(sample, data, None)
        self.assertNotIn("pred", row)
        self.assertTrue(row["negation"] and row["uncertain_left_unknown"])
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (1, 0, 0))

    def test_retry_bounds(self):
        sample = {"index": 2, "text": "Camera"}
        with tempfile.TemporaryDirectory() as folder, patch.object(live_eval, "OUT", Path(folder)), \
                patch.object(live_eval.time, "sleep") as sleep, \
                patch.object(live_eval, "extract", side_effect=RuntimeError("offline")) as call, \
                patch.dict(live_eval.os.environ, GROQ_API_KEY="dummy-token"):
            live_eval.collect([sample])
            self.assertEqual(call.call_count, 3)
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [22, 44])
            live_eval.collect([sample], retry_rejected=True)
            live_eval.collect([sample], retry_rejected=True)
            self.assertEqual(call.call_count, 4)
