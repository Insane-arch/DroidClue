"""Offline checks of the live runner. No network or real files are used."""
import json
from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import live_eval
from live_report import score


class LiveChecks(unittest.TestCase):
    def test_long_cooldown_stops_batch(self):
        samples = [{"index": i, "text": "Camera"} for i in (1, 2)]
        limited = HTTPError("", 429, "", {"Retry-After": "60"}, None)
        with tempfile.TemporaryDirectory() as folder, patch.object(live_eval, "OUT", Path(folder)), \
                patch("llm_backend.urlopen", side_effect=limited) as call, \
                patch.dict(live_eval.os.environ, GROQ_API_KEY="dummy-token"):
            with self.assertRaisesRegex(SystemExit, "Resume later"):
                live_eval.collect(samples)
            self.assertEqual(call.call_count, 1)
            self.assertFalse((Path(folder) / "2.json").exists())

    def test_resume_after_limit(self):
        sample = {"index": 123, "text": "Camera permission"}
        answer = dict(present_features=["CAMERA"], absent_features=[], unmapped_features=[], ambiguities=[])
        reply = BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode())
        limited = HTTPError("", 429, "", {"Retry-After": "35"}, None)
        with tempfile.TemporaryDirectory() as folder, patch.object(live_eval, "OUT", Path(folder)), \
                patch.object(live_eval.time, "sleep") as sleep, \
                patch("llm_backend.urlopen", side_effect=[limited, reply]) as call, \
                patch.dict(live_eval.os.environ, GROQ_API_KEY="dummy-token"):
            live_eval.collect([sample])
            live_eval.collect([sample])
            self.assertEqual(call.call_count, 2)
            sleep.assert_called_once_with(35)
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
                patch("llm_backend.urlopen", side_effect=TimeoutError()) as call, \
                patch.dict(live_eval.os.environ, GROQ_API_KEY="dummy-token"):
            live_eval.collect([sample])
            self.assertEqual(call.call_count, 3)
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])
            live_eval.collect([sample], retry_rejected=True)
            live_eval.collect([sample], retry_rejected=True)
            self.assertEqual(call.call_count, 4)
