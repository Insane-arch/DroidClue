"""Exercise provider failures locally, without using a real key or quota."""
import json
import unittest
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError

from llm_backend import extract, retry_delay
from predictor import COLUMNS

TEXT = "The app requests microphone access but does not request camera permission. It might access precise location, but I am unsure."
EXPECTED = dict(present_features=["RECORD_AUDIO"], absent_features=["CAMERA"],
                ambiguities=["ACCESS_FINE_LOCATION"], unmapped_features=[])


def reply(data):
    return BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(data)}}]}).encode())


def failure(status=400, code="json_validate_failed", headers=None):
    body = json.dumps({"error": {"code": code, "message": "private details", "failed_generation": TEXT}})
    return HTTPError("", status, "", headers or {}, BytesIO(body.encode()))


@patch("llm_backend.time.sleep")
class GroqTests(unittest.TestCase):
    def test_exact_input_and_repeat(self, sleep):
        with patch("llm_backend.urlopen", side_effect=[reply(EXPECTED), reply(EXPECTED)]):
            for _ in range(2):
                self.assertEqual(extract(TEXT, COLUMNS, "dummy"), EXPECTED)
        sleep.assert_not_called()

    def test_repeated_generation_failure(self, sleep):
        with patch("llm_backend.urlopen", side_effect=[failure(), failure(), reply(EXPECTED)]) as send:
            with self.assertLogs(level="WARNING") as logs:
                self.assertEqual(extract(TEXT, COLUMNS, "dummy"), EXPECTED)
        modes = [json.loads(c.args[0].data)["response_format"]["type"] for c in send.call_args_list]
        self.assertEqual(modes, ["json_schema", "json_schema", "json_object"])
        self.assertIn("json_validate_failed", str(logs.output))
        self.assertNotIn("private details", str(logs.output))
        self.assertNotIn(TEXT, str(logs.output))

    def test_exhaustion_and_single_attempt(self, sleep):
        for retry, count in [(True, 3), (False, 1)]:
            with patch("llm_backend.urlopen", side_effect=[failure() for _ in range(count)]) as send:
                with self.assertRaisesRegex(RuntimeError, "could not format"):
                    extract(TEXT, COLUMNS, "dummy", retry=retry)
                self.assertEqual(send.call_count, count)
        self.assertEqual(sleep.call_count, 2)

    def test_unreadable_json_can_recover(self, sleep):
        with patch("llm_backend.urlopen", side_effect=[BytesIO(b"broken"), reply(EXPECTED)]):
            self.assertEqual(extract(TEXT, COLUMNS, "dummy"), EXPECTED)
        sleep.assert_called_once_with(1)

    def test_explicit_denial_and_unstated_feature(self, sleep):
        empty = {name: [] for name in EXPECTED}
        with patch("llm_backend.urlopen", side_effect=[reply(empty), reply(empty)]):
            denied = extract("It does not ask for camera permission.", COLUMNS, "dummy")
            self.assertEqual(denied["absent_features"], ["CAMERA"])
            self.assertEqual(extract("It might use a microphone.", COLUMNS, "dummy"), empty)

    def test_fallback_still_validates(self, sleep):
        for invalid in [{}, dict(EXPECTED, absent_features=["RECORD_AUDIO"]),
                        dict(EXPECTED, pred=1), dict(EXPECTED, present_features=["UNKNOWN"])]:
            with patch("llm_backend.urlopen", side_effect=[failure(), failure(), reply(invalid)]):
                with self.assertRaises(ValueError):
                    extract(TEXT, COLUMNS, "dummy")
        unsupported = dict(EXPECTED, present_features=["SEND_SMS"])
        with patch("llm_backend.urlopen", side_effect=[failure(), failure(), reply(unsupported)]):
            self.assertFalse(extract(TEXT, COLUMNS, "dummy")["present_features"])

    def test_permanent_errors_do_not_retry_or_leak(self, sleep):
        for status in (400, 401, 403, 404, 413):
            with patch("llm_backend.urlopen", side_effect=failure(status, "sensitive detail")) as send:
                with self.assertLogs(level="WARNING") as logs, self.assertRaises(RuntimeError) as caught:
                    extract(TEXT, COLUMNS, "dummy")
                self.assertEqual(send.call_count, 1)
                for value in ("private details", "dummy", "sensitive detail", TEXT):
                    self.assertNotIn(value, str(caught.exception) + str(logs.output))
        sleep.assert_not_called()

    def test_transient_errors_keep_strict_mode(self, sleep):
        errors = [TimeoutError(), failure(503, "unavailable", {"Retry-After": "5"})]
        with patch("llm_backend.urlopen", side_effect=errors+[reply(EXPECTED)]) as send:
            self.assertEqual(extract(TEXT, COLUMNS, "dummy"), EXPECTED)
            self.assertEqual(json.loads(send.call_args.args[0].data)["response_format"]["type"], "json_schema")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 5])

    def test_rate_limit_and_dates(self, sleep):
        with patch("llm_backend.urlopen", side_effect=failure(429, "rate_limit_exceeded", {"Retry-After":"60"})) as send:
            with self.assertRaisesRegex(RuntimeError, "rate limited"):
                extract(TEXT, COLUMNS, "dummy")
            self.assertEqual(send.call_count, 1)
        sleep.assert_not_called()
        with patch("llm_backend.time.time", return_value=0):
            self.assertEqual(retry_delay("Thu, 01 Jan 1970 00:00:08 GMT", 0), 8)
        self.assertEqual(retry_delay("invalid", 1), 2)
