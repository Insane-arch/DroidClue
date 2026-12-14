"""Collect real Groq responses once. Completed rows resume without a second API call."""
import json
import os
import time
import tomllib
from pathlib import Path

from llm_backend import DEFAULT_MODEL, extract

OUT = Path("results/revised")
COLUMNS = json.loads(Path("models/feature_schema.json").read_text())


def collect(samples, retry_rejected=False):
    secrets = Path(".streamlit/secrets.toml")
    cfg = tomllib.loads(secrets.read_text(encoding="utf-8-sig")) if secrets.exists() else {}
    key = os.getenv("GROQ_API_KEY") or cfg.get("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL") or cfg.get("GROQ_MODEL", DEFAULT_MODEL)
    if not key:
        raise SystemExit("Configure Groq privately first.")
    OUT.mkdir(parents=True, exist_ok=True)
    for case in samples:
        path = OUT / f"{case['index']}.json"
        row = dict(index=case["index"], model=model, attempts=[])
        if path.exists():
            row = json.loads(path.read_text())
            if not retry_rejected or "result" in row or row.get("recovery"):
                continue
            if row["model"] != model:
                raise ValueError("Start a new results directory for a different model.")
            row["recovery"] = True
        # Share one attempt budget with the app. Do not wrap retries in another loop.
        attempts = []
        try:
            row["result"] = extract(case["text"], COLUMNS, key, model, attempts=attempts,
                                    retry=not row.get("recovery"))
        except (ValueError, RuntimeError) as error:
            if not attempts or attempts[-1]["status"] in (401, 403, 404, "model_not_found", "invalid_api_key",
                                                          "invalid_request_error", "unknown"):
                raise SystemExit(str(error)) from None
        row["attempts"].extend(attempts)
        status = attempts[-1]["status"]
        print(case["index"], status, len(attempts), "attempt(s)", flush=True)
        payload = json.dumps(row, indent=2)
        if key in payload:
            raise RuntimeError("Unsafe response.")
        path.with_suffix(".tmp").write_text(payload)
        path.with_suffix(".tmp").replace(path)
        if case != samples[-1]:
            wait = attempts[-1].get("retry_after", 0)
            if wait > 45:
                raise SystemExit("Provider requested a longer wait. Resume later.")
            time.sleep(max(wait, 30 if status == 429 else 17))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-rejected", action="store_true", help="One extra attempt for rejected cases only")
    collect(json.loads(Path("tests/cases.json").read_text()), parser.parse_args().retry_rejected)
