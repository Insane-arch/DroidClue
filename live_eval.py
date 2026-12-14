"""Collect real Groq responses once. Completed rows resume without a second API call."""
import json
import os
import time
import tomllib
from pathlib import Path
from urllib.error import HTTPError

from llm_backend import DEFAULT_MODEL, Unsupported, extract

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
        for attempt in range(1 if row.get("recovery") else 3):
            start = time.perf_counter()
            retry = None
            try:
                row["result"] = extract(case["text"], COLUMNS, key, model)
                status = "ok"
            except ValueError as error:
                status = "unsupported" if isinstance(error, Unsupported) else str(error)
            except RuntimeError as error:
                cause = error.__context__
                status = cause.code if isinstance(cause, HTTPError) else "network"
                if status == 400:
                    try:
                        if json.load(cause)["error"]["code"] == "json_validate_failed":
                            status = "json_validate_failed"
                    except (KeyError, TypeError, ValueError):
                        pass
                retry = cause.headers.get("Retry-After") if isinstance(cause, HTTPError) else None
            duration = time.perf_counter() - start
            row["attempts"].append(dict(status=status, seconds=duration))
            print(case["index"], status, round(duration, 2), flush=True)
            if status not in (429, 500, 502, 503, 504, "network", "json_validate_failed") or attempt == 2 or row.get("recovery"):
                break
            wait = 22 * 2**attempt
            if retry and retry.replace(".", "", 1).isdigit():
                wait = max(wait, float(retry) + 1)
            if wait > 180:
                raise SystemExit("Quota window too long. Resume later.")
            time.sleep(wait)
        if status in (401, 403):
            raise SystemExit("API unavailable. Resume later.")
        payload = json.dumps(row, indent=2)
        if key in payload:
            raise RuntimeError("Unsafe response.")
        path.with_suffix(".tmp").write_text(payload)
        path.with_suffix(".tmp").replace(path)
        if case != samples[-1]:
            time.sleep(30 if status == 429 else 17)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--retry-rejected", action="store_true", help="One extra attempt for rejected cases only")
    collect(json.loads(Path("tests/cases.json").read_text()), parser.parse_args().retry_rejected)
