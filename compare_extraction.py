"""Score paired saved extractions without contacting Groq or loading the classifier."""
import csv
import json
from pathlib import Path

from llm_backend import grounded

ROOT = Path("results/reliability")
COLUMNS = json.loads(Path("models/feature_schema.json").read_text())


def compare(case, result):
    row = {"index": case["index"], "group": case["group"], "valid": bool(result)}
    if not result:
        return row
    yes, no = set(result["present_features"]), set(result["absent_features"])
    expected = set(case["yes"])
    denied = set(case["no"])
    unknown = set(case["unknown"])
    row.update(tp=len(yes & expected), fp=len(yes - expected), fn=len(expected - yes),
               negative_hits=len(denied & no), negatives=len(denied),
               extra_negatives=len(no - denied), unknowns=len(unknown),
               unknown_preserved=len(unknown - yes - no),
               extra_api=len((yes - expected | no - denied) & set(COLUMNS[214:])),
               exact=yes == expected and no == denied,
               added=" | ".join(sorted(yes - expected)), missing=" | ".join(sorted(expected - yes)),
               missed_negation=" | ".join(sorted(denied - no)))
    return row


def summary(rows):
    def total(field):
        return sum(row.get(field, 0) for row in rows)
    tp, fp, fn = total("tp"), total("fp"), total("fn")
    return dict(valid=total("valid"), cases=len(rows), tp=tp, fp=fp, fn=fn,
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn),
                negatives=total("negatives"), negative_hits=total("negative_hits"),
                extra_negatives=total("extra_negatives"), extra_api=total("extra_api"),
                unknown_preserved=total("unknown_preserved"), unknowns=total("unknowns"),
                exact=total("exact"))


if __name__ == "__main__":
    cases = json.loads(Path("tests/reliability.json").read_text())
    results = {}
    records = []
    for version in ["before", "after"]:
        rows = []
        for case in cases:
            saved = json.loads((ROOT / version / f"{case['index']}.json").read_text())
            assert saved["index"] == case["index"] and saved["model"] == "openai/gpt-oss-20b"
            rows.append(compare(case, saved.get("result")))
        results[version] = summary(rows)
        records.extend(dict(version=version, **row) for row in rows)

    # Replay the previous valid outputs only. Closed descriptions may imply extra negatives.
    original, replay = [], []
    for case in json.loads(Path("tests/cases.json").read_text()):
        saved = json.loads((Path("results/live") / f"{case['index']}.json").read_text())
        if "result" not in saved:
            continue
        ref = dict(case, group="historical", yes=case["mentioned"], no=[case["negative"]], unknown=[])
        original.append(compare(ref, saved["result"]))
        replay.append(compare(ref, grounded(saved["result"], case["text"], COLUMNS)))
    for label, rows in [("original", original), ("replay", replay)]:
        stats = summary(rows)
        results[label] = {k: stats[k] for k in ("cases","tp","fp","fn","negative_hits")}
    with (ROOT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(max(records, key=len)))
        writer.writeheader()
        writer.writerows(records)
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2))
    print(results)
