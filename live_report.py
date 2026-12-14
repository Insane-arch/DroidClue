"""Score recorded API outputs offline, without retraining or additional requests."""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from evaluate import summarize
from llm_backend import validate
from predictor import COLUMNS, META, load_model, predict, vector

OUT = Path("results/revised")


def score(case, record, forest):
    kind = "complete" if case["complete"] else "partial"
    attempts = record["attempts"]
    row = dict(index=case["index"], group=kind, attempts=len(attempts),
               statuses=" / ".join(str(a["status"]) for a in attempts),
               seconds=attempts[-1]["seconds"], request_seconds=sum(a["seconds"] for a in attempts),
               failed="result" not in record, unsupported=attempts[-1]["status"] == "unsupported")
    if row["failed"]:
        return row
    result = validate(record["result"], COLUMNS)
    actual = set(result["present_features"])
    expected = set(case["mentioned"])
    absent = set(result["absent_features"])
    row.update(tp=len(actual & expected), fp=len(actual - expected), fn=len(expected - actual),
               added=" | ".join(sorted(actual - expected)), missed=" | ".join(sorted(expected - actual)),
               negation=case["negative"] in absent, ambiguity=bool(result["ambiguities"]),
               known_count=len(actual | absent), mentioned_match=actual == expected)
    if not case["complete"]:
        # The prepared text mentions a second zero as uncertain.
        uncertain = case["text"].split("might also request ")[1].split(",")[0].upper().replace(" ", "_")
        assert uncertain in COLUMNS
        row["uncertain_left_unknown"] = uncertain not in (actual | absent)
        return row

    # The closed list explicitly states that every other feature is absent.
    direct = dict(result, present_features=case["positive"], absent_features=[], ambiguities=[])
    reference = vector(direct, COLUMNS, True)
    converted = vector(result, COLUMNS, True)
    ref = forest.predict_proba(reference)[0, 1] >= META["threshold"]
    label, prob, base, effects = predict(forest, converted)
    pred = META["classes"].index(label)
    row.update(exact=converted.equals(reference), agreement=pred == ref, pred=pred,
               truth=case["label"], direct=int(ref), probability=prob, baseline=base,
               shap_error=abs(base + effects.sum() - prob), strongest=effects.abs().idxmax())
    return row


def report():
    forest = load_model()
    samples = json.loads(Path("tests/cases.json").read_text())
    assert len(set(s["index"] for s in samples)) == len(samples) == 30
    groups = {"complete": [], "partial": []}
    requests = []
    for case in samples:
        record = json.loads((OUT / f"{case['index']}.json").read_text())
        assert record["index"] == case["index"] and record["model"] == "openai/gpt-oss-20b"
        row = score(case, record, forest)
        groups[row["group"]].append(row)
        for i, attempt in enumerate(record["attempts"], 1):
            requests.append(dict(index=case["index"], group=row["group"], attempt=i, **attempt))
    stats = summarize(groups)
    for kind, rows in groups.items():
        valid = [r for r in rows if not r["failed"]]
        times = [r["seconds"] for r in valid]
        stats[kind].update(valid=len(valid), requests=sum(r["attempts"] for r in rows),
                           successful_mean_seconds=sum(times)/len(times) if times else None,
                           pooled_counts={k:sum(r[k] for r in valid) for k in ("tp","fp","fn")})
        stats[kind]["initial_successes"] = sum(r["statuses"].split(" / ")[0] == "ok" for r in rows)
        stats[kind]["failed_indices"] = [r["index"] for r in rows if r["failed"]]
        stats[kind]["mention_set_matches"] = sum(r["mentioned_match"] for r in valid)
        if kind == "partial":
            stats[kind]["uncertain_left_unknown"] = sum(r["uncertain_left_unknown"] for r in valid)
        elif valid:
            stats[kind]["shap_max_error"] = max(r["shap_error"] for r in valid)
            stats[kind]["exact_over_all"] = sum(r["exact"] for r in valid)/len(rows)
            stats[kind]["correct_over_all"] = sum(r["pred"] == r["truth"] for r in valid)/len(rows)
        if kind == "complete" and valid:
            stats[kind]["matrix"] = confusion_matrix([r["truth"] for r in valid],
                                                    [r["pred"] for r in valid], labels=[0,1]).tolist()
    pd.DataFrame(groups["complete"] + groups["partial"]).to_csv(OUT / "cases.csv", index=False)
    pd.DataFrame(requests).to_csv(OUT / "requests.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    report()
