"""Run only on explicit request. Each case makes one Groq call, with no retries."""
import json
import os
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from llm_backend import ALIASES, Unsupported, extract
from predictor import COLUMNS, load_model, vector


def cases(test, truth):
    # Fixed positions, selected without consulting malware labels.
    rng = np.random.default_rng(42)
    positions = rng.choice(len(test), 30, replace=False)
    for i, pos in enumerate(positions):
        row = test.iloc[pos]
        active = list(row.index[row == 1])
        negative = list(row.index[row == 0])
        complete = i < 15
        known = active if complete else active[:max(1, len(active)//2)]
        words = []
        for name in known:
            if "->" in name:
                words.append("API reference " + name.split("/")[-1].replace(";->", "."))
            else:
                words.append(ALIASES.get(name, name.lower().replace("_", " ")))
        text = "My app has " + ", ".join(words) + "." if words else "I observed no positive flags."
        text += " It does not request " + negative[0].lower().replace("_", " ") + "."
        if complete:
            text += " This is the complete list of positives. All other indicators are absent."
        else:
            text += " It might also request " + negative[1].lower().replace("_", " ") + ", but I am unsure."
        yield {"index": int(row.name), "complete": complete, "text": text, "positive": active,
               "mentioned": known, "negative": negative[0], "label": int(truth.iloc[pos])}


def evaluate(samples, columns, model, convert, request, pause=10):
    groups = {}
    for case in samples:
        kind = "complete" if case["complete"] else "partial"
        g = groups.setdefault(kind, [])
        start = time.perf_counter()
        try:
            result = request(case["text"])
        except (ValueError, RuntimeError) as error:
            g.append({"failed": True, "unsupported": isinstance(error, Unsupported),
                      "seconds": time.perf_counter()-start})
            if isinstance(error, RuntimeError):
                print("Batch stopped.", error)
                break
        else:
            seconds = time.perf_counter()-start
            actual = set(result["present_features"])
            target = set(case["mentioned"])
            # Benchmark only. Complete texts explicitly close the list. Partial inputs never get classified.
            row = {"failed": False, "unsupported": False, "seconds": seconds,
                   "tp": len(actual & target), "fp": len(actual-target), "fn": len(target-actual),
                   "negation": case["negative"] in result["absent_features"],
                   "ambiguity": bool(result["ambiguities"])}
            if case["complete"]:
                direct = dict(result, present_features=case["positive"], absent_features=[], ambiguities=[])
                ref = model.predict_proba(convert(direct, columns, True))[0, 1] >= .5
                pred = model.predict_proba(convert(result, columns, True))[0, 1] >= .5
                row.update(exact=actual == target, agreement=pred == ref, pred=int(pred), truth=case["label"])
            g.append(row)
        if pause:
            time.sleep(pause)

    return summarize(groups)


def summarize(groups):
    report = {}
    for kind, attempts in groups.items():
        ok = [r for r in attempts if not r["failed"]]
        n = len(attempts)
        stats = {"attempts": n, "failure_rate": 1-len(ok)/n,
                 "unsupported_response_rate": sum(r["unsupported"] for r in attempts)/n,
                 "mean_seconds": sum(r["seconds"] for r in attempts)/n}
        if ok:
            tp, fp, fn = [sum(r[k] for r in ok) for k in ("tp","fp","fn")]
            stats.update(precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn))
            for key in ("negation", "ambiguity", "exact", "agreement"):
                if key in ok[0]:
                    stats[key] = sum(r[key] for r in ok)/len(ok)
            if kind == "complete":
                y, pred = [r["truth"] for r in ok], [r["pred"] for r in ok]
                p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
                stats.update(accuracy=accuracy_score(y, pred), class_precision=p, class_recall=r, class_f1=f)
        report[kind] = stats
    return report


if __name__ == "__main__":
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise SystemExit("Set GROQ_API_KEY locally before running the live benchmark.")
    samples = json.loads(Path("tests/cases.json").read_text())
    report = evaluate(samples, COLUMNS, load_model(), vector, lambda text: extract(text, COLUMNS, key, retry=False))
    print(json.dumps(report, indent=2))
