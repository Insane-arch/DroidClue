"""Optional offline figures. Uses the notebook's matplotlib environment."""
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

out = Path("results/revised")
metrics = json.loads((out / "metrics.json").read_text())
cases = pd.read_csv(out / "cases.csv")
navy, blue, cyan, coral = "#0F172A", "#2563EB", "#0795AB", "#CE433D"
plt.rcParams.update({"text.color": navy, "axes.labelcolor": navy, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})

fig, (ax, second) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for i, (kind, color) in enumerate(zip(["complete", "partial"], [blue, cyan])):
    s = metrics[kind]
    values = [s[k] for k in ["precision", "recall", "f1", "negation"]]
    bars = ax.bar([x + (i-.5)*.38 for x in range(4)], values, width=.36, color=color,
                  label=f"{kind.title()} ({s['valid']}/15 valid)")
    ax.bar_label(bars, labels=[("100%" if v == 1 else f"{v:.1%}") for v in values], padding=3, fontsize=9)
ax.set(xticks=range(4), xticklabels=["Precision", "Recall", "F1", "Negation"], ylim=(0, 1.25),
       title="Extraction on valid responses")
ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
ax.legend(ncol=2, loc="upper center", frameon=False, fontsize=9)
s = metrics["complete"]
scores = [s[k] for k in ["exact","agreement","accuracy","class_precision","class_recall","class_f1"]]
bars = second.barh(["Exact vector","Decision agreement","Accuracy","Malware precision",
                    "Malware recall","Malware F1"], scores, color=[cyan,cyan,blue,blue,blue,blue])
second.bar_label(bars, labels=[f"{x:.1%}" for x in scores], padding=4)
second.invert_yaxis()
second.set(title="Complete descriptions only", xlim=(0,1.2))
second.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
fig.suptitle("DroidClue   /   Groq extraction and Random Forest decisions", fontsize=16, fontweight="bold")
fig.savefig(out / "performance.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
for kind, color in [("complete",blue), ("partial",cyan)]:
    part = cases[cases.group==kind]
    ax.bar(part.index, part.seconds, label=kind.title(), color=color)
retried = cases[cases.attempts > 1]
ax.scatter(retried.index, retried.request_seconds, color=coral, s=34, label="Total request time with retries")
ax.axvline(14.5, color=navy, ls=":", lw=1)
ax.set(xticks=cases.index, xticklabels=cases["index"], xlabel="Source row index", ylabel="Seconds",
       title="DroidClue   /   Final request duration per case (excludes waiting between calls)")
ax.tick_params(axis="x", rotation=60)
ax.legend(loc="upper right", frameon=False, ncol=3)
ax.set_ylim(0, cases.request_seconds.max()*1.3)
fig.savefig(out / "latency.png", dpi=160)
plt.close(fig)

