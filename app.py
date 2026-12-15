import base64
import json
import os
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from llm_backend import DEFAULT_MODEL, FIELDS, extract
from predictor import COLUMNS, META, load_model, predict, vector

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"
DATA = META["dataset"]
SPLIT = DATA["permissions"]
st.set_page_config(page_title="droidclue — Artifact Lab", layout="wide")
st.html(ASSETS / "lab.css")


def art(name, alt=""):
    svg = base64.b64encode((ASSETS / f"{name}.svg").read_bytes()).decode()
    return f'<img src="data:image/svg+xml;base64,{svg}" alt="{alt}">'


@st.cache_resource
def forest():
    return load_model()


def setting(name, default=""):
    if os.getenv(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:
        return default


def hero():
    st.html(f"""
    <div class="hero">
      <div class="intro">
        <div class="eyebrow">Artifact Lab</div>
        <h1>Look beneath<br>the <em>surface.</em></h1>
        <p>Explore Android permissions and API calls to see how they shape a malware prediction.</p>
      </div>
      <div class="scene">
        {art("device", "Exploded Android phone with camera, microphone and location layers")}
        <div class="scan"></div>
      </div>
    </div>""")


def matrix(states, key):
    """Show one tile per original column. The lookup also works on touchscreens."""
    pick = st.selectbox("Inspect an indicator", COLUMNS, index=None, key=key,
                        placeholder="Find a permission or API call", label_visibility="collapsed")
    tiles = []
    for i, (name, state) in enumerate(zip(COLUMNS, states), 1):
        tip = escape(f"{i:03} / {name} · {state}")
        focus = "selected" if name == pick else ""
        tiles.append(f'<span class="{state} {focus}" tabindex="-1" aria-label="{tip}"></span>')
    st.html('<div class="tiles">' + "".join(tiles) + "</div>")
    if pick:
        i = COLUMNS.index(pick)
        kind = "Permission" if i < SPLIT else "API call"
        status = "" if states[i] in ("permission", "api") else f" · {states[i].capitalize()}"
        st.caption(f"{i+1:03} / {kind}{status}")


def report(label, prob, base, effects, yes, no, unknown):
    with st.container(key="result", border=True):
        dial, summary = st.columns([1, 2], vertical_alignment="center")
        dial.html(f"""<div class="instrument {label.lower()}" style="--amount:{prob:.4%}">
          {art("instrument")}<div></div><strong>{prob:.2%}</strong><small>Malware estimate</small></div>""")
        with summary:
            st.subheader(("Hypothetical prediction" if unknown else "Prediction") + " | " + label)
            a, b, c = st.columns(3)
            a.metric("Malware estimate", f"{prob:.2%}")
            b.metric("Threshold", f"{META['threshold']:.0%}")
            c.metric("SHAP baseline", f"{base:.2%}")
            if unknown:
                st.warning(f"This result assumes zero for {unknown} unresolved indicators. Different values could change the prediction.")
            st.caption("Goodware does not guarantee safety. This static model cannot scan APKs or observe runtime behavior.")
        st.markdown("#### Largest Tree SHAP contributions")
        st.caption("These eight effects move the estimate up or down from the baseline. Assumed zeros also contribute.")
        top = effects.abs().nlargest(8).index
        chart = pd.DataFrame({"Indicator": top, "Percentage points": effects[top].values * 100})
        st.bar_chart(chart, x="Indicator", y="Percentage points", horizontal=True, color="#A78BFA", sort=False)
        chart["State"] = ["present" if k in yes else "absent" if k in no else "assumed zero" for k in top]
        st.dataframe(chart, hide_index=True)


def review(data, prefix):
    st.subheader("Review the evidence")
    st.caption("Edit the lists before classification. Moving an ambiguous indicator into either list resolves its state.")
    with st.container(border=True, key="evidence"):
        left, right = st.columns(2)
        yes = left.multiselect("Present", COLUMNS, default=data["present_features"], key=prefix+"yes")
        no = right.multiselect("Absent", COLUMNS, default=data["absent_features"], key=prefix+"no")
        if set(yes) & set(no):
            st.error("Remove indicators listed in both states.")
            return
        # Only schema names enter the interface. Free-form provider text stays private.
        ambiguous = [x for x in data["ambiguities"] if x in COLUMNS and x not in yes + no]
        states = ["present" if x in yes else "absent" if x in no else
                  "ambiguous" if x in ambiguous else "unknown" for x in COLUMNS]
        unknown = len(COLUMNS) - len(yes) - len(no)
        if ambiguous:
            st.warning("Ambiguous · " + " / ".join(ambiguous))
        if data["unmapped_features"] or any(x not in COLUMNS for x in data["ambiguities"]):
            st.info("Some details could not be mapped. Review the lists or switch to Manual.")
        complete = 1 - unknown / len(COLUMNS)
        st.progress(complete, text=f"Input completeness · {complete:.1%}    /    {len(yes)+len(no)} of {len(COLUMNS)} resolved")
        st.html('<div class="legend">' + "".join(
            f'<span><i class="{s}"></i>{s.capitalize()} · {states.count(s)}</span>'
            for s in ("present", "absent", "ambiguous", "unknown")) + "</div>")
        calls = len(set(yes).intersection(COLUMNS[SPLIT:]))
        st.caption(f"Permissions present · {len(yes)-calls}   /   API calls present · {calls}. Inspect a tile or search by name.")
        matrix(states, "review_lookup")
        consent = False
        if unknown:
            st.warning(f"{unknown} unresolved indicators. Filling them with zeros makes the prediction hypothetical.")
            consent = st.checkbox("Treat every unknown as zero for this hypothetical prediction",
                                  key=prefix+str((yes, no)))
        ready = bool(yes or no) and (not unknown or consent)
        snapshot = (prefix, yes, no, consent)
        if st.session_state.get("review") != snapshot:
            st.session_state.pop("prediction", None)
            st.session_state.review = snapshot
        if st.button("Confirm and classify", type="primary", disabled=not ready):
            st.session_state.pop("prediction", None)
            try:
                reviewed = dict(data, present_features=yes, absent_features=no, ambiguities=[])
                row = vector(reviewed, COLUMNS, consent)
                with st.spinner("Running Random Forest and verifying Tree SHAP…"):
                    st.session_state.prediction = predict(forest(), row)
            except (ValueError, OSError) as error:
                st.error(str(error))
    if ready and "prediction" in st.session_state:
        report(*st.session_state.prediction, yes, no, unknown)


def analyze():
    state = st.session_state
    with st.container(key="chamber", border=True):
        heading, switch = st.columns([3, 2], vertical_alignment="center")
        heading.html("""<div class="chamberTitle"><span class="wave"><i></i><i></i><i></i><i></i><i></i></span>Analysis chamber</div>""")
        mode = switch.radio("Input", ["Description", "Manual"], horizontal=True, label_visibility="collapsed")
        if mode == "Description":
            text = st.text_area("What permissions and API calls are known?", max_chars=4000, height=126,
                                label_visibility="collapsed",
                                placeholder="Describe the app’s permissions or API calls…")
            privacy, action = st.columns([3, 2], vertical_alignment="center")
            privacy.caption("Sent to Groq only when you start analysis. Omit private data and keys.")
            start = action.button("Initialize Analysis", type="primary")
        else:
            st.caption("Choose known indicators below. Manual analysis runs without Groq.")
    if mode == "Manual":
        review({k: [] for k in FIELDS}, "manual")
        return
    if start:
        state.pop("parsed", None)
        try:
            with st.spinner("Extracting and checking indicators with Groq…", show_time=True):
                result = extract(text, COLUMNS, setting("GROQ_API_KEY"), setting("GROQ_MODEL", DEFAULT_MODEL))
            state.parsed = (text, result)
            state.revision = state.get("revision", 0) + 1
        except (RuntimeError, ValueError) as error:
            st.error(str(error))
    if "parsed" in state and state.parsed[0] == text:
        review(state.parsed[1], str(state.revision))
    else:
        with st.expander("Example descriptions"):
            st.write("The app requests microphone access but does not request camera permission. It might access precise location, but I am unsure.")
            st.write("It can read my address book. Precise location access is uncertain.")
            st.write("It requests network access and references URL.openConnection.")
            st.caption("Temporary failures may be retried twice. Check the extracted indicators before classification.")


def title(number, text, subtitle, obj):
    st.html(f'<div class="pageTitle"><div><div class="eyebrow">Artifact Lab / {number}</div>'
            f'<h1>{text}</h1><p>{subtitle}</p></div>{art(obj)}</div>')


def intelligence():
    title("02", "Intelligence", "Model comparison on verified Colab results.", "forest")
    with st.container(border=True, key="comparison"):
        st.subheader("Classifier performance")
        scores = pd.DataFrame(META["scores"]).T
        metrics = ["Validation F1", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        metric = st.selectbox("Compare models by", metrics)
        for name, value in scores[metric].items():
            st.html(f'<div class="bar"><div>{name}<b>{value:.2%}</b></div>'
                    f'<div><i style="width:{value:.4%}"></i></div></div>')
        st.caption("Random Forest led on mean malware F1 across five training folds. Remaining columns use the 132 held-out profiles.")
        st.dataframe(scores[metrics].round(4))
    with st.container(border=True, key="confusion"):
        st.subheader("Confusion matrix")
        model = st.selectbox("Classifier", META["matrices"].keys(), index=list(META["matrices"]).index(META["selected"]))
        cells = META["matrices"][model]
        st.html(f"""<div class="confusion">
          <small>Actual ↓ / Predicted →</small><span>Goodware</span><span>Malware</span>
          <span>Goodware</span><b>{cells[0][0]}<small>True negative</small></b><b>{cells[0][1]}<small>False positive</small></b>
          <span>Malware</span><b>{cells[1][0]}<small>False negative</small></b><b>{cells[1][1]}<small>True positive</small></b></div>""")
    with st.container(border=True, key="extraction"):
        st.subheader("Groq extraction")
        results = json.loads((ROOT / "models/extraction_metrics.json").read_text())
        rows = []
        for group in ("complete", "partial"):
            run = results[group]
            rows.append([group.capitalize(), f"{run['valid']}/{run['attempts']}",
                         *[f"{run[k]:.2%}" for k in ("precision", "recall", "f1")]])
        st.dataframe(pd.DataFrame(rows, columns=["Description", "Accepted", "Precision", "Recall", "Micro F1"]), hide_index=True)
        pair = results["paired"]
        st.write(f"On a separate set of {pair['after']['cases']} descriptions, the revised extractor matched "
                 f"both lists in {pair['after']['exact']} cases after retries, up from {pair['before']['exact']}. "
                 f"Positive micro F1 rose from {pair['before']['f1']:.2%} to {pair['after']['f1']:.2%}.")
        st.caption("Historical development benchmarks. Extraction scores cover stated positives in accepted responses. "
                   "Small synthetic samples cannot establish general language accuracy or current malware detection performance.")


def artifacts():
    title("03", "Artifacts", "TUANDROMD · Android permissions and API references", "matrix")
    with st.container(border=True, key="schema"):
        st.subheader(f"{len(COLUMNS)} indicators")
        st.html(f'<div class="legend"><span><i class="permission"></i>{SPLIT} permissions</span>'
                f'<span><i class="api"></i>{DATA["apis"]} API calls</span></div>')
        matrix(["permission"] * SPLIT + ["api"] * DATA["apis"], "schema_lookup")
        st.caption("Training order runs left to right. Permissions describe access. An API flag records a specific method reference.")
    with st.container(border=True, key="preprocessing"):
        st.subheader("From records to profiles")
        steps = [("rows", "Original records"), ("valid", "Valid labels"), ("distinct", "Distinct profiles"), ("retained", "Retained")]
        st.html('<div class="flow">' + "".join(f'<div><b>{DATA[k]:,}</b>{name}</div>' for k, name in steps) + '</div>')
        st.write(f"We removed {DATA['invalid']} empty record, excluded {DATA['conflicting_rows']} rows across "
                 f"{DATA['conflicts']} profiles with conflicting labels and dropped {DATA['repeated_unambiguous']:,} repeated copies.")
        st.subheader("Class distribution")
        st.html('<div class="legend"><span><i class="permission"></i>Goodware</span>'
                '<span><i class="api"></i>Malware</span></div>')
        for stage, counts in DATA["classes"].items():
            fraction = counts["Goodware"] / sum(counts.values())
            st.html(f'<div class="bar distribution"><div>{stage}<b>{fraction:.1%} goodware</b></div>'
                    f'<div><i style="width:{fraction:.4%}"></i></div></div>')
        st.dataframe(pd.DataFrame(DATA["classes"]).T)
        st.caption(f"Stratified 80/20 split · Seed {META['seed']}. Counting each profile once changes class proportions. "
                   "Historical data cannot establish performance on new malware families.")
        st.markdown("[TUANDROMD · UCI dataset 855 ↗](https://archive.ics.uci.edu/dataset/855/tuandromd)")


def system():
    title("04", "System", "How a description becomes an explainable decision.", "lens")
    stages = [("device", "Natural language"), ("processor", "LLM processor"), ("matrix", "Feature matrix"),
              ("forest", "Random Forest"), ("lens", "SHAP lens"), ("instrument", "Classification")]
    st.html('<div class="flow pipeline">' + "".join(
        f'<div>{art(obj)}<span>{name}</span></div>' for obj, name in stages) + '</div>')
    with st.container(border=True, key="architecture"):
        st.subheader("How the lab works")
        st.write("Groq extracts claims. Python checks the schema and textual evidence. You review the indicators before the fixed Random Forest scores the 241 inputs. Tree SHAP explains the score.")
        st.caption("Extraction can misread language. Contributions describe model behavior and cannot establish intent. Manual entry bypasses Groq.")
        st.markdown("[GitHub](https://github.com/Insane-arch/DroidClue) · [UCI dataset](https://archive.ics.uci.edu/dataset/855/tuandromd) · [Groq](https://console.groq.com/docs/structured-outputs) · [Scikit-learn](https://scikit-learn.org/stable/) · [SHAP](https://shap.readthedocs.io/) · [Streamlit](https://docs.streamlit.io/)")
    st.subheader("LLM-Assisted Explainable Android Malware Detection Using Machine Learning")
    st.write("Air University, Kharian Campus · Computer Science · BS Cyber Security · BS-CYS-F24A")
    st.caption("Artificial Intelligence Lab · Fall 2026 · Instructor Amna Shahnawaz")


st.html(f"""<div class="mast">
 <div>{art("mark")}droidclue</div>
 <a href="https://github.com/Insane-arch/DroidClue" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
</div>""")
lab, scores, dataset, about = st.tabs(["01 / Laboratory", "02 / Intelligence", "03 / Artifacts", "04 / System"])
with lab:
    hero()
    analyze()
with scores:
    intelligence()
with dataset:
    artifacts()
with about:
    system()
