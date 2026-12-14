import os
import pandas as pd
import streamlit as st

from llm_backend import DEFAULT_MODEL, FIELDS, extract
from predictor import COLUMNS, META, load_model, predict, vector

st.set_page_config(page_title="DroidClue | AI Lab", layout="wide")
st.title("DroidClue")
st.caption("Every Permission Tells a Story.  /  Android static profile analysis")
analyzer, performance, dataset, about = st.tabs(["Analyzer", "Model performance", "Dataset", "About"])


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


def analyze():
    state = st.session_state
    mode = st.radio("Input", ["Description", "Manual"], horizontal=True)
    if mode == "Description":
        st.caption("Analyze sends your description to Groq. Omit personal data, keys and private app details. Temporary failures may be retried twice.")
        text = st.text_area("What permissions and API calls are known?", max_chars=4000,
                            placeholder="It requests microphone access but does not request camera permission.")
        with st.expander("More examples"):
            st.write("It can read my address book. Precise location access is uncertain.")
            st.write("It requests network access and references URL.openConnection.")
        if st.button("Analyze", type="primary"):
            state.pop("parsed", None)
            try:
                with st.spinner("Extracting indicators with Groq..."):
                    result = extract(text, COLUMNS, setting("GROQ_API_KEY"), setting("GROQ_MODEL", DEFAULT_MODEL))
                state.parsed = (text, result)
                state.revision = state.get("revision", 0) + 1
            except (RuntimeError, ValueError) as error:
                st.error(str(error))
        if "parsed" not in state or state.parsed[0] != text:
            return
        data = state.parsed[1]
        for field in FIELDS[2:]:
            if data[field]:
                st.warning(field.replace("_", " ").capitalize())
                # Display only known names, never free-form provider text.
                known = [item for item in data[field] if item in COLUMNS]
                if known:
                    st.text(" / ".join(known))
                if len(known) < len(data[field]):
                    st.caption("Some details could not be mapped. Review the lists or use Manual entry.")
        prefix = str(state.revision)
    else:
        data = {k: [] for k in FIELDS}
        prefix = "manual"

    st.subheader("Review the evidence")
    st.caption("Search the original names. Uppercase names are permissions. Names starting with L and containing -> are API calls.")
    yes = st.multiselect("Present", COLUMNS, default=data["present_features"], key=prefix+"yes")
    no = st.multiselect("Absent", COLUMNS, default=data["absent_features"], key=prefix+"no")
    if set(yes) & set(no):
        st.error("Remove indicators listed in both states.")
        return
    unknown = 241 - len(yes) - len(no)
    api_count = len(set(yes).intersection(COLUMNS[214:]))
    st.write(f"{len(yes)-api_count} permissions and {api_count} API indicators present | "
             f"{len(no)} absent | {unknown} unknown | {(241-unknown)/241:.1%} complete")
    consent = False
    if unknown:
        st.warning("Unreported indicators could change the result. Zero filling creates a hypothetical profile.")
        consent = st.checkbox("Treat every unknown as zero for this hypothetical prediction",
                              key=prefix+str((yes, no)))
    if st.button("Confirm and classify", disabled=unknown == 241 or (unknown > 0 and not consent)):
        try:
            # Only explicit reviewer selections can resolve a previously uncertain flag.
            reviewed = dict(data, present_features=yes, absent_features=no, ambiguities=[])
            row = vector(reviewed, COLUMNS, consent)
            label, prob, base, effects = predict(forest(), row)
        except (ValueError, OSError) as error:
            st.error(str(error))
            return
        st.subheader(("Hypothetical prediction" if unknown else "Prediction") + " | " + label)
        a, b, c = st.columns(3)
        a.metric("Malware estimate", f"{prob:.2%}")
        b.metric("Threshold", f"{META['threshold']:.0%}")
        c.metric("SHAP baseline", f"{base:.2%}")
        st.caption("Random Forest estimate. Goodware does not guarantee safety. This tool cannot scan APKs or observe runtime behavior.")
        st.markdown("#### Largest Tree SHAP contributions")
        st.caption("Positive values raise the estimate above baseline. Negative values lower it. Assumed zeros also contribute.")
        top = effects.abs().nlargest(8).index
        chart = pd.DataFrame({"Indicator": top, "Percentage points": effects[top].values * 100})
        st.bar_chart(chart, x="Indicator", y="Percentage points", horizontal=True, color="#06B6D4")
        chart["State"] = ["present" if k in yes else "absent" if k in no else "assumed zero" for k in top]
        st.dataframe(chart, hide_index=True)


with analyzer:
    analyze()
with performance:
    st.subheader("Verified Colab experiment")
    st.write("Random Forest led on mean malware F1 across five training folds. These scores use structured data. They do not measure Groq extraction.")
    scores = pd.DataFrame(META["scores"]).T
    st.dataframe(scores[["Validation F1", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].round(4))
    st.caption("Confusion matrices | rows are actual classes, columns are predictions")
    for col, (name, values) in zip(st.columns(3), META["matrices"].items()):
        col.write(name)
        col.dataframe(pd.DataFrame(values, index=META["classes"], columns=META["classes"]))
with dataset:
    st.subheader("TUANDROMD")
    st.markdown("[UCI dataset 855](https://archive.ics.uci.edu/dataset/855/tuandromd) | 214 permissions and 27 API indicators")
    d = META["dataset"]
    st.write(f"{d['rows']:,} rows included one empty record. Of {d['distinct']} distinct profiles, two carried conflicting labels. "
             f"We excluded {d['conflicting_rows']} ambiguous rows and {d['repeated_unambiguous']:,} repeated copies.")
    st.dataframe(pd.DataFrame(d["classes"]).T)
    st.write("Stratified 80/20 split with seed 42. Counting profiles once changes prevalence. Historical profiles cannot establish performance on new malware families.")
with about:
    st.subheader("LLM-Assisted Explainable Android Malware Detection Using Machine Learning")
    st.write("Air University, Kharian Campus | Computer Science | BS Cyber Security | BS-CYS-F24A")
    st.write("Artificial Intelligence Lab | Fall 2026 | Amna Shahnawaz")
    st.write("Study how Android indicators influence predictions. Groq extracts claims. You review them. Python builds 241 binary inputs. A fixed Random Forest classifies them. Tree SHAP explains the score.")
    st.markdown("[Groq](https://console.groq.com/docs/structured-outputs) / [Scikit-learn](https://scikit-learn.org/stable/) / [SHAP](https://shap.readthedocs.io/) / [Streamlit](https://docs.streamlit.io/)")
    st.caption("Extraction can misread language. Contributions are associations, not evidence of intent.")
