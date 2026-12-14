"""Rebuild the selected classifier only, using the original course archive as reference."""
import hashlib
import io
import json
import platform
import zipfile
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold

REFERENCE = "ae90e24c1a4017a2d6e4b0fc5e06dca6846d58ab1228dccb1526813ca2875bbf"
SOURCE = "441d2005b97f3816e8b64e692c5e5a0b629685091638aad9e67fd81f40a5cf5f"


def rebuild(reference, archive):
    if hashlib.sha256(reference).hexdigest() != REFERENCE or hashlib.sha256(archive).hexdigest() != SOURCE:
        raise ValueError("Use the original verified Colab and UCI archives.")
    with zipfile.ZipFile(io.BytesIO(reference)) as z:
        meta = json.loads(z.read("metrics.json"))
        audit = json.loads(z.read("dataset.json"))
    raw = pd.read_csv(io.BytesIO(archive), compression="zip", skip_blank_lines=False)
    # Equivalent to sections 7-8. Compare every label within each identical binary profile.
    inputs = raw.drop(columns="Label").apply(pd.to_numeric, errors="coerce")
    labels = raw.Label.map({"malware": 1, "goodware": 0})
    valid = inputs.isin([0, 1]).all(axis=1) & labels.notna()
    inputs = inputs[valid].astype("int8")
    groups = inputs.groupby(list(inputs.columns), sort=False).ngroup()
    unique = labels.loc[valid].groupby(groups).transform("nunique").eq(1) & ~groups.duplicated()
    X = inputs[unique]
    y = labels.loc[X.index].astype("int8")
    train, test, yt, truth = train_test_split(X, y, stratify=y, test_size=.2, random_state=42)
    assert X.shape == (658, 241) and len(test) == 132 and meta["selected"] == "Random Forest"
    model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    score = cross_val_score(model, train, yt, scoring="f1", cv=cv).mean()
    model.fit(train, yt)
    p = model.predict_proba(test)[:, 1]
    pred = (p >= meta["threshold"]).astype(int)
    observed = {"Validation F1": score, "Accuracy": metrics.accuracy_score(truth, pred),
                "Precision": metrics.precision_score(truth, pred), "Recall": metrics.recall_score(truth, pred),
                "Specificity": metrics.recall_score(truth, pred, pos_label=0),
                "Balanced accuracy": metrics.balanced_accuracy_score(truth, pred),
                "F1": metrics.f1_score(truth, pred), "ROC-AUC": metrics.roc_auc_score(truth, p),
                "Average precision": metrics.average_precision_score(truth, p)}
    assert all(np.isclose(v, meta["scores"]["Random Forest"][k], atol=1e-12, rtol=0)
               for k, v in observed.items())
    assert metrics.confusion_matrix(truth, pred).tolist() == meta["matrices"]["Random Forest"]
    assert np.allclose(p[[0, 56]], [2/150, 115/150])
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=3)
    data = buf.getvalue()
    loaded = joblib.load(io.BytesIO(data))
    np.testing.assert_array_equal(loaded.predict_proba(test), model.predict_proba(test))
    np.testing.assert_array_equal(loaded.predict(test), pred)
    meta.update(dataset=audit, dataset_id=855, dataset_sha256=SOURCE, reference_sha256=REFERENCE,
                version="TUANDROMD-855-RF-v1", dtype="int8", parameters=model.get_params(),
                training_python=platform.python_version(), sha256=hashlib.sha256(data).hexdigest(),
                training_versions={k: version(k) for k in ["scikit-learn","joblib","numpy","scipy","pandas"]})
    folder = Path("models")
    folder.mkdir(exist_ok=True)
    (folder / "random_forest.joblib").write_bytes(data)
    (folder / "feature_schema.json").write_text(json.dumps(list(X.columns), indent=2))
    (folder / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    print("Verified", len(test), "round trips", observed)
    return test, truth, p


if __name__ == "__main__":
    url = "https://archive.ics.uci.edu/static/public/855/tuandromd+(tezpur+university+android+malware+dataset).zip"
    with urlopen(url, timeout=90) as stream:
        rebuild(Path("DroidClue-Colab-results.zip").read_bytes(), stream.read())
