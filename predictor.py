import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from llm_backend import validate

ROOT = Path(__file__).resolve().parent / "models"
COLUMNS = json.loads((ROOT / "feature_schema.json").read_text())
META = json.loads((ROOT / "model_metadata.json").read_text())


def load_model():
    # Only deserialize the reviewed release bundled with this code.
    raw = (ROOT / "random_forest.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest() != META["sha256"]:
        raise ValueError("Model checksum mismatch.")
    model = joblib.load(io.BytesIO(raw))
    if list(model.feature_names_in_) != COLUMNS or list(model.classes_) != [0, 1]:
        raise ValueError("Model and schema disagree.")
    return model


def vector(data, columns, assume_zero=False):
    data = validate(data, columns)
    yes, no = data["present_features"], data["absent_features"]
    if len(columns) != 241 or len(set(columns)) != 241 or "Label" in columns:
        raise ValueError("Invalid model schema.")
    if len(yes) + len(no) < 241 and not assume_zero:
        raise ValueError("Confirm the hypothetical zero assumption for unknown indicators.")
    return pd.DataFrame([[int(name in yes) for name in columns]], columns=columns, dtype="int8")


def predict(model, row):
    probability = float(model.predict_proba(row)[0, 1])
    explanation = shap.TreeExplainer(model)(row)
    contributions = explanation.values[0, :, 1]
    base = float(explanation.base_values[0, 1])
    if not np.isclose(base + contributions.sum(), probability, atol=1e-5):
        raise ValueError("SHAP verification failed.")
    effects = pd.Series(contributions, index=COLUMNS)
    label = META["classes"][int(probability >= META["threshold"])]
    return label, probability, base, effects
