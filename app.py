"""Steel Industry energy dashboard (Flask).

Routes:  /  ·  /dashboard  ·  /predict (GET form, POST prediction)  ·  /health
Run locally:  python app.py      Production:  gunicorn app:app
"""
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

from steel_utils import DAYS, FEATURES, LOAD_TYPES, derive_features

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model.joblib"
META_PATH = BASE / "artifacts" / "model_meta.json"
METRICS_PATH = BASE / "artifacts" / "metrics.json"

app = Flask(__name__)

# --- load the saved pipeline (encoder + scaler + [PCA] + model) --------------------------
model, load_error = None, None
try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:  # missing file or sklearn version mismatch
    load_error = f"Could not load model.joblib ({exc}). Run notebooks/pca.ipynb first."


def _read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


META = _read_json(META_PATH, {})
METRICS = _read_json(METRICS_PATH, {})

DEFAULTS = {
    "Lagging_Reactive_kVarh": 5.0, "Leading_Reactive_kVarh": 0.0, "Lagging_PF": 90.0,
    "Leading_PF": 100.0, "NSM": 43200, "Hour": 12, "Month": 6,
    "Day_of_week": "Wednesday", "Load_Type": "Medium_Load",
}
DEFAULTS.update(META.get("defaults", {}))
RANGES = META.get("ranges", {})

# (field, label, type, hint)
NUMERIC_FIELDS = [
    ("Lagging_Reactive_kVarh", "Lagging current reactive power (kVarh)", "float"),
    ("Leading_Reactive_kVarh", "Leading current reactive power (kVarh)", "float"),
    ("Lagging_PF", "Lagging current power factor (%)", "float"),
    ("Leading_PF", "Leading current power factor (%)", "float"),
    ("NSM", "Number of seconds from midnight (NSM)", "float"),
    ("Hour", "Hour of day (0-23)", "int"),
    ("Month", "Month (1-12)", "int"),
]
HARD_LIMITS = {"Lagging_PF": (0, 100), "Leading_PF": (0, 100), "NSM": (0, 86400),
               "Hour": (0, 23), "Month": (1, 12), "Lagging_Reactive_kVarh": (0, None),
               "Leading_Reactive_kVarh": (0, None)}


def _hint(field):
    r = RANGES.get(field)
    return f"training range {r[0]:.4g} to {r[1]:.4g}" if r else ""


def _form_context(values, **extra):
    ctx = dict(fields=NUMERIC_FIELDS, values=values, days=DAYS, load_types=LOAD_TYPES,
               hints={f[0]: _hint(f[0]) for f in NUMERIC_FIELDS}, load_error=load_error,
               model_label=META.get("shipped_label", "n/a"), n_features=len(FEATURES))
    ctx.update(extra)
    return ctx


def _parse_form(form):
    """Validate the form; return (clean_values, errors)."""
    values, errors, warnings = {}, [], []
    for field, label, kind in NUMERIC_FIELDS:
        raw = (form.get(field) or "").strip()
        try:
            v = float(raw)
            if kind == "int":
                v = int(round(v))
        except ValueError:
            errors.append(f"{label}: please enter a number.")
            values[field] = raw
            continue
        lo, hi = HARD_LIMITS[field]
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            errors.append(f"{label}: must be between {lo} and {hi if hi is not None else 'a larger value'}.")
        elif field in RANGES and not (RANGES[field][0] <= v <= RANGES[field][1]):
            warnings.append(f"{label} is outside the training range, so the prediction may be less reliable.")
        values[field] = v
    day, load = form.get("Day_of_week"), form.get("Load_Type")
    if day not in DAYS:
        errors.append("Please choose a valid day of week.")
    if load not in LOAD_TYPES:
        errors.append("Please choose a valid load type.")
    values["Day_of_week"], values["Load_Type"] = day, load
    return values, errors, warnings


@app.route("/")
def home():
    return render_template("index.html", metrics=METRICS, meta=META)


@app.route("/dashboard")
def dashboard():
    plots_dir = BASE / "static" / "plots"
    eda = [p for p in METRICS.get("dashboard_plots", []) if (BASE / "static" / p["file"]).exists()]
    pca_plots = [
        {"file": f"plots/{n}.png", "title": t, "caption": c}
        for n, t, c in [
            ("pca_scree", "PCA scree plot", "Explained variance ratio of each principal component."),
            ("pca_cumulative", "Cumulative explained variance", "Dashed line = 95% threshold."),
            ("pca_loadings", "PCA loadings heatmap", "How each original feature contributes to PC1-PC3."),
            ("pca_comparison", "Model comparison", "Baseline vs 3-component vs 95%-variance PCA."),
        ]
        if (plots_dir / f"{n}.png").exists()
    ]
    comp = METRICS.get("comparison", {})
    rows = [dict(label=v.get("Label", k), inputs=int(v["Inputs"]), rmse=v["RMSE"], r2=v["R2"],
                 shipped=(k == METRICS.get("shipped"))) for k, v in comp.items()]
    return render_template("dashboard.html", eda=eda, pca_plots=pca_plots, rows=rows)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", **_form_context(DEFAULTS))

    values, errors, warnings = _parse_form(request.form)
    if load_error:
        errors.insert(0, load_error)
    if errors:
        return render_template("predict.html", **_form_context(values, errors=errors))

    row = derive_features(values)  # adds Power_Factor_Ratio and Is_Weekday
    X = pd.DataFrame([row])[FEATURES]
    pred = float(model.predict(X)[0])
    return render_template(
        "predict.html",
        **_form_context(values, prediction=round(pred, 2), warnings=warnings,
                        derived={"Power_Factor_Ratio": round(row["Power_Factor_Ratio"], 4),
                                 "Is_Weekday": row["Is_Weekday"]}),
    )


@app.route("/health")
def health():
    return {"status": "ok" if model is not None else "model_missing"}, (200 if model is not None else 503)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
