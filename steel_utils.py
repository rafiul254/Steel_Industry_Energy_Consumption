"""Shared helpers for the Steel Industry energy project.

Used by notebooks/pca.ipynb (training + analysis) and app.py (serving).
Heavy plotting libraries are imported lazily so the Flask app stays light.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------- #
# Paths & constants
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Steel_industry_data.csv"
MODEL_PATH = ROOT / "model.joblib"
ARTIFACTS = ROOT / "artifacts"
PLOTS_DIR = ROOT / "static" / "plots"
REPORTS_DIR = ROOT / "reports"
DATA_URL = "https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip"

RANDOM_STATE = 42
TARGET = "Usage_kWh"

RENAME = {
    "Lagging_Current_Reactive.Power_kVarh": "Lagging_Reactive_kVarh",
    "Leading_Current_Reactive_Power_kVarh": "Leading_Reactive_kVarh",
    "CO2(tCO2)": "CO2_tCO2",
    "Lagging_Current_Power_Factor": "Lagging_PF",
    "Leading_Current_Power_Factor": "Leading_PF",
}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
LOAD_TYPES = ["Light_Load", "Medium_Load", "Maximum_Load"]

NUMERIC = [
    "Lagging_Reactive_kVarh",
    "Leading_Reactive_kVarh",
    "Lagging_PF",
    "Leading_PF",
    "NSM",
    "Power_Factor_Ratio",
    "Hour",
    "Month",
    "Is_Weekday",
]
CATEGORICAL = ["Day_of_week", "Load_Type"]
FEATURES = NUMERIC + CATEGORICAL


# --------------------------------------------------------------------------- #
# Data loading & feature engineering (Part 1, steps 1-3)
# --------------------------------------------------------------------------- #
def ensure_data(path: Path = DATA_PATH) -> Path:
    """Return the CSV path, downloading + unzipping the UCI archive if missing."""
    if Path(path).exists():
        return Path(path)
    import io
    import urllib.request
    import zipfile

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from {DATA_URL} ...")
    with urllib.request.urlopen(DATA_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        Path(path).write_bytes(zf.read(csv_name))
    return Path(path)


def _parse_dates(s: pd.Series) -> pd.Series:
    for fmt in ("%d/%m/%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(s, dayfirst=True)


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the CSV, tidy column names and convert `date` to datetime."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=RENAME)
    needed = {"date", TARGET, "Lagging_PF", "Leading_PF", "NSM", "Load_Type"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected CSV layout, missing columns: {sorted(missing)}")
    df["date"] = _parse_dates(df["date"])
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add Hour, Day_of_week (name), Month and Is_Weekday (1 = weekday, 0 = weekend)."""
    out = df.copy()
    out["Hour"] = out["date"].dt.hour
    out["Day_of_week"] = out["date"].dt.day_name()
    out["Month"] = out["date"].dt.month
    out["Is_Weekday"] = (out["date"].dt.dayofweek < 5).astype(int)
    return out


def power_factor_ratio(leading: pd.Series, lagging: pd.Series) -> pd.Series:
    """Leading PF / lagging PF. Lagging PF is floored at 1 (%) to avoid division by zero."""
    return leading / lagging.clip(lower=1.0)


def prepare_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Steps 1-3 of Part 1: time features, Power_Factor_Ratio, drop date / leaky / redundant columns."""
    df = add_time_features(raw)
    df["Power_Factor_Ratio"] = power_factor_ratio(df["Leading_PF"], df["Lagging_PF"])
    # date      -> replaced by Hour / Day_of_week / Month / Is_Weekday
    # CO2_tCO2  -> (almost) a linear function of Usage_kWh, i.e. leaks the target
    # WeekStatus-> duplicate of Is_Weekday
    df = df.drop(columns=["date", "CO2_tCO2", "WeekStatus"], errors="ignore")
    return df


def derive_features(row: dict) -> dict:
    """Used by the Flask app: add the two derived features to a dict of raw form values."""
    out = dict(row)
    out["Power_Factor_Ratio"] = float(out["Leading_PF"]) / max(float(out["Lagging_PF"]), 1.0)
    out["Is_Weekday"] = int(out["Day_of_week"] in DAYS[:5])
    return out


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def build_preprocessor() -> Pipeline:
    """One-hot encode categoricals, then StandardScale every column."""
    encode = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            (
                "cat",
                OneHotEncoder(categories=[DAYS, LOAD_TYPES], sparse_output=False, handle_unknown="ignore"),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("encode", encode), ("scale", StandardScaler())])


def make_pipeline(model, n_components: int | None = None) -> Pipeline:
    steps = [("preprocess", build_preprocessor())]
    if n_components:
        steps.append(("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)))
    steps.append(("model", model))
    return Pipeline(steps)


def feature_names(pipe_or_pre) -> list[str]:
    pre = pipe_or_pre.named_steps["preprocess"] if "preprocess" in pipe_or_pre.named_steps else pipe_or_pre
    return list(pre.named_steps["encode"].get_feature_names_out())


def get_models() -> dict:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.tree import DecisionTreeRegressor

    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
        ),
    }


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def evaluate(pipe, X, y) -> dict:
    pred = pipe.predict(X)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
    }


def cv_rmse(pipe, X, y, folds: int = 5) -> tuple[float, float]:
    """Mean and std of RMSE over k folds (the whole pipeline is refit inside every fold)."""
    kf = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipe, X, y, scoring="neg_root_mean_squared_error", cv=kf)
    return float(-scores.mean()), float(scores.std())


def inference_time(pipe, X, n_single: int = 100) -> dict:
    """Median single-row latency (ms) and batch cost (microseconds per row), single-threaded."""
    model = pipe.named_steps["model"]
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    pipe.predict(X.iloc[[0]])  # warm-up
    times = []
    for i in range(n_single):
        t0 = time.perf_counter()
        pipe.predict(X.iloc[[i]])
        times.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    pipe.predict(X)
    batch = (time.perf_counter() - t0) / len(X) * 1e6
    return {"single_ms": float(np.median(times) * 1000), "batch_us_per_row": float(batch)}


def model_size_kb(pipe, compress: int = 3) -> float:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.joblib"
        joblib.dump(pipe, p, compress=compress)
        return p.stat().st_size / 1024


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    return plt, sns


def _finish(fig, path):
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
    return fig


def scree_plot(evr, path=None):
    plt, _ = _plt()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(range(1, len(evr) + 1), evr, color="#2b6cb0")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance ratio")
    ax.set_title("Scree plot")
    ax.set_xticks(range(1, len(evr) + 1))
    return _finish(fig, path)


def cumulative_plot(evr, k95, path=None):
    plt, _ = _plt()
    cum = np.cumsum(evr)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(range(1, len(cum) + 1), cum, marker="o", color="#2b6cb0")
    ax.axhline(0.95, color="crimson", linestyle="--", label="95% threshold")
    ax.axvline(k95, color="gray", linestyle=":", label=f"{k95} components")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("Cumulative explained variance")
    ax.set_xticks(range(1, len(cum) + 1))
    ax.legend(loc="lower right")
    return _finish(fig, path)


def loading_heatmap(loadings: pd.DataFrame, path=None):
    plt, sns = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 8))
    sns.heatmap(loadings, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("PCA loadings (first 3 components)")
    return _finish(fig, path)


def comparison_plot(comp: pd.DataFrame, path=None):
    plt, _ = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = comp["Label"].tolist()
    axes[0].bar(labels, comp["RMSE"], color=["#2b6cb0", "#dd6b20", "#38a169"])
    axes[0].set_title("Test RMSE (lower is better)")
    axes[1].bar(labels, comp["R2"], color=["#2b6cb0", "#dd6b20", "#38a169"])
    axes[1].set_title("Test R² (higher is better)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
    return _finish(fig, path)


def save_dashboard_plots(df: pd.DataFrame, out_dir: Path = PLOTS_DIR) -> list[dict]:
    """Generate the EDA plots shown on /dashboard. `df` = output of prepare_dataframe()."""
    plt, sns = _plt()
    out_dir = Path(out_dir)
    items = []

    def save(fig, name, title, caption):
        _finish(fig, out_dir / name)
        plt.close(fig)
        items.append({"file": f"plots/{name}", "title": title, "caption": caption})

    fig, ax = plt.subplots(figsize=(9, 4.5))
    hourly = df.groupby(["Hour", "Is_Weekday"])[TARGET].mean().reset_index()
    hourly["Day type"] = hourly["Is_Weekday"].map({1: "Weekday", 0: "Weekend"})
    sns.lineplot(data=hourly, x="Hour", y=TARGET, hue="Day type", marker="o", ax=ax)
    ax.set_ylabel("Mean energy usage (kWh)")
    ax.set_title("Energy consumption by hour of day")
    save(fig, "energy_by_hour.png", "Energy by hour of day",
         "Average usage per 15-minute reading, split by weekday and weekend.")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=df, x="Load_Type", y=TARGET, order=LOAD_TYPES, ax=ax)
    ax.set_title("Energy consumption by load type")
    ax.set_ylabel("Usage (kWh)")
    save(fig, "energy_by_load_type.png", "Energy by load type",
         "Distribution of usage for Light, Medium and Maximum load.")

    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df[NUMERIC + [TARGET]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation heatmap")
    save(fig, "correlation_heatmap.png", "Correlation heatmap",
         "Pearson correlation between numeric features and Usage_kWh.")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    by_day = df.groupby("Day_of_week")[TARGET].mean().reindex(DAYS)
    ax.bar(by_day.index, by_day.values, color="#2b6cb0")
    ax.set_ylabel("Mean usage (kWh)")
    ax.set_title("Energy consumption by day of week")
    save(fig, "energy_by_day.png", "Energy by day of week", "Average usage for each weekday.")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    by_month = df.groupby("Month")[TARGET].mean()
    ax.bar(by_month.index, by_month.values, color="#38a169")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean usage (kWh)")
    ax.set_title("Energy consumption by month")
    save(fig, "energy_by_month.png", "Energy by month", "Average usage per calendar month.")
    return items


# --------------------------------------------------------------------------- #
# Reports (auto-written from the real results so numbers always match)
# --------------------------------------------------------------------------- #
def md_table(df: pd.DataFrame, fmt: dict | None = None, index_name: str = "") -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join([index_name] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            f = fmt.get(c)
            cells.append(f.format(v) if f and isinstance(v, (int, float, np.floating, np.integer)) else str(v))
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def _pct(new: float, old: float) -> float:
    return (new - old) / old * 100.0


def _severity(p: float) -> str:
    if p <= 2:
        return "negligible"
    if p <= 10:
        return "moderate"
    return "significant"


def choose_shipped(comp: pd.DataFrame, tolerance: float = 0.02) -> tuple[str, str]:
    """Ship a PCA model only if it costs <= 2% RMSE; otherwise ship the original baseline."""
    base = comp.loc["baseline", "RMSE"]
    ok = [k for k in ("pca3", "pca95") if comp.loc[k, "RMSE"] <= base * (1 + tolerance)]
    if ok:
        key = min(ok, key=lambda k: comp.loc[k, "Inputs"])
        return key, (
            f"{comp.loc[key, 'Label']} keeps test RMSE within {tolerance:.0%} of the baseline "
            f"({comp.loc[key, 'RMSE']:.3f} vs {base:.3f}) while using only {int(comp.loc[key, 'Inputs'])} inputs."
        )
    best = comp["RMSE"].idxmin()
    return "baseline", (
        f"Neither PCA variant stays within {tolerance:.0%} of the baseline RMSE ({base:.3f}); "
        f"the original features give the most accurate predictions."
        if best == "baseline"
        else f"The original baseline is kept for simplicity; see the comparison table."
    )


def write_reports(res: dict, out_dir: Path = REPORTS_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp: pd.DataFrame = res["comparison"]
    base = comp.loc["baseline"]
    p3, p95 = comp.loc["pca3"], comp.loc["pca95"]
    d3, d95 = _pct(p3["RMSE"], base["RMSE"]), _pct(p95["RMSE"], base["RMSE"])
    n_enc, k95 = res["n_encoded"], res["k95"]
    evr = res["evr"]
    shipped, why = res["shipped"], res["shipped_reason"]

    base_tbl = md_table(
        res["baseline_table"],
        {"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.4f}", "CV_RMSE_mean": "{:.3f}", "CV_RMSE_std": "{:.3f}"},
        "Model",
    )
    comp_show = comp[["Label", "Inputs", "RMSE", "MAE", "R2", "CV_RMSE", "Single_ms", "Size_kb"]].copy()
    comp_show.columns = ["Version", "Input features", "Test RMSE", "Test MAE", "Test R²",
                         "CV RMSE", "Latency / row (ms)", "Model file (KB)"]
    comp_tbl = md_table(
        comp_show.set_index("Version"),
        {"Test RMSE": "{:.3f}", "Test MAE": "{:.3f}", "Test R²": "{:.4f}", "CV RMSE": "{:.3f}",
         "Latency / row (ms)": "{:.2f}", "Model file (KB)": "{:,.0f}", "Input features": "{:.0f}"},
        "Version",
    )
    load_lines = []
    for pc, items in res["top_loadings"].items():
        load_lines.append(f"- **{pc}**: " + ", ".join(f"`{n}` ({v:+.2f})" for n, v in items))

    # ---- answers -------------------------------------------------------- #
    if d95 <= 2:
        q1 = (f"No. With {k95} components (95% variance) RMSE changes by {d95:+.1f}% and R² goes from "
              f"{base['R2']:.4f} to {p95['R2']:.4f}, a {_severity(d95)} change. ")
    else:
        q1 = (f"Yes, {'significantly' if d95 > 10 else 'moderately'}. With {k95} components (95% variance) RMSE changes by {d95:+.1f}% "
              f"(R² {base['R2']:.4f} -> {p95['R2']:.4f}), a {_severity(d95)} drop. ")
    q1 += (f"With only 3 components RMSE changes by {d3:+.1f}% (R² {p3['R2']:.4f}), a {_severity(d3)} change.")

    removable = n_enc - k95
    if d95 <= 5:
        q2 = (f"The encoded feature space has {n_enc} columns. {k95} components capture 95% of the variance, "
              f"so up to {removable} dimensions ({removable / n_enc:.0%}) can be removed with an RMSE change of {d95:+.1f}%.")
    else:
        q2 = (f"The encoded feature space has {n_enc} columns and {k95} components are needed for 95% variance "
              f"({removable} fewer), but this costs {d95:+.1f}% RMSE, so removing dimensions is only safe "
              f"if that loss is acceptable for the application.")

    size_ratio = p95["Size_kb"] / base["Size_kb"]
    speed_ratio = p95["Single_ms"] / base["Single_ms"] if base["Single_ms"] else float("nan")
    if d95 <= 5 and size_ratio < 0.8:
        q3 = (f"Yes, with care. The PCA model is {size_ratio:.0%} of the baseline file size and its latency is "
              f"{speed_ratio:.2f}x the baseline, with only {d95:+.1f}% RMSE change.")
    else:
        q3 = (f"Not for this dataset. The 95% PCA model is {size_ratio:.0%} of the baseline file size with "
              f"{speed_ratio:.2f}x its latency and {d95:+.1f}% RMSE change, so the savings do not justify the cost.")
    q3 += (" Keep in mind that PCA still needs the scaler and an {n}x{k} projection matrix on the device, and every "
           "original sensor must still be read, because each component mixes all inputs. For tree-based models, "
           "smaller trees (fewer estimators, `max_depth`) or plain feature selection usually shrink memory more "
           "directly than PCA.").format(n=n_enc, k=k95)

    why_pca = ""
    if d95 > 10:
        why_pca = (f"\n**Why does PCA hurt so much here?** PCA keeps the directions with the *largest variance*, not the directions "
               f"that *predict the target*. The first 3 components hold only {res['cum3']:.1%} of the variance and {k95} of {n_enc} "
               f"are needed for 95 %, so the information is spread across many features. `Hour` and `NSM` are almost the same signal "
               f"(r = {res['hour_nsm_corr']:.2f}), which PCA compresses well, but the remaining features carry mostly independent signal. "
               f"The {res['best_name']} also splits on individual raw features (e.g. load type, reactive power); after PCA every input is a "
               f"blend of all features, which blurs those clean splits. Dropping the low-variance components removes small but useful signal "
               f"(variance is not the same as predictive power).\n")

    dr = f"""# Dimensionality Reduction Report

## 1. Data preparation
- Rows: **{res['n_rows']:,}**. Raw model inputs: **{res['n_raw_features']}** columns; **{n_enc}** after one-hot encoding.
- New features: `Hour`, `Day_of_week`, `Month`, `Is_Weekday` (from `date`) and `Power_Factor_Ratio` = leading PF / lagging PF
  (lagging PF floored at 1 % to avoid division by zero).
- Dropped: `date` (replaced by the extracted parts), `WeekStatus` (duplicate of `Is_Weekday`) and
  **`CO2(tCO2)`**: its correlation with `Usage_kWh` is r = {res['co2_corr']:.3f}, so it is effectively the target in disguise (leakage).
- **Encoding: one-hot** for `Load_Type` and `Day_of_week`. They are nominal, so label encoding would invent an order
  (Light < Medium < Maximum, Monday < Tuesday ...) that distorts distance-based methods such as PCA and the linear models.
  The cost is 8 extra columns, which is small.
- Split: 80 / 20, `random_state=42`. `StandardScaler` and `PCA` are fitted on the training set only.

## 2. Baseline models (test set + 5-fold CV on the training set)
{base_tbl}

Best by cross-validation RMSE: **{res['best_name']}**.

## 3. PCA
- First 3 components explain **{res['cum3']:.1%}** of the variance.
- **{k95} of {n_enc}** components are needed to pass 95 % (PC1 explains {evr[0]:.1%}).
- Strongest loadings (top 3 per component):

{chr(10).join(load_lines)}

Figures: `static/plots/pca_scree.png`, `pca_cumulative.png`, `pca_loadings.png`.

## 4. Comparison
{comp_tbl}

## 5. Answers
**Did accuracy drop significantly?** {q1}

**How many features can safely be removed?** {q2}

**Would I recommend PCA for a memory-constrained device?** {q3}
{why_pca}"""
    (out_dir / "dimensionality_reduction_report.md").write_text(dr, encoding="utf-8")

    final = f"""# Final Report

## Model comparison
Same 80/20 split (`random_state=42`), same best model type (**{res['best_name']}**) in all three versions.

{comp_tbl}

- Inference latency = median single-row `predict` time, single thread, on the machine that ran the notebook.
- Model file = size of the full pipeline (preprocessing + PCA + model) saved with `joblib` (compress=3).

## Recommendation
**Ship: {comp.loc[shipped, 'Label']}.** {why}

Rule used: a PCA model is shipped only if it stays within 2 % of the baseline RMSE; otherwise the original-feature
model is shipped. The shipped pipeline is saved as `model.joblib` and contains the encoder, scaler, (PCA) and model,
so the Flask app needs no separate preprocessing code except the two derived fields (`Power_Factor_Ratio`, `Is_Weekday`).

## Live deployment tests
Live URL: see `README.md`. Predictions recorded from the deployed `/predict` route
(generated by `python scripts/test_live.py <live-url>`):

<!-- LIVE_TESTS_START -->
_Not run yet. After deploying, run `python scripts/test_live.py https://your-app-url` and this section is filled in._
<!-- LIVE_TESTS_END -->

## Reproducibility
Run `notebooks/pca.ipynb` top to bottom (scikit-learn {res['sklearn_version']}). It regenerates every plot, report and `model.joblib`.
"""
    (out_dir / "final_report.md").write_text(final, encoding="utf-8")


def build_meta(df: pd.DataFrame, res: dict) -> dict:
    defaults = {c: float(df[c].median()) for c in NUMERIC if c not in ("Power_Factor_Ratio", "Is_Weekday")}
    defaults["Hour"] = int(round(defaults["Hour"]))
    defaults["Month"] = int(round(defaults["Month"]))
    return {
        "shipped": res["shipped"],
        "shipped_label": res["comparison"].loc[res["shipped"], "Label"],
        "model_name": res["best_name"],
        "features": FEATURES,
        "defaults": defaults,
        "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUMERIC},
        "sklearn_version": res["sklearn_version"],
        "trained_rows": int(res["n_rows"]),
    }


def save_json(obj, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
