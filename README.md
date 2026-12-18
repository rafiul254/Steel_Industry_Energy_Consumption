# ⚡ Steel Industry Energy Consumption: Prediction, PCA Study & Live Dashboard

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikit-learn&logoColor=white)
![R²](https://img.shields.io/badge/Test%20R%C2%B2-0.9995-2ea44f)
![Live](https://img.shields.io/badge/Deployed%20on-Render-46E3B7?logo=render&logoColor=white)

**🌐 Live demo:** `https://YOUR-APP-URL` &nbsp;|&nbsp; **📓 Notebook:** [`notebooks/pca.ipynb`](notebooks/pca.ipynb) &nbsp;|&nbsp; **📑 Reports:** [`reports/`](reports/)

<!-- Add a screenshot of the running dashboard at docs/dashboard.png, then uncomment the next line:
![Dashboard](docs/dashboard.png)
-->

## The problem

Steel plants are among the most energy-intensive industries, and electricity is a major share of their operating cost.
Knowing how much energy a plant will draw in the next 15 minutes, given its load level, power factor and time of day,
helps operators plan load, spot abnormal consumption and avoid costly peaks.

This project turns one year of real plant data (35,040 readings at 15-minute intervals) into:

1. an **accurate regression model** that predicts energy usage (`Usage_kWh`),
2. a **measured answer to a practical engineering question**: *can PCA shrink the feature space without hurting accuracy?*
3. a **deployed Flask web app** where anyone can explore the data and get a prediction in real time.

## Results

All figures are on a held-out 20 % test set (`random_state=42`). Cross-validation uses 5 folds on the training set only.

| Model | Test RMSE (kWh) | Test R² | 5-fold CV RMSE |
|---|---|---|---|
| Linear Regression | 8.018 | 0.9434 | 7.980 |
| Ridge Regression | 8.019 | 0.9434 | 7.980 |
| Decision Tree | 1.256 | 0.9986 | 1.430 |
| **Random Forest (selected)** | **0.776** | **0.9995** | **0.959** |

**PCA experiment** (same Random Forest, scaler and PCA fitted on the training set only):

| Version | Input features | RMSE (kWh) | R² |
|---|---|---|---|
| **Original features (shipped)** | 19 | **0.776** | **0.9995** |
| PCA, 95 % variance | 11 | 4.721 | 0.9804 |
| PCA, 3 components | 3 | 8.581 | 0.9352 |

![Dashboard](docs/Dashboard1.png)
![Dashboard](docs/Dashboard2.png)
![Dashboard](docs/Dashboard3.png)

<p align="center">
  <img src="static/plots/pca_comparison.png" width="48%" alt="Model comparison">
  <img src="static/plots/pca_cumulative.png" width="48%" alt="Cumulative explained variance">
</p>

### What I found
- **Random Forest cut the error by ~10x compared with linear models** (RMSE 0.78 vs 8.0 kWh): energy use depends on the load type and time of day in a non-linear way, so linear models cannot capture it.
- **PCA was the wrong tool for this model.** Even keeping 95 % of the variance (11 of 19 dimensions) made RMSE about 6x worse, and the PCA models were not smaller on disk (~29.3 MB vs ~25.2 MB for the baseline). PCA keeps high-variance directions, not the directions that predict the target, and it blends the raw features that tree splits rely on. **Decision: ship the original-feature model.**
- **I caught a data-leakage trap.** `CO2(tCO2)` correlates with usage at r = 0.988 (it is produced *by* the energy consumed), so it was removed. Keeping it would have produced a misleadingly perfect model that is useless in real use, where CO₂ is not known in advance.
- **Redundant features are visible in the data:** `Hour` and `NSM` (seconds since midnight) are almost identical (r = 1.00), which is exactly the kind of redundancy PCA compresses well.
- **Consumption patterns are clear:** weekday usage peaks around 09:00–11:00 and 14:00–16:00 with a lunch-time dip, while weekends stay far lower; usage is also strongly tied to lagging reactive power (r = 0.90).

## Dashboard

| Page | Route | Purpose |
|---|---|---|
| Home | `/` | Overview and navigation |
| Dashboard | `/dashboard` | Energy by hour / load type / day / month, correlation heatmap, PCA plots, model comparison |
| Prediction | `/predict` | Form with every model input; returns the predicted kWh on the same page, with input validation and out-of-range warnings |
| Health check | `/health` | Returns 200 when the model is loaded |

## Approach

```
raw CSV ─► time features (hour, day, month, weekday flag) + Power Factor Ratio
        ─► drop leaky / duplicate columns (CO₂, WeekStatus, date)
        ─► 80/20 split ─► one-hot encode ─► StandardScaler ─► [PCA] ─► Regressor
        ─► 5-fold CV model selection ─► joblib pipeline ─► Flask app
```

- **Encoding:** one-hot for `Load_Type` and `Day_of_week`, because they are nominal and label encoding would invent a false order.
- **No leakage:** the scaler and PCA are fitted on the training data only. Cross-validation refits the whole pipeline in every fold.
- **Deployment-safe:** the saved `model.joblib` contains the encoder, scaler and model, so preprocessing cannot get out of sync with the model.
- **Reproducible:** fixed random seeds, library versions pinned automatically by the notebook, and reports generated from the real results (no hand-typed numbers).

## Tech stack
Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Flask · Gunicorn · joblib · Render

## Repository structure
```
├── app.py                  Flask application (routes, validation, prediction)
├── steel_utils.py          Data loading, feature engineering, pipelines, metrics, plotting, report writer
├── model.joblib            Trained pipeline (encoder + scaler + Random Forest)
├── notebooks/pca.ipynb     Full experiment with outputs: baselines, PCA analysis, comparison
├── templates/  static/     HTML pages, CSS and generated charts
├── artifacts/              Metrics and model metadata read by the app
├── reports/                Dimensionality reduction report and final report
├── data/                   Steel_industry_data.csv (UCI)
├── scripts/                Data download, notebook runner, live-deployment tester
├── tests/smoke_test.py     End-to-end check of all routes and input validation
├── render.yaml             Render deployment blueprint
└── requirements.txt        Pinned dependencies
```

## Run locally
Requires Python 3.12.
```bash
git clone https://github.com/rafiul254/steel-energy-dashboard.git
cd steel-energy-dashboard
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python tests/smoke_test.py        # optional sanity check
python app.py                     # open http://localhost:5000
```

**Retrain from scratch** (about 6 minutes; regenerates the model, plots and reports):
```bash
pip install -r requirements-dev.txt
python scripts/run_notebook.py
```

## Deployment (Render, free tier)
The app runs as a Render web service (`render.yaml` is included).
1. Render → **New → Web Service** → connect this GitHub repository.
2. Runtime **Python 3**, Instance type **Free**, Build command `pip install -r requirements.txt`,
   Start command `gunicorn app:app --workers 1 --threads 2 --timeout 120`, and the environment variable `PYTHON_VERSION=3.12.8`.
3. After the first deploy, verify the live app with three different inputs:
   ```bash
   python scripts/test_live.py https://YOUR-APP-URL
   ```
   Results are saved in [`reports/final_report.md`](reports/final_report.md).

> The free instance sleeps after 15 minutes without traffic, so the first request after a pause can take about a minute.

## Documentation
- [`reports/dimensionality_reduction_report.md`](reports/dimensionality_reduction_report.md): PCA analysis, loadings and the accuracy-vs-compression answer
- [`reports/final_report.md`](reports/final_report.md): three-way model comparison, production recommendation and live-test results

## Dataset
Sathishkumar V. E., Shin C., Cho Y. (2021). *Steel Industry Energy Consumption*. UCI Machine Learning Repository, CC BY 4.0. https://doi.org/10.24432/C52G8C

## Author
Built by **Rafiul Islam** ([@rafiul254](https://github.com/rafiul254)) as part of a machine-learning internship task.
