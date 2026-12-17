# Dimensionality Reduction Report

## 1. Data preparation
- Rows: **35,040**. Raw model inputs: **11** columns; **19** after one-hot encoding.
- New features: `Hour`, `Day_of_week`, `Month`, `Is_Weekday` (from `date`) and `Power_Factor_Ratio` = leading PF / lagging PF
  (lagging PF floored at 1 % to avoid division by zero).
- Dropped: `date` (replaced by the extracted parts), `WeekStatus` (duplicate of `Is_Weekday`) and
  **`CO2(tCO2)`**: its correlation with `Usage_kWh` is r = 0.988, so it is effectively the target in disguise (leakage).
- **Encoding: one-hot** for `Load_Type` and `Day_of_week`. They are nominal, so label encoding would invent an order
  (Light < Medium < Maximum, Monday < Tuesday ...) that distorts distance-based methods such as PCA and the linear models.
  The cost is 8 extra columns, which is small.
- Split: 80 / 20, `random_state=42`. `StandardScaler` and `PCA` are fitted on the training set only.

## 2. Baseline models (test set + 5-fold CV on the training set)
| Model | MAE | RMSE | R2 | CV_RMSE_mean | CV_RMSE_std |
|---|---|---|---|---|---|
| Linear Regression | 5.594 | 8.018 | 0.9434 | 7.980 | 0.260 |
| Ridge Regression | 5.590 | 8.019 | 0.9434 | 7.980 | 0.258 |
| Decision Tree | 0.508 | 1.256 | 0.9986 | 1.430 | 0.113 |
| Random Forest | 0.264 | 0.776 | 0.9995 | 0.959 | 0.082 |

Best by cross-validation RMSE: **Random Forest**.

## 3. PCA
- First 3 components explain **49.7%** of the variance.
- **11 of 19** components are needed to pass 95 % (PC1 explains 24.8%).
- Strongest loadings (top 3 per component):

- **PC1**: `Power_Factor_Ratio` (+0.42), `Lagging_PF` (-0.39), `Hour` (-0.37)
- **PC2**: `Is_Weekday` (+0.43), `Lagging_Reactive_kVarh` (+0.39), `Load_Type_Light_Load` (-0.36)
- **PC3**: `Load_Type_Maximum_Load` (+0.52), `Is_Weekday` (-0.44), `Day_of_week_Saturday` (+0.41)

Figures: `static/plots/pca_scree.png`, `pca_cumulative.png`, `pca_loadings.png`.

## 4. Comparison
| Version | Input features | Test RMSE | Test MAE | Test R² | CV RMSE | Latency / row (ms) | Model file (KB) |
|---|---|---|---|---|---|---|---|
| Original baseline (Random Forest) | 19 | 0.776 | 0.264 | 0.9995 | 0.959 | 9.01 | 25,794 |
| PCA - 3 components | 3 | 8.581 | 4.098 | 0.9352 | 8.623 | 9.17 | 30,015 |
| PCA - 95% variance (11 comps) | 11 | 4.721 | 2.179 | 0.9804 | 4.879 | 10.01 | 29,991 |

## 5. Answers
**Did accuracy drop significantly?** Yes, significantly. With 11 components (95% variance) RMSE changes by +508.1% (R² 0.9995 -> 0.9804), a significant drop. With only 3 components RMSE changes by +1005.4% (R² 0.9352), a significant change.

**How many features can safely be removed?** The encoded feature space has 19 columns and 11 components are needed for 95% variance (8 fewer), but this costs +508.1% RMSE, so removing dimensions is only safe if that loss is acceptable for the application.

**Would I recommend PCA for a memory-constrained device?** Not for this dataset. The 95% PCA model is 116% of the baseline file size with 1.11x its latency and +508.1% RMSE change, so the savings do not justify the cost. Keep in mind that PCA still needs the scaler and an 19x11 projection matrix on the device, and every original sensor must still be read, because each component mixes all inputs. For tree-based models, smaller trees (fewer estimators, `max_depth`) or plain feature selection usually shrink memory more directly than PCA.

**Why does PCA hurt so much here?** PCA keeps the directions with the *largest variance*, not the directions that *predict the target*. The first 3 components hold only 49.7% of the variance and 11 of 19 are needed for 95 %, so the information is spread across many features. `Hour` and `NSM` are almost the same signal (r = 1.00), which PCA compresses well, but the remaining features carry mostly independent signal. The Random Forest also splits on individual raw features (e.g. load type, reactive power); after PCA every input is a blend of all features, which blurs those clean splits. Dropping the low-variance components removes small but useful signal (variance is not the same as predictive power).
