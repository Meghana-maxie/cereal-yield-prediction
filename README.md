# Cereal Crop Yield Prediction

A Random Forest model predicting yield for six cereal crops (Rice, Wheat, Maize, Bajra, Jowar, Barley) using India's crop production dataset (1997–2020).

## The Data

The raw dataset has 19,689 rows covering all crop types across Indian states, 1997–2020, with columns for `Crop`, `Crop_Year`, `Season`, `State`, `Area`, `Production`, `Annual_Rainfall`, `Fertilizer`, `Pesticide`, and `Yield`. No missing values in any column.

Filtering to the six cereals of interest leaves **4,051 rows**.

## Cleaning Decisions

Three issues showed up during exploration, each handled deliberately:

1. **Whitespace in `Season` values.** Season strings had trailing spaces (`'Kharif     '` vs `'Kharif'`), which silently created duplicate categories. Stripped before doing anything else — this kind of thing is easy to miss because `.unique()` looks fine at a glance until you print the values with visible boundaries.

2. **`'Whole Year'` season rows.** These rows describe crops (mostly perennial or multi-season entries) that don't fit a single-season yield story, and they behaved very differently — dropping them was a judgment call to keep the target variable meaningful for a single-season prediction task, not a data-quality fix. It's worth being upfront that this is a scope decision, not a cleaning decision: the model doesn't predict Whole-Year yield.

3. **One extreme outlier.** After removing Whole Year rows, the max `Yield` was still ~989 against a 75th percentile around 2.5 — a nearly 400x jump. That single row was dropped (`Yield < 900`).

Final cleaned dataset: **3,970 rows**.

![Yield distribution before and after cleaning](yield_distribution_before_after.png)

The before/after comparison makes the outlier problem obvious: pre-cleaning, the distribution is a single spike near zero with a long invisible tail out to ~1000 (the y-axis alone tells the story — one bar at ~4000 count, everything else flattened to nothing). After cleaning, the distribution actually has usable shape — a right-skewed peak around 1–3, which is a much more reasonable target for a regression model to learn.

## Model

- **Features:** `Area`, `Annual_Rainfall`, `Fertilizer`, `Pesticide` (numeric) + `Crop`, `Season`, `State` (one-hot encoded) → 45 columns after encoding.
- **Split:** 80/20 train/test, `random_state=42`.
- **Model:** `RandomForestRegressor` (default hyperparameters as a starting point).

**Baseline Random Forest performance:**

| Metric | Value |
|---|---|
| MAE | 0.322 |
| R² | 0.637 |

## Random Forest vs. Linear Regression

To check whether the Random Forest's added complexity is actually earning its keep, a `LinearRegression` was trained on the identical train/test split and feature set:

| Model | MAE | R² |
|---|---|---|
| Linear Regression | 0.623 | 0.317 |
| Random Forest | 0.322 | 0.637 |

The Random Forest roughly halves the error and more than doubles R² over the linear baseline. That's a meaningful gap, not a marginal one — it suggests the relationship between these features and yield is genuinely non-linear (e.g., interactions between Crop and State, or diminishing returns on Fertilizer), which a linear model structurally can't capture no matter how the coefficients are fit.

## Feature Importance

**What actually drives this model: `Crop` and `State`, not the numeric weather/input columns.**

Grouping the one-hot encoded columns back into their original variables and ranking by **permutation importance** (shuffle a feature, measure how much performance drops — the more trustworthy method for comparing across feature types):

| Feature | Permutation Importance |
|---|---|
| Crop | **0.494** |
| State | 0.366 |
| Area | 0.272 |
| Annual_Rainfall | 0.179 |
| Season | 0.085 |
| Pesticide | 0.065 |
| Fertilizer | 0.035 |

`Crop` and `State` together account for more of the model's predictive power than `Area`, `Annual_Rainfall`, `Fertilizer`, and `Pesticide` combined. That makes agronomic sense: which crop it is and where it's grown captures a lot of latent information the dataset doesn't have a column for — soil type, regional farming practice, irrigation infrastructure. `Fertilizer` and `Pesticide`, despite being the "inputs" you'd expect a farmer to control most directly, turn out to matter least.

**Why permutation over the RF's built-in importance?** The default `.feature_importances_` metric (impurity-based) is biased toward continuous and high-cardinality features, since they get more opportunities to split on. Run on this dataset, it tells a different and less accurate story — inflating `Fertilizer` and `Pesticide` while understating `Crop`:

| Feature | Impurity-based |
|---|---|
| State | 0.232 |
| Crop | 0.203 |
| Area | 0.202 |
| Annual_Rainfall | 0.106 |
| Pesticide | 0.102 |
| Fertilizer | 0.097 |
| Season | 0.058 |

The two methods disagree specifically because of this bias, not because of noise — which is itself worth showing rather than picking one silently.

## Tuning

A `RandomizedSearchCV` (40 iterations, 5-fold CV, scored on MAE) searched over `n_estimators`, `max_depth`, `min_samples_leaf`, `min_samples_split`, and `max_features`.

| Model | MAE | R² |
|---|---|---|
| Baseline RF (defaults) | 0.322 | 0.637 |
| Tuned RF | 0.321 | 0.644 |

Best parameters: `n_estimators=300, max_depth=30, min_samples_leaf=1, min_samples_split=2, max_features=None`.

**Honest read:** tuning barely moved the needle. The defaults were already close to a local optimum for this feature set — the ceiling here isn't the hyperparameters, it's the features. R² of ~0.64 means a third of the variance in yield is coming from things not in the dataset: soil quality, irrigation access, weather beyond annual rainfall totals (a single yearly rainfall number can't capture a mid-season drought), farming practices, and so on.

## What Would Move This Forward

- Rainfall granularity (monthly/seasonal instead of annual) is the most likely lever, since crop yield is sensitive to *when* rain falls, not just how much falls over a year.
- Soil type/quality data, if available, would likely explain a good chunk of the State effect directly rather than leaving it as a proxy.
- An interaction-aware look at Crop × State (e.g., does Rice behave differently across states than Wheat does) could clarify whether the model is really learning agronomy or just memorizing crop-state combinations.
