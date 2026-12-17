# Diabetes classification · ChatGPT

[Project overview](../README.md) · [Open notebook](../MLNN_ChatGPT.ipynb)

[Baseline results](#baseline-results) · [Tuning](#hyperparameter-tuning) · [Evaluation](#model-evaluation) · [Errors](#prediction-errors)

## Setup

<details>
<summary>Show Python · cell 2</summary>

```python
%pip install -q scikit-learn==1.9.1 xgboost==3.4.1 pandas numpy matplotlib seaborn openpyxl
```

</details>

## Part 1 | Read the original values
Disabling automatic NA recognition preserves text markers and distinguishes stored numbers from text.

<details>
<summary>Show Python · cell 4</summary>

```python
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

source = Path("MLNN_assignment_data_2026A.xlsx")
raw = pd.read_excel(source, sheet_name="Data", header=1, dtype=object,
                    keep_default_na=False, engine="openpyxl")
raw.columns = raw.columns.str.strip()
raw = raw.rename(columns={"Outcome / Target": "outcome"})

# Keep the original feature headings in the CSV and use shorter labels in figures.
labels = {
    "Pregnancies": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose (mg/dL)",
    "Blood Pressure": "Blood pressure (mmHg)",
    "SKIN_THICKNESS": "Skin thickness (mm)",
    "Insulin (mu U/ml)": "Insulin (µU/mL)",
    "BMI": "BMI (kg/m²)",
    "Diabetes_Pedigree_Func": "Diabetes pedigree function",
    "Age": "Age (years)",
}
features = list(labels)
assert set(raw.columns) == set(features + ["outcome"])
print("Input shape", raw.shape)
print("Physical blanks before cleaning")
print((raw.isna() | raw.eq("")).sum())
```

</details>

```text
Input shape (776, 9)
Physical blanks before cleaning
Pregnancies               0
glucose_level (mg/dL)     0
Blood Pressure            0
SKIN_THICKNESS            0
Insulin (mu U/ml)         0
BMI                       0
Diabetes_Pedigree_Func    0
Age                       0
outcome                   0
dtype: int64
```

### Repair formats before checking numeric values
Unexpected tokens raise an error. This prevents silent data loss from failed conversions.

<details>
<summary>Show Python · cell 6</summary>

```python
markers = {"?", "n/a", "missing", "null", "none", "-999"}
units = {"glucose_level (mg/dL)": " mg/dL", "Blood Pressure": " mmHg", "BMI": " kg/m2"}
zero_invalid = ["glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
                "Insulin (mu U/ml)", "BMI"]
parsed = pd.DataFrame(index=raw.index)
marker_counts = {}

for col in features:
    tokens = raw[col].astype("string").str.strip().str.strip('"').str.strip()
    missing = tokens.str.lower().isin(markers)
    marker_counts[col] = int(missing.sum())
    tokens = tokens.mask(missing)
    if col in units:
        tokens = tokens.str.removesuffix(units[col]).str.strip()
    if col == "Insulin (mu U/ml)":
        tokens = tokens.replace("zero", "0")
    tokens = tokens.str.replace(",", ".", regex=False)
    parsed[col] = pd.to_numeric(tokens, errors="raise").astype(float)
    assert parsed[col].isna().equals(missing), col

# Numeric 0/1 and their text equivalents share keys after conversion to strings.
mapping = {"0": 0, "negative": 0, "neg": 0, "no": 0, "false": 0,
           "1": 1, "positive": 1, "pos": 1, "yes": 1, "true": 1}
target = raw["outcome"].astype("string").str.strip().str.lower()
unknown = target[~target.isin(mapping)]
if not unknown.empty:
    raise ValueError(f"Unexpected outcome values {unknown.unique()}")
parsed["outcome"] = target.map(mapping).astype("int64")
marker_counts["outcome"] = 0
```

</details>

### Apply the specified exclusions and retain the first copy
Recovered counts include valid values stored as text, including text outcome labels.
Counts refer to the full input until the final column. Invalid zeros in text form are excluded from recoveries.

<details>
<summary>Show Python · cell 8</summary>

```python
validated = parsed.copy()
validated[zero_invalid] = parsed[zero_invalid].mask(parsed[zero_invalid].eq(0), np.nan)
validated.loc[~parsed["Age"].between(0, 120), "Age"] = np.nan
validated.loc[parsed["SKIN_THICKNESS"].eq(99), "SKIN_THICKNESS"] = np.nan

# Compare all nine columns. Verify that validation has not merged distinct records.
duplicate = validated.duplicated(keep="first")
assert duplicate.equals(raw.duplicated(keep="first"))
clean = validated.drop_duplicates(keep="first").reset_index(drop=True)
was_text = raw.apply(lambda series: series.map(lambda value: isinstance(value, str)))
audit = pd.DataFrame({
    "Markers before": pd.Series(marker_counts),
    "Recovered": (was_text & validated.notna()).sum(),
    "New invalid": (parsed.notna() & validated.isna()).sum(),
    "NA before dedup": validated.isna().sum(),
    "NA after": clean.isna().sum(),
})
print(audit.to_string())
print("Duplicate copies removed", duplicate.sum())
print("Clean shape", clean.shape)
assert clean["outcome"].isin([0, 1]).all() and not clean.duplicated().any()
assert clean["Pregnancies"].eq(0).any()
# Empty CSV fields reload as NaN with pd.read_csv. Imputation belongs in the training pipeline.
clean.to_csv("cleaned_data.csv", index=False, na_rep="")
```

</details>

```text
Markers before  Recovered  New invalid  NA before dedup  NA after
Pregnancies                         25         43            0               25        25
glucose_level (mg/dL)               34         66            5               39        39
Blood Pressure                      30         65           33               63        63
SKIN_THICKNESS                       0          0          231              231       228
Insulin (mu U/ml)                   47          0          369              416       410
BMI                                 21         84           10               31        30
Diabetes_Pedigree_Func               0        119            0                0         0
Age                                  0          0            2                2         2
outcome                              0        326            0                0         0
Duplicate copies removed 8
Clean shape (768, 9)
```

## Part 2 | Exploratory data analysis
Each plot uses observed values only. Histograms are normalised separately within each class.

<details>
<summary>Show Python · cell 10</summary>

```python
plot_dir = Path("plots")
plot_dir.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.05)
colors = ["#166680", "#D65930"]
classes = ["0 · Negative", "1 · Positive"]

def save_plot(fig, name):
    """Save the full-resolution figure before displaying it in the notebook."""
    fig.savefig(plot_dir / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)

def feature_grid(title):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.subplots_adjust(top=.82, bottom=.10, hspace=.53, wspace=.36)
    fig.suptitle(title, fontsize=20, weight="bold", y=.98)
    for ax, col in zip(axes.flat, features):
        ax.set_title(labels[col], weight="bold", fontsize=12)
        ax.tick_params(labelsize=9)
    return fig, axes.flat
```

</details>

### 1. Class balance

<details>
<summary>Show Python · cell 12</summary>

```python
counts = clean["outcome"].value_counts().reindex([0, 1])
fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(classes, counts, color=colors, width=.55)
ax.bar_label(bars, labels=[f"{n} ({n / len(clean):.1%})" for n in counts], padding=5)
ax.set(xlabel="Outcome", ylabel="Number of observations", ylim=(0, counts.max()*1.2))
ax.set_title("Class balance after cleaning", weight="bold", pad=12)
ax.grid(axis="x", visible=False)
save_plot(fig, "01_class_balance.png")
```

</details>

![Class balance](plots/ChatGPT_plot_1.png)

Negative outcomes account for 500 of 768 observations (65.1%), while 268 are positive (34.9%).
A classifier that always predicts negative would achieve 65.1% accuracy and miss every positive case.

### 2. Feature distributions by outcome

<details>
<summary>Show Python · cell 15</summary>

```python
fig, axes = feature_grid("Feature distributions by outcome")
fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(colors, classes)],
           loc="upper center", bbox_to_anchor=(.5, .93), ncol=2, frameon=False)
for ax, col in zip(axes, features):
    observed = clean[[col, "outcome"]].dropna()
    bins = np.arange(-.5, observed[col].max()+1.5) if col == "Pregnancies" else 22
    sns.histplot(data=observed, x=col, hue="outcome", hue_order=[0, 1],
                 palette=colors, stat="density", common_norm=False, bins=bins,
                 kde=True, alpha=.32, legend=False, ax=ax)
    ax.set(xlabel="", ylabel="Density")
save_plot(fig, "02_distributions.png")
```

</details>

![Feature distributions](plots/ChatGPT_plot_2.png)

The positive group tends to have higher glucose values, although the two distributions overlap.
Insulin and diabetes pedigree scores have long right tails, with a few observations far above most values.

### 3. Pearson correlations

<details>
<summary>Show Python · cell 18</summary>

```python
# Each coefficient uses rows where both variables were observed.
short = ["Pregnancies", "Glucose", "Blood pressure", "Skin thickness",
         "Insulin", "BMI", "Pedigree", "Age", "Outcome"]
corr = clean[features + ["outcome"]].corr(method="pearson")
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1,
            square=True, linewidths=.6, xticklabels=short, yticklabels=short,
            cbar_kws={"label": "Pearson r", "shrink": .8}, ax=ax)
plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
ax.set_title("Pearson correlations using available pairs", weight="bold", pad=15)
save_plot(fig, "03_correlations.png")
```

</details>

![Correlation matrix](plots/ChatGPT_plot_3.png)

Glucose has the strongest linear association with outcome (r = 0.50), followed by BMI (0.32) and insulin (0.31).
The insulin estimate uses only 358 observations because 410 values are missing.

### 4. Feature boxplots by outcome

<details>
<summary>Show Python · cell 21</summary>

```python
fig, axes = feature_grid("Feature medians and spread by outcome")
for ax, col in zip(axes, features):
    sns.boxplot(data=clean, x="outcome", y=col, hue="outcome", order=[0, 1],
                hue_order=[0, 1], palette=colors, dodge=False, width=.53,
                fliersize=3, linewidth=1.3, ax=ax)
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    ax.set_xticks([0, 1], labels=classes)
    ax.set(xlabel="Outcome", ylabel="")
save_plot(fig, "04_boxplots.png")
```

</details>

![Boxplots](plots/ChatGPT_plot_4.png)

The positive group has higher median glucose (140.5 vs 107 mg/dL) and BMI (34.3 vs 30.1 kg/m²).
Median blood pressure differs by only 4 mmHg (74 vs 70), and the middle halves of the two groups overlap substantially.

## Baseline results

<details>
<summary>Show Python · cell 23</summary>

```python
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

print("scikit-learn", sklearn.__version__, "| XGBoost", xgboost.__version__,
      "| pandas", pd.__version__, "| NumPy", np.__version__)
data = pd.read_csv("cleaned_data.csv")
X = data.drop(columns="outcome")
y = data["outcome"]
assert X.shape[1] == 8 and set(y.unique()) == {0, 1}
print("Predictor shape", X.shape)
print(y.value_counts().sort_index().to_string())
seeds = [42, 43, 44, 45, 46]
splits = {"70/30": 0.30, "80/20": 0.20}
```

</details>

```text
scikit-learn 1.9.1 | XGBoost 3.4.1 | pandas 2.2.3 | NumPy 2.4.6
Predictor shape (768, 8)
outcome
0    500
1    268
```

<details>
<summary>Show Python · cell 24</summary>

```python
def score_model(pipeline, features, actual):
    """Evaluate default class predictions and positive-class probabilities."""
    predicted = pipeline.predict(features)
    # Both models order the binary classes as [0, 1].
    probability = pipeline.predict_proba(features)[:, 1]
    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Balanced accuracy": balanced_accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, pos_label=1, zero_division=0),
        "Recall": recall_score(actual, predicted, pos_label=1, zero_division=0),
        "F1": f1_score(actual, predicted, pos_label=1, zero_division=0),
        "Macro F1": f1_score(actual, predicted, average="macro", zero_division=0),
        "ROC-AUC": roc_auc_score(actual, probability),
    }
```

</details>

<details>
<summary>Show Python · cell 25</summary>

```python
records = []
for split, test_size in splits.items():
    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed
        )
        assert X_train.index.intersection(X_test.index).empty
        negatives, positives = y_train.value_counts().reindex([0, 1])
        weight = negatives / positives
        print(f"{split}  seed={seed}  train={len(y_train)}  test={len(y_test)}  "
              f"scale_pos_weight={negatives}/{positives} = {weight:.4f}")

        models = {
            "Random Forest": RandomForestClassifier(
                random_state=seed, class_weight="balanced"
            ),
            "XGBoost": XGBClassifier(
                random_state=seed, scale_pos_weight=weight
            ),
        }
        for name, model in models.items():
            pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", model),
            ])
            pipeline.fit(X_train, y_train)
            # Verify learned medians against training rows alone.
            np.testing.assert_allclose(
                pipeline.named_steps["imputer"].statistics_, X_train.median().to_numpy()
            )
            for subset, features, actual in [
                ("Train", X_train, y_train), ("Test", X_test, y_test)
            ]:
                scores = score_model(pipeline, features, actual)
                for metric, value in scores.items():
                    records.append((name, split, seed, subset, metric, value))

runs = pd.DataFrame(records, columns=["Model", "Split", "Seed", "Subset", "Metric", "Score"])
assert len(runs) == 280 and runs["Score"].between(0, 1).all()
```

</details>

```text
70/30  seed=42  train=537  test=231  scale_pos_weight=350/187 = 1.8717
70/30  seed=43  train=537  test=231  scale_pos_weight=350/187 = 1.8717
70/30  seed=44  train=537  test=231  scale_pos_weight=350/187 = 1.8717
70/30  seed=45  train=537  test=231  scale_pos_weight=350/187 = 1.8717
70/30  seed=46  train=537  test=231  scale_pos_weight=350/187 = 1.8717
80/20  seed=42  train=614  test=154  scale_pos_weight=400/214 = 1.8692
80/20  seed=43  train=614  test=154  scale_pos_weight=400/214 = 1.8692
80/20  seed=44  train=614  test=154  scale_pos_weight=400/214 = 1.8692
80/20  seed=45  train=614  test=154  scale_pos_weight=400/214 = 1.8692
80/20  seed=46  train=614  test=154  scale_pos_weight=400/214 = 1.8692
```

<details>
<summary>Show Python · cell 26</summary>

```python
keys = ["Model", "Split", "Metric"]
groups = runs.groupby(keys + ["Subset"], sort=False)["Score"]
assert groups.size().eq(len(seeds)).all()
summary = groups.agg(["mean", "std"]).unstack("Subset")
summary.columns = [f"{subset}_{stat}" for stat, subset in summary.columns]
summary = summary[["Train_mean", "Train_std", "Test_mean", "Test_std"]].reset_index()
summary.to_csv("baseline_results.csv", index=False)
print(summary.to_string(index=False, float_format="{:.4f}".format))
```

</details>

```text
Model Split            Metric  Train_mean  Train_std  Test_mean  Test_std
Random Forest 70/30          Accuracy      0.9996     0.0008     0.7558    0.0275
Random Forest 70/30 Balanced accuracy      0.9997     0.0006     0.7410    0.0338
Random Forest 70/30         Precision      0.9989     0.0024     0.6404    0.0341
Random Forest 70/30            Recall      1.0000     0.0000     0.6914    0.0592
Random Forest 70/30                F1      0.9995     0.0012     0.6645    0.0431
Random Forest 70/30          Macro F1      0.9996     0.0009     0.7362    0.0313
Random Forest 70/30           ROC-AUC      1.0000     0.0000     0.8261    0.0174
Random Forest 80/20          Accuracy      0.9993     0.0009     0.7506    0.0135
Random Forest 80/20 Balanced accuracy      0.9995     0.0007     0.7330    0.0160
Random Forest 80/20         Precision      0.9981     0.0025     0.6370    0.0214
Random Forest 80/20            Recall      1.0000     0.0000     0.6741    0.0406
Random Forest 80/20                F1      0.9991     0.0013     0.6544    0.0216
Random Forest 80/20          Macro F1      0.9993     0.0010     0.7296    0.0148
Random Forest 80/20           ROC-AUC      1.0000     0.0000     0.8342    0.0229
      XGBoost 70/30          Accuracy      1.0000     0.0000     0.7385    0.0185
      XGBoost 70/30 Balanced accuracy      1.0000     0.0000     0.7118    0.0266
      XGBoost 70/30         Precision      1.0000     0.0000     0.6284    0.0251
      XGBoost 70/30            Recall      1.0000     0.0000     0.6222    0.0621
      XGBoost 70/30                F1      1.0000     0.0000     0.6242    0.0391
      XGBoost 70/30          Macro F1      1.0000     0.0000     0.7117    0.0244
      XGBoost 70/30           ROC-AUC      1.0000     0.0000     0.7963    0.0219
      XGBoost 80/20          Accuracy      1.0000     0.0000     0.7442    0.0300
      XGBoost 80/20 Balanced accuracy      1.0000     0.0000     0.7153    0.0294
      XGBoost 80/20         Precision      1.0000     0.0000     0.6442    0.0568
      XGBoost 80/20            Recall      1.0000     0.0000     0.6185    0.0594
      XGBoost 80/20                F1      1.0000     0.0000     0.6287    0.0398
      XGBoost 80/20          Macro F1      1.0000     0.0000     0.7165    0.0305
      XGBoost 80/20           ROC-AUC      1.0000     0.0000     0.8001    0.0373
```

## Hyperparameter tuning

<details>
<summary>Show Python · cell 27</summary>

```python
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

print("scikit-learn", sklearn.__version__, "| xgboost", xgboost.__version__)
assert (sklearn.__version__, xgboost.__version__) == ("1.9.1", "3.4.1"), "Check pins and restart kernel"
SEED = 42
df = pd.read_csv("cleaned_data.csv")
X, y = df.drop(columns="outcome"), df["outcome"]
assert X.shape[1] == 8 and set(y.unique()) == {0, 1}
print(X.shape, y.value_counts().to_dict())
plots = Path("plots")
plots.mkdir(exist_ok=True)
```

</details>

```text
scikit-learn 1.9.1 | xgboost 3.4.1
(768, 8) {0: 500, 1: 268}
```

<details>
<summary>Show Python · cell 28</summary>

```python
RF, XGB = "Random Forest", "XGBoost"
names = [RF, XGB]
spaces = {
    RF: dict(n_estimators=[100, 150, 250], max_depth=[3, 5, 7, 10, None],
             min_samples_leaf=[2, 4, 8, 12], max_features=["sqrt", 0.5, 0.75]),
    XGB: dict(n_estimators=[50, 100, 150, 200], max_depth=[2, 3, 4, 5],
              min_child_weight=[1, 3, 5, 8], learning_rate=[0.03, 0.06, 0.1, 0.2],
              subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.7, 0.85, 1.0],
              reg_lambda=[1, 3, 6, 10]),
}

class WeightedXGB(XGBClassifier):
    """Recalculate the weight on each fit, including each CV training fold."""
    def fit(self, X, y, **kwargs):
        negatives, positives = np.bincount(np.asarray(y, dtype=int), minlength=2)
        self.set_params(scale_pos_weight=float(negatives / positives))
        return super().fit(X, y, **kwargs)

def make_pipeline(name):
    # Parallelise the search across fits, keeping individual fits single-threaded.
    if name == RF:
        model = RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1)
    else:
        model = WeightedXGB(random_state=SEED, n_jobs=1)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])

def tune(name, features, labels):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        make_pipeline(name), {"model__" + k: v for k, v in spaces[name].items()},
        n_iter=25, cv=cv, scoring="f1", n_jobs=-1, random_state=SEED,
        refit=True, error_score="raise",
    )
    return search.fit(features, labels)
```

</details>

<details>
<summary>Show Python · cell 29</summary>

```python
splits = {}
fitted = {}
for split, fraction in [("70/30", 0.30), ("80/20", 0.20)]:
    train, test, yt, ye = train_test_split(
        X, y, test_size=fraction, stratify=y, random_state=SEED
    )
    assert train.index.intersection(test.index).empty
    splits[split] = train, test, yt, ye
    print(split, "train/test", len(train), len(test), "training counts", yt.value_counts().to_dict())
    for name in names:
        baseline = make_pipeline(name).fit(train, yt)
        search = tune(name, train, yt)
        best = search.best_estimator_
        for variant, pipe in [("Baseline", baseline), ("Tuned", best)]:
            np.testing.assert_allclose(pipe["imputer"].statistics_, train.median())
            if name == XGB:
                assert np.isclose(pipe["model"].scale_pos_weight, (yt == 0).sum() / yt.sum())
            fitted[split, name, variant] = pipe
        params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
        print(name, "mean CV F1", round(search.best_score_, 4), params)
```

</details>

```text
70/30 train/test 537 231 training counts {0: 350, 1: 187}
Random Forest mean CV F1 0.6671 {'n_estimators': 250, 'min_samples_leaf': 4, 'max_features': 0.5, 'max_depth': 10}
XGBoost mean CV F1 0.6764 {'subsample': 0.7, 'reg_lambda': 1, 'n_estimators': 100, 'min_child_weight': 3, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 1.0}
80/20 train/test 614 154 training counts {0: 400, 1: 214}
Random Forest mean CV F1 0.6987 {'n_estimators': 250, 'min_samples_leaf': 8, 'max_features': 0.5, 'max_depth': 5}
XGBoost mean CV F1 0.6951 {'subsample': 1.0, 'reg_lambda': 3, 'n_estimators': 50, 'min_child_weight': 8, 'max_depth': 2, 'learning_rate': 0.1, 'colsample_bytree': 0.7}
```

<details>
<summary>Show Python · cell 30</summary>

```python
curves = {}
for split, (train, _, yt, _) in splits.items():
    fit_x, val_x, fit_y, val_y = train_test_split(
        train, yt, test_size=0.20, stratify=yt, random_state=SEED
    )
    print(split, "curve training/validation", len(fit_x), len(val_x))
    for name in names:
        inner = tune(name, fit_x, fit_y)
        # Hold other parameters fixed and vary only the ensemble size.
        steps = sorted({1, 5, 10, 25, 50, 75, 100, 150, 200, 250,
                        inner.best_params_["model__n_estimators"]})
        points = []
        for size in steps:
            pipe = make_pipeline(name).set_params(**inner.best_params_)
            pipe.set_params(model__n_estimators=size).fit(fit_x, fit_y)
            points.append((size, f1_score(fit_y, pipe.predict(fit_x)),
                           f1_score(val_y, pipe.predict(val_x))))
        curves[split, name] = np.array(points)
```

</details>

```text
70/30 curve training/validation 429 108
80/20 curve training/validation 491 123
```

<details>
<summary>Show Python · cell 31</summary>

```python
def evaluate(pipe, features, actual):
    # Both binary classifiers assign exact probability ties to class zero.
    probability = pipe.predict_proba(features)[:, 1]
    pred = (probability > 0.5).astype(int)
    scores = {
        "Accuracy": accuracy_score(actual, pred),
        "Balanced accuracy": balanced_accuracy_score(actual, pred),
        "Precision": precision_score(actual, pred, pos_label=1, zero_division=0),
        "Recall": recall_score(actual, pred, pos_label=1),
        "F1": f1_score(actual, pred, pos_label=1),
        "Macro F1": f1_score(actual, pred, average="macro"),
        "ROC-AUC": roc_auc_score(actual, probability),
    }
    return scores, pred, probability

rows, predictions = [], {}
for (split, name, variant), pipe in fitted.items():
    train, test, yt, ye = splits[split]
    for subset, xx, yy in [("Train", train, yt), ("Test", test, ye)]:
        scores, pred, prob = evaluate(pipe, xx, yy)
        rows.append({"Split": split, "Model": name, "Settings": variant,
                     "Subset": subset, **scores})
        if subset == "Test" and variant == "Tuned":
            predictions[split, name] = pred, prob

results = pd.DataFrame(rows)
assert results.shape == (16, 11) and not results.isna().any().any()
print(results.to_string(index=False, float_format="{:.4f}".format))
results.to_csv("tuned_results.csv", index=False)
gaps = results.pivot(index=["Split", "Model", "Settings"], columns="Subset", values="F1")
gaps["Train minus test"] = gaps["Train"] - gaps["Test"]
print(gaps.round(4).to_string())
```

</details>

```text
Split         Model Settings Subset  Accuracy  Balanced accuracy  Precision  Recall     F1  Macro F1  ROC-AUC
70/30 Random Forest Baseline  Train    1.0000             1.0000     1.0000  1.0000 1.0000    1.0000   1.0000
70/30 Random Forest Baseline   Test    0.7359             0.7115     0.6220  0.6296 0.6258    0.7109   0.8200
70/30 Random Forest    Tuned  Train    0.9069             0.9161     0.8157  0.9465 0.8762    0.9008   0.9785
70/30 Random Forest    Tuned   Test    0.7446             0.7380     0.6170  0.7160 0.6629    0.7286   0.8249
70/30       XGBoost Baseline  Train    1.0000             1.0000     1.0000  1.0000 1.0000    1.0000   1.0000
70/30       XGBoost Baseline   Test    0.7489             0.7186     0.6494  0.6173 0.6329    0.7211   0.7959
70/30       XGBoost    Tuned  Train    0.8156             0.8212     0.6947  0.8396 0.7603    0.8053   0.9111
70/30       XGBoost    Tuned   Test    0.7706             0.7694     0.6458  0.7654 0.7006    0.7573   0.8343
80/20 Random Forest Baseline  Train    1.0000             1.0000     1.0000  1.0000 1.0000    1.0000   1.0000
80/20 Random Forest Baseline   Test    0.7403             0.7361     0.6094  0.7222 0.6610    0.7252   0.8044
80/20 Random Forest    Tuned  Train    0.8078             0.8177     0.6791  0.8505 0.7552    0.7985   0.9187
80/20 Random Forest    Tuned   Test    0.7403             0.7489     0.6000  0.7778 0.6774    0.7300   0.8070
80/20       XGBoost Baseline  Train    1.0000             1.0000     1.0000  1.0000 1.0000    1.0000   1.0000
80/20       XGBoost Baseline   Test    0.7208             0.6956     0.6000  0.6111 0.6055    0.6947   0.7933
80/20       XGBoost    Tuned  Train    0.8013             0.8073     0.6756  0.8271 0.7437    0.7907   0.8966
80/20       XGBoost    Tuned   Test    0.7208             0.7381     0.5733  0.7963 0.6667    0.7132   0.8041
Subset                          Test   Train  Train minus test
Split Model         Settings                                  
70/30 Random Forest Baseline  0.6258  1.0000            0.3742
                    Tuned     0.6629  0.8762            0.2134
      XGBoost       Baseline  0.6329  1.0000            0.3671
                    Tuned     0.7006  0.7603            0.0597
80/20 Random Forest Baseline  0.6610  1.0000            0.3390
                    Tuned     0.6774  0.7552            0.0778
      XGBoost       Baseline  0.6055  1.0000            0.3945
                    Tuned     0.6667  0.7437            0.0770
```

## Model evaluation

<details>
<summary>Show Python · cell 32</summary>

```python
sns.set_theme(style="whitegrid", font_scale=1.02)
colors = ["#146779", "#BF5028"]
def save(fig, filename):
    fig.savefig(plots / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
fig.suptitle("Tuned classifiers · held-out test counts", weight="bold", fontsize=17)
for i, (split, (_, _, _, ye)) in enumerate(splits.items()):
    for j, name in enumerate(names):
        ax = axes[i, j]
        matrix = confusion_matrix(ye, predictions[split, name][0], labels=[0, 1])
        annotations = np.array([f"{key}\n{n}" for key, n in
                                zip(["TN", "FP", "FN", "TP"], matrix.ravel())]).reshape(2, 2)
        sns.heatmap(matrix, annot=annotations, fmt="", annot_kws={"fontsize": 14},
                    cbar=False, cmap="Blues", vmin=0, vmax=ye.eq(0).sum(),
                    xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"], ax=ax)
        ax.set(title=f"{split}  ·  {name}", xlabel="Predicted", ylabel="Actual")
        ax.tick_params(axis="y", rotation=0)
save(fig, "01_confusion.png")
```

</details>

### Confusion matrices

![Confusion matrices](plots/ChatGPT_plot_5.png)

<details>
<summary>Show Python · cell 33</summary>

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
fig.suptitle("Tuned classifiers · test ROC curves", fontsize=17, weight="bold")
for ax, (split, (_, _, _, ye)) in zip(axes, splits.items()):
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    for name, color in zip(names, colors):
        prob = predictions[split, name][1]
        fpr, tpr, _ = roc_curve(ye, prob)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name}  AUC {roc_auc_score(ye, prob):.3f}")
    ax.set(title=f"{split}  ·  n = {len(ye)}", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
save(fig, "02_roc.png")
```

</details>

### ROC curves

![ROC curves](plots/ChatGPT_plot_6.png)

<details>
<summary>Show Python · cell 34</summary>

```python
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharey=True)
fig.suptitle("Training and internal validation · positive-class F1", weight="bold", fontsize=17)
for i, split in enumerate(splits):
    for j, name in enumerate(names):
        ax = axes[i, j]
        size, training, validation = curves[split, name].T
        ax.plot(size, training, "o-", ms=4, label="Training", color=colors[0])
        ax.plot(size, validation, "s--", ms=4, label="Validation", color=colors[1])
        ax.set(title=f"{split}  ·  {name}", ylabel="Positive F1", ylim=(0, 1.04),
               xlabel="Number of trees" if name == RF else "Boosting rounds")
        ax.legend(loc="lower right", ncol=2, fontsize=9)
save(fig, "03_learning_curves.png")
```

</details>

### Learning curves

![Learning curves](plots/ChatGPT_plot_7.png)

<details>
<summary>Show Python · cell 35</summary>

```python
short = dict(zip(X.columns, ["Pregnancies", "Glucose", "Blood pressure", "Skin thickness",
                             "Insulin", "BMI", "Pedigree", "Age"]))
fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
fig.suptitle("Tuned feature importance · 20 test permutations per feature", fontsize=17, weight="bold")
for i, (split, (_, test, _, ye)) in enumerate(splits.items()):
    ax1, ax2 = axes[i]
    for j, name in enumerate(names):
        pipe = fitted[split, name, "Tuned"]
        perm = permutation_importance(pipe, test, ye, scoring="f1", n_repeats=20,
                                      random_state=SEED, n_jobs=1)
        pos = np.arange(X.shape[1]) + (j - 0.5) * 0.36
        ax1.barh(pos, pipe["model"].feature_importances_, .34, color=colors[j], label=name)
        ax2.barh(pos, perm.importances_mean, .34, color=colors[j], xerr=perm.importances_std,
                 error_kw={"elinewidth": 1, "capsize": 2})
    for ax in (ax1, ax2):
        ax.set_yticks(np.arange(X.shape[1]), labels=[short[c] for c in X])
        ax.invert_yaxis()
        ax.axvline(0, color="#333333", lw=.8)
    ax1.set(title=f"{split}  ·  Built-in", xlabel="Normalised impurity decrease or gain")
    ax2.set(title=f"{split}  ·  Permutation", xlabel="Decrease in positive F1 (mean ± SD)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
save(fig, "04_importance.png")
```

</details>

### Feature importance

![Feature importance](plots/ChatGPT_plot_8.png)

## Prediction errors

<details>
<summary>Show Python · cell 36</summary>

```python
train, test, yt, ye = splits["80/20"]
cases = test.copy()
cases["Actual"] = ye
for name in names:
    cases[name + " P(1)"] = predictions["80/20", name][1]
rf, xgb = [predictions["80/20", name][0] for name in names]
shared = cases.loc[(rf != ye) & (xgb != ye)].sort_index()
examples = shared.groupby("Actual").head(3).copy()
examples["Error"] = examples["Actual"].map({1: "FN", 0: "FP"})
examples.index.name = "CSV index"
print(examples.rename(columns=short).to_string(float_format="{:.4f}".format))
print("Training medians by class")
print(train.groupby(yt).median().rename(columns=short).to_string())
```

</details>

```text
Pregnancies  Glucose  Blood pressure  Skin thickness  Insulin     BMI  Pedigree     Age  Actual  Random Forest P(1)  XGBoost P(1) Error
CSV index                                                                                                                                         
6               3.0000  78.0000         50.0000         32.0000  88.0000 31.0000    0.2480 26.0000       1              0.1044        0.0687    FN
38              2.0000  90.0000         68.0000         42.0000      NaN 38.2000    0.5030 27.0000       1              0.2338        0.2087    FN
44              7.0000 159.0000         64.0000             NaN      NaN 27.4000    0.2940 40.0000       0              0.6869        0.8046    FP
124             0.0000 113.0000         76.0000             NaN      NaN 33.3000    0.2780 23.0000       1              0.2432        0.3220    FN
144             4.0000 154.0000         62.0000         31.0000 284.0000 32.8000    0.2370 23.0000       0              0.6471        0.5502    FP
153             1.0000 153.0000         82.0000         42.0000 485.0000 40.6000    0.6870 23.0000       0              0.6824        0.6536    FP
Training medians by class
         Pregnancies  Glucose  Blood pressure  Skin thickness  Insulin    BMI  Pedigree   Age
outcome                                                                                      
0                2.0    108.0            70.0            27.0    100.0  30.10    0.3415  27.0
1                4.0    141.0            75.5            33.0    175.0  34.45    0.4610  36.0
```
