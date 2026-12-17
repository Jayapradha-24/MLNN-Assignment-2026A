# Diabetes classification · Claude

[Project overview](../README.md) · [Open notebook](../MLNN_Claude.ipynb)

[Baseline results](#baseline-results) · [Tuning](#hyperparameter-tuning) · [Evaluation](#model-evaluation) · [Errors](#prediction-errors)

## Setup

<details>
<summary>Show Python · cell 2</summary>

```python
# Install everything the notebook needs. This must run before the imports below.
# Tested versions of every package are listed in requirements.txt.
import sys

if sys.version_info < (3, 12):
    raise RuntimeError("xgboost 3.4.1 needs Python 3.12 or newer.")

%pip install -q scikit-learn==1.9.1 xgboost==3.4.1 "pandas>=2.1" numpy matplotlib "seaborn>=0.13" openpyxl
```

</details>

<details>
<summary>Show Python · cell 3</summary>

```python
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator

# Relative paths, so the notebook runs the same way in Colab and Jupyter
INPUT_FILE = Path("MLNN_assignment_data_2026A.xlsx")
OUTPUT_FILE = Path("cleaned_data.csv")
PLOTS_DIR = Path("plots")

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Upload {INPUT_FILE} to this folder, then run this cell again.")
```

</details>

## Part 1: Cleaning

### 1.1 Load the data

By default, pandas turns some text (such as `N/A`) into NaN while loading and leaves the rest (such as `?`). Here every cell is loaded exactly as stored, so each value is handled by a rule we can see.

<details>
<summary>Show Python · cell 5</summary>

```python
# header=1: the column names are in the second row of the sheet
# dtype=object and keep_default_na=False: keep every cell exactly as stored
raw = pd.read_excel(INPUT_FILE, sheet_name="Data", header=1,
                    dtype=object, keep_default_na=False)

# Remove stray spaces from the column names and rename the target
raw.columns = raw.columns.str.strip()
raw = raw.rename(columns={"Outcome / Target": "outcome"})

TARGET = "outcome"
FEATURES = [col for col in raw.columns if col != TARGET]

print(f"Loaded {raw.shape[0]} rows and {raw.shape[1]} columns")
raw.head()
```

</details>

```text
Loaded 776 rows and 9 columns
```

```text
Pregnancies glucose_level (mg/dL) Blood Pressure SKIN_THICKNESS  \
0           6                   148             72             35   
1           1                    85             66             29   
2           8                   183             64              0   
3           1                    89             66             23   
4           0                   137             40             35   

  Insulin (mu U/ml)         BMI Diabetes_Pedigree_Func Age   outcome  
0                 0        33.6                "0.627"  50  Positive  
1                 0        26.6                  0,351  31  Negative  
2                 0        23.3                  0.672  32         1  
3                94  28.1 kg/m2                  0.167  21         0  
4               168        43,1                  2.288  33       Yes
```

### 1.2 Repair badly formatted values

Both functions below stop with an error if they meet a format they don't recognise. Nothing can become NaN by accident, which is the risk with `pd.to_numeric(errors="coerce")`.

<details>
<summary>Show Python · cell 7</summary>

```python
# Text that means "no value was recorded" (compared in lower case)
MISSING_MARKERS = {"?", "n/a", "missing", "null", "none", "-999"}

# Units typed into the cell after the number
UNIT_SUFFIX = re.compile(r"\s*(mg/dL|mmHg|kg/m2)$", flags=re.IGNORECASE)

# The 12 target variants: the numbers 1 and 0, plus these 10 text versions
LABEL_MAP = {"1": 1, "positive": 1, "pos": 1, "yes": 1, "true": 1,
             "0": 0, "negative": 0, "neg": 0, "no": 0, "false": 0}


def to_number(value):
    """Convert one feature cell to a float, or NaN if it is a missing marker."""
    text = str(value).strip().strip('"').strip()   # '"0.627"' -> '0.627'
    if text.lower() in MISSING_MARKERS:
        return np.nan
    if text.lower() == "zero":                     # 'zero' -> 0 (handled in 1.3)
        return 0.0
    text = UNIT_SUFFIX.sub("", text)               # '116 mg/dL' -> '116'
    text = text.replace(",", ".")                  # '0,351' -> '0.351'
    return float(text)                             # unknown text raises ValueError


def to_label(value):
    """Convert one target cell to the integer 1 or 0."""
    return LABEL_MAP[str(value).strip().lower()]   # unknown label raises KeyError


df = pd.DataFrame(index=raw.index)
for col in FEATURES:
    df[col] = raw[col].map(to_number).astype(float)
df[TARGET] = raw[TARGET].map(to_label).astype(int)

df.dtypes
```

</details>

```text
Pregnancies               float64
glucose_level (mg/dL)     float64
Blood Pressure            float64
SKIN_THICKNESS            float64
Insulin (mu U/ml)         float64
BMI                       float64
Diabetes_Pedigree_Func    float64
Age                       float64
outcome                     int64
dtype: object
```

### 1.3 Set impossible values to NaN and remove duplicates

Zero is a valid number of pregnancies, so `Pregnancies` is left out of the zero rule. Nothing is imputed here: that belongs in the modelling pipeline, fitted on the training data only.

<details>
<summary>Show Python · cell 9</summary>

```python
# Zero is physiologically impossible in these five columns
ZERO_MEANS_MISSING = ["glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS",
                      "Insulin (mu U/ml)", "BMI"]
df[ZERO_MEANS_MISSING] = df[ZERO_MEANS_MISSING].replace(0, np.nan)

# Ages outside 0 to 120 are impossible
df.loc[(df["Age"] < 0) | (df["Age"] > 120), "Age"] = np.nan

# A skin thickness of 99 is treated as an entry error (the next highest is 63)
df.loc[df["SKIN_THICKNESS"] == 99, "SKIN_THICKNESS"] = np.nan

# Remove exact duplicate rows, keeping the first copy of each
cleaned = df.drop_duplicates(keep="first").reset_index(drop=True)

print(f"Rows before: {len(df)}")
print(f"Duplicates removed: {len(df) - len(cleaned)}")
print(f"Rows after: {len(cleaned)}")
```

</details>

```text
Rows before: 776
Duplicates removed: 8
Rows after: 768
```

### 1.4 Report, check and save

- **missing_before:** what pandas finds by default in the raw file. It is low because most missing values are disguised as text or zeros.
- **missing_after:** missing values once the rules above are applied, before duplicates are removed.
- **missing_final:** missing values in the saved file, after duplicates are removed.
- **values_recovered:** cells stored as text that are now valid numbers.

<details>
<summary>Show Python · cell 11</summary>

```python
# Read the file the ordinary way, only to count what pandas would have found
default_read = pd.read_excel(INPUT_FILE, sheet_name="Data", header=1)
default_read.columns = raw.columns

# A cell counts as recovered if it was stored as text and now holds a number
was_text = raw.apply(lambda col: col.map(lambda value: isinstance(value, str)))

report = pd.DataFrame({
    "missing_before": default_read.isna().sum(),
    "missing_after": df.isna().sum(),
    "missing_final": cleaned.isna().sum(),
    "missing_final_%": (cleaned.isna().mean() * 100).round(1),
    "values_recovered": (was_text & df.notna()).sum(),
})
report.loc["TOTAL"] = report.sum()
report.loc["TOTAL", "missing_final_%"] = round(cleaned.isna().to_numpy().mean() * 100, 1)
count_cols = [col for col in report.columns if col != "missing_final_%"]
report[count_cols] = report[count_cols].astype(int)
print(report.to_string())
```

</details>

```text
missing_before  missing_after  missing_final  missing_final_%  values_recovered
Pregnancies                          0             25             25              3.3                43
glucose_level (mg/dL)               15             39             39              5.1                66
Blood Pressure                      17             63             63              8.2                65
SKIN_THICKNESS                       0            231            228             29.7                 0
Insulin (mu U/ml)                   47            416            410             53.4                 0
BMI                                  0             31             30              3.9                84
Diabetes_Pedigree_Func               0              0              0              0.0               119
Age                                  0              2              2              0.3                 0
outcome                              0              0              0              0.0               326
TOTAL                               79            807            797             11.5               703
```

<details>
<summary>Show Python · cell 12</summary>

```python
# Stop here if any cleaning rule was not applied
assert set(cleaned[TARGET].unique()) == {0, 1}
assert (cleaned[ZERO_MEANS_MISSING].min() > 0).all()
assert cleaned["Age"].dropna().between(0, 120).all()
assert not cleaned["SKIN_THICKNESS"].eq(99).any()
assert not cleaned.duplicated().any()
assert len(FEATURES) == 8

# Save to a new file, then read it back to confirm nothing changed
cleaned.to_csv(OUTPUT_FILE, index=False)
pd.testing.assert_frame_equal(pd.read_csv(OUTPUT_FILE), cleaned)

print(f"All checks passed. Saved {cleaned.shape[0]} rows and {cleaned.shape[1]} columns to {OUTPUT_FILE}")
cleaned.describe().T.round(2)
```

</details>

```text
All checks passed. Saved 768 rows and 9 columns to cleaned_data.csv
```

```text
count    mean     std    min    25%     50%     75%  \
Pregnancies             743.0    3.85    3.37   0.00   1.00    3.00    6.00   
glucose_level (mg/dL)   729.0  121.52   30.40  44.00  99.00  117.00  140.00   
Blood Pressure          705.0   72.22   12.40  24.00  64.00   72.00   80.00   
SKIN_THICKNESS          540.0   29.02   10.05   7.00  22.00   29.00   36.00   
Insulin (mu U/ml)       358.0  158.32  120.44  14.00  76.50  126.00  193.75   
BMI                     738.0   32.41    6.95  18.20  27.40   32.25   36.60   
Diabetes_Pedigree_Func  768.0    0.47    0.33   0.08   0.24    0.37    0.63   
Age                     766.0   33.20   11.74  21.00  24.00   29.00   40.75   
outcome                 768.0    0.35    0.48   0.00   0.00    0.00    1.00   

                           max  
Pregnancies              17.00  
glucose_level (mg/dL)   199.00  
Blood Pressure          122.00  
SKIN_THICKNESS           63.00  
Insulin (mu U/ml)       846.00  
BMI                      67.10  
Diabetes_Pedigree_Func    2.42  
Age                      81.00  
outcome                   1.00
```

## Part 2: Exploratory data analysis

Missing values are left out of each plot, so every panel shows how many values it is based on.

<details>
<summary>Show Python · cell 14</summary>

```python
PLOTS_DIR.mkdir(exist_ok=True)

# Readable axis labels (the column names in the data stay unchanged)
AXIS_LABELS = {
    "Pregnancies": "Pregnancies (count)",
    "glucose_level (mg/dL)": "Glucose (mg/dL)",
    "Blood Pressure": "Blood pressure (mmHg)",
    "SKIN_THICKNESS": "Skin thickness (mm)",
    "Insulin (mu U/ml)": "Insulin (mu U/ml)",
    "BMI": "BMI (kg/m\u00b2)",
    "Diabetes_Pedigree_Func": "Diabetes pedigree function",
    "Age": "Age (years)",
}

# Same two colour-blind-safe colours for the classes in every plot
CLASS_ORDER = ["Negative", "Positive"]
CLASS_COLOURS = {"Negative": "#257de0", "Positive": "#f47230"}

# A copy for plotting, with the target as readable text
plot_df = cleaned.copy()
plot_df["Outcome"] = plot_df[TARGET].map({0: "Negative", 1: "Positive"})

sns.set_theme(style="ticks", rc={
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e7e7e7",
    "axes.edgecolor": "#c2c2c2", "axes.axisbelow": True,
})


def save_plot(fig, filename):
    """Save a figure to the plots folder at 300 DPI, then display it."""
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    print(f"Saved {path}")
```

</details>

### Plot 1: Class balance

<details>
<summary>Show Python · cell 16</summary>

```python
counts = plot_df["Outcome"].value_counts().reindex(CLASS_ORDER)

fig, ax = plt.subplots(figsize=(6, 4.5))
bars = ax.bar(counts.index, counts.values, width=0.55,
              color=[CLASS_COLOURS[name] for name in counts.index])

# Write the count and percentage above each bar
ax.bar_label(bars, labels=[f"{n} ({n / counts.sum():.1%})" for n in counts], padding=4)

ax.set(title=f"Class balance of outcome (n = {counts.sum()})",
       xlabel="Diabetes outcome", ylabel="Number of patients")
ax.margins(y=0.12)
ax.grid(False)   # the bars are labelled directly, so gridlines are not needed
save_plot(fig, "1_class_balance.png")
```

</details>

![Class balance](plots/Claude_plot_1.png)

```text
Saved plots/1_class_balance.png
```

**Interpretation:** There are 500 negative patients (65.1%) and 268 positive patients (34.9%), so the classes are moderately imbalanced. A model that always predicts "negative" would already be 65.1% accurate, so use stratified splits and report recall, F1 and ROC-AUC as well as accuracy.

### Plot 2: Feature distributions by outcome

<details>
<summary>Show Python · cell 19</summary>

```python
fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))

for ax, col in zip(axes.flat, FEATURES):
    # Pregnancies is a count, so it gets one bar per whole number
    bins = {"discrete": True} if col == "Pregnancies" else {"bins": 25}
    # common_norm=False scales each class separately, so that their shapes can
    # be compared even though there are more negative than positive patients
    sns.histplot(data=plot_df, x=col, hue="Outcome", hue_order=CLASS_ORDER,
                 palette=CLASS_COLOURS, kde=True, stat="density", common_norm=False,
                 alpha=0.35, edgecolor="white", linewidth=0.5, legend=False, ax=ax, **bins)
    ax.set(title=f"n = {plot_df[col].notna().sum()}", xlabel=AXIS_LABELS[col], ylabel="Density")

# One shared legend for all eight panels
handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOURS[name]) for name in CLASS_ORDER]
fig.legend(handles, CLASS_ORDER, title="Outcome", loc="upper right", ncol=2, frameon=False)
fig.suptitle("Feature distributions by outcome", fontsize=16)
fig.tight_layout(rect=(0, 0, 1, 0.97))
save_plot(fig, "2_feature_distributions.png")
```

</details>

![Feature distributions](plots/Claude_plot_2.png)

```text
Saved plots/2_feature_distributions.png
```

**Interpretation:** Glucose separates the classes most clearly, with positive patients shifted towards higher values, while BMI and age show smaller shifts and blood pressure overlaps almost completely. Insulin, pedigree and age are right-skewed, and the insulin panel is based on only 358 of 768 patients.

### Plot 3: Correlation matrix

<details>
<summary>Show Python · cell 22</summary>

```python
# Pearson correlation. Each pair uses every row where both values are present.
corr = cleaned[FEATURES + [TARGET]].corr()
corr = corr.rename(index=AXIS_LABELS, columns=AXIS_LABELS)
corr = corr.rename(index={TARGET: "Outcome (0/1)"}, columns={TARGET: "Outcome (0/1)"})

# The matrix is symmetrical, so hide the repeated upper half
upper_half = np.triu(np.ones_like(corr, dtype=bool), k=1)

# Blue = negative, grey = none, red = positive
colours = sns.blend_palette(["#257de0", "#efefef", "#ec4647"], as_cmap=True)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, mask=upper_half, cmap=colours, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"color": "#191919"},
            square=True, linewidths=1.5, linecolor="white",
            cbar_kws={"label": "Pearson correlation", "shrink": 0.8}, ax=ax)
ax.grid(False)
ax.tick_params(length=0)
ax.set_title("Correlation between features and outcome", fontsize=14, pad=12)
plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
save_plot(fig, "3_correlation_heatmap.png")
```

</details>

![Correlation matrix](plots/Claude_plot_3.png)

```text
Saved plots/3_correlation_heatmap.png
```

**Interpretation:** Glucose has the strongest correlation with outcome (0.50), followed by BMI (0.32) and insulin (0.31). Some features overlap in what they measure, mainly skin thickness with BMI (0.67), insulin with glucose (0.56) and age with pregnancies (0.53), so a tree model may split importance between them.

### Plot 4: Boxplots by outcome

<details>
<summary>Show Python · cell 25</summary>

```python
fig, axes = plt.subplots(2, 4, figsize=(18, 9))

for ax, col in zip(axes.flat, FEATURES):
    sns.boxplot(data=plot_df, x="Outcome", y=col, order=CLASS_ORDER,
                hue="Outcome", hue_order=CLASS_ORDER, palette=CLASS_COLOURS,
                width=0.5, saturation=1, fliersize=3, linewidth=1.2, legend=False, ax=ax)
    ax.set(title=f"n = {plot_df[col].notna().sum()}", xlabel="", ylabel=AXIS_LABELS[col])
    if col == "Pregnancies":
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))   # whole numbers only

fig.suptitle("Feature values by outcome", fontsize=16)
fig.supxlabel("Diabetes outcome", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.98))
save_plot(fig, "4_boxplots_by_outcome.png")

# The medians drawn as the centre lines above
plot_df.groupby("Outcome")[FEATURES].median().round(2).T
```

</details>

![Boxplots](plots/Claude_plot_4.png)

```text
Saved plots/4_boxplots_by_outcome.png
```

```text
Outcome                 Negative  Positive
Pregnancies                 2.00      4.00
glucose_level (mg/dL)     107.00    140.50
Blood Pressure             70.00     74.00
SKIN_THICKNESS             27.00     32.00
Insulin (mu U/ml)         105.00    175.00
BMI                        30.10     34.30
Diabetes_Pedigree_Func      0.34      0.45
Age                        27.00     36.00
```

**Interpretation:** Positive patients have a higher median for all eight features, and the clearest gap is in glucose (140.5 against 107), where the two boxes barely overlap. The remaining outliers, such as insulin up to 846, are unusual but possible, so they were kept, and tree-based models are not very sensitive to them.

## Baseline results

<details>
<summary>Show Python · cell 27</summary>

```python
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# Relative paths, so the notebook runs the same way in Colab and Jupyter
INPUT_FILE = Path("cleaned_data.csv")
OUTPUT_FILE = Path("baseline_results.csv")

TARGET = "outcome"
TEST_SIZES = {"70/30": 0.30, "80/20": 0.20}
SEEDS = [42, 43, 44, 45, 46]

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Upload {INPUT_FILE} to this folder, then run this cell again.")

print(f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}")
```

</details>

```text
scikit-learn 1.9.1, xgboost 3.4.1
```

<details>
<summary>Show Python · cell 28</summary>

```python
data = pd.read_csv(INPUT_FILE)
X = data.drop(columns=TARGET)
y = data[TARGET]

print(f"{X.shape[0]} patients, {X.shape[1]} features, {X.isna().sum().sum()} missing values")
print(f"Positive class: {y.sum()} of {len(y)} ({y.mean():.1%})")
```

</details>

```text
768 patients, 8 features, 797 missing values
Positive class: 268 of 768 (34.9%)
```

<details>
<summary>Show Python · cell 29</summary>

```python
def build_pipelines(y_train, seed):
    """Return both models, each inside the same imputing pipeline."""
    # XGBoost: weight positives by negatives / positives, from training labels only
    negatives = np.sum(y_train == 0)
    positives = np.sum(y_train == 1)

    models = {
        "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=seed),
        "XGBoost": XGBClassifier(scale_pos_weight=negatives / positives, random_state=seed),
    }
    return {
        name: Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])
        for name, model in models.items()
    }


def get_scores(pipeline, X_part, y_true):
    """Score a fitted pipeline on one part of the data (training or test)."""
    y_pred = pipeline.predict(X_part)
    y_prob = pipeline.predict_proba(X_part)[:, 1]   # probability of the positive class
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision (positive)": precision_score(y_true, y_pred),
        "Recall (positive)": recall_score(y_true, y_pred),
        "F1 (positive)": f1_score(y_true, y_pred),
        "Macro F1": f1_score(y_true, y_pred, average="macro"),
        "ROC-AUC": roc_auc_score(y_true, y_prob),   # uses probabilities, not labels
    }
```

</details>

<details>
<summary>Show Python · cell 30</summary>

```python
rows = []

for split_name, test_size in TEST_SIZES.items():
    for seed in SEEDS:
        # stratify=y keeps the 65/35 class ratio in both parts
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed)

        for model_name, pipeline in build_pipelines(y_train, seed).items():
            pipeline.fit(X_train, y_train)
            train_scores = get_scores(pipeline, X_train, y_train)
            test_scores = get_scores(pipeline, X_test, y_test)

            for metric in test_scores:
                rows.append({"split": split_name, "model": model_name, "seed": seed,
                             "metric": metric, "train": train_scores[metric],
                             "test": test_scores[metric]})

    # Stratifying gives the same class counts for every seed, so print them once
    print(f"{split_name}: train {len(y_train)} ({y_train.mean():.1%} positive), "
          f"test {len(y_test)} ({y_test.mean():.1%} positive), "
          f"scale_pos_weight = {np.sum(y_train == 0) / np.sum(y_train == 1):.3f}")

results = pd.DataFrame(rows)
print(f"\nFits completed: {len(results) // results['metric'].nunique()}")
```

</details>

```text
70/30: train 537 (34.8% positive), test 231 (35.1% positive), scale_pos_weight = 1.872
80/20: train 614 (34.9% positive), test 154 (35.1% positive), scale_pos_weight = 1.869

Fits completed: 20
```

<details>
<summary>Show Python · cell 31</summary>

```python
# sort=False keeps the splits, models and metrics in the order defined above
summary = results.groupby(["split", "model", "metric"], sort=False)[["train", "test"]].agg(["mean", "std"])
summary.columns = ["_".join(col) for col in summary.columns]   # e.g. train_mean, test_std
summary["gap"] = summary["train_mean"] - summary["test_mean"]
summary = summary.round(4)

summary.reset_index().to_csv(OUTPUT_FILE, index=False)

print(summary.to_string(float_format="{:.3f}".format))
print(f"\nSaved {len(summary)} rows to {OUTPUT_FILE}")
```

</details>

```text
train_mean  train_std  test_mean  test_std   gap
split model         metric                                                                
70/30 Random Forest Accuracy                   1.000      0.001      0.756     0.028 0.244
                    Balanced Accuracy          1.000      0.001      0.741     0.034 0.259
                    Precision (positive)       0.999      0.002      0.640     0.034 0.359
                    Recall (positive)          1.000      0.000      0.691     0.059 0.309
                    F1 (positive)              1.000      0.001      0.664     0.043 0.335
                    Macro F1                   1.000      0.001      0.736     0.031 0.263
                    ROC-AUC                    1.000      0.000      0.826     0.017 0.174
      XGBoost       Accuracy                   1.000      0.000      0.739     0.018 0.262
                    Balanced Accuracy          1.000      0.000      0.712     0.027 0.288
                    Precision (positive)       1.000      0.000      0.628     0.025 0.372
                    Recall (positive)          1.000      0.000      0.622     0.062 0.378
                    F1 (positive)              1.000      0.000      0.624     0.039 0.376
                    Macro F1                   1.000      0.000      0.712     0.024 0.288
                    ROC-AUC                    1.000      0.000      0.796     0.022 0.204
80/20 Random Forest Accuracy                   0.999      0.001      0.751     0.013 0.249
                    Balanced Accuracy          1.000      0.001      0.733     0.016 0.267
                    Precision (positive)       0.998      0.003      0.637     0.021 0.361
                    Recall (positive)          1.000      0.000      0.674     0.041 0.326
                    F1 (positive)              0.999      0.001      0.654     0.022 0.345
                    Macro F1                   0.999      0.001      0.730     0.015 0.270
                    ROC-AUC                    1.000      0.000      0.834     0.023 0.166
      XGBoost       Accuracy                   1.000      0.000      0.744     0.030 0.256
                    Balanced Accuracy          1.000      0.000      0.715     0.029 0.285
                    Precision (positive)       1.000      0.000      0.644     0.057 0.356
                    Recall (positive)          1.000      0.000      0.619     0.059 0.382
                    F1 (positive)              1.000      0.000      0.629     0.040 0.371
                    Macro F1                   1.000      0.000      0.717     0.030 0.283
                    ROC-AUC                    1.000      0.000      0.800     0.037 0.200

Saved 28 rows to baseline_results.csv
```

## Hyperparameter tuning

<details>
<summary>Show Python · cell 32</summary>

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

print(f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}")

# Stop early if the session is still using different versions
if (sklearn.__version__, xgboost.__version__) != ("1.9.1", "3.4.1"):
    raise RuntimeError("Wrong versions loaded. Restart the session and run from the top.")
```

</details>

```text
scikit-learn 1.9.1, xgboost 3.4.1
```

<details>
<summary>Show Python · cell 33</summary>

```python
# Relative paths, so the notebook runs the same way in Colab and Jupyter
INPUT_FILE = Path("cleaned_data.csv")
OUTPUT_FILE = Path("tuned_results.csv")
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

TARGET = "outcome"
SEED = 42
TEST_SIZES = {"70/30": 0.30, "80/20": 0.20}
MODEL_NAMES = ["Random Forest", "XGBoost"]

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Upload {INPUT_FILE} to this folder, then run this cell again.")

data = pd.read_csv(INPUT_FILE)
X = data.drop(columns=TARGET)
y = data[TARGET]
print(f"{X.shape[0]} patients, {X.shape[1]} features, {y.mean():.1%} positive")
```

</details>

```text
768 patients, 8 features, 34.9% positive
```

<details>
<summary>Show Python · cell 34</summary>

```python
def get_scores(y_true, y_pred, y_prob):
    """Return all seven metrics for one set of predictions."""
    return {
        "F1 (positive)": f1_score(y_true, y_pred),   # primary metric
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision (positive)": precision_score(y_true, y_pred),
        "Recall (positive)": recall_score(y_true, y_pred),
        "Macro F1": f1_score(y_true, y_pred, average="macro"),
        "ROC-AUC": roc_auc_score(y_true, y_prob),    # uses probabilities, not labels
    }
```

</details>

<details>
<summary>Show Python · cell 35</summary>

```python
def build_pipeline(model_name, scale_pos_weight):
    """Return a default model inside the shared imputing pipeline."""
    # n_jobs=1 because the search below already runs fits in parallel
    if model_name == "Random Forest":
        model = RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1)
    else:
        model = XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=SEED, n_jobs=1)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


SEARCH_SPACE = {
    "Random Forest": {
        "model__n_estimators": [100, 200, 300, 400],
        "model__max_depth": [3, 4, 5, 6, 8, 10],          # shallower trees
        "model__min_samples_leaf": [2, 4, 6, 10, 15, 20],  # more patients in each leaf
        "model__max_features": ["sqrt", 0.5, 0.75],        # features tried at each split
    },
    "XGBoost": {
        "model__n_estimators": [50, 100, 200, 300, 400],
        "model__max_depth": [2, 3, 4, 5],                  # shallower trees
        "model__min_child_weight": [1, 3, 5, 10],          # more evidence in each leaf
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],   # smaller steps
        "model__subsample": [0.6, 0.8, 1.0],               # share of patients per tree
        "model__colsample_bytree": [0.6, 0.8, 1.0],        # share of features per tree
        "model__reg_lambda": [1, 5, 10, 20],               # penalty on large leaf values
    },
}

# The same five folds are used for every candidate and for both models
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
```

</details>

<details>
<summary>Show Python · cell 36</summary>

```python
runs = {}    # everything needed later, stored by (split, model)
rows = []    # one row per split, model and metric

for split, test_size in TEST_SIZES.items():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=SEED)

    # Class weight for XGBoost, from the training labels only
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)

    for name in MODEL_NAMES:
        default = build_pipeline(name, scale_pos_weight).fit(X_train, y_train)

        search = RandomizedSearchCV(
            build_pipeline(name, scale_pos_weight), SEARCH_SPACE[name],
            n_iter=25, scoring="f1", cv=CV, n_jobs=-1, random_state=SEED)
        search.fit(X_train, y_train)
        tuned = search.best_estimator_

        # Score the default and tuned versions on the same patients
        scores = {}
        for version, pipeline in {"default": default, "tuned": tuned}.items():
            for part, X_part, y_part in [("train", X_train, y_train), ("test", X_test, y_test)]:
                y_pred = pipeline.predict(X_part)
                y_prob = pipeline.predict_proba(X_part)[:, 1]
                scores[f"{version}_{part}"] = get_scores(y_part, y_pred, y_prob)

        # The last predictions made were the tuned model on the test set
        runs[split, name] = {
            "search": search, "tuned": tuned, "y_pred": y_pred, "y_prob": y_prob,
            "X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
        }
        for metric in scores["tuned_test"]:
            rows.append({"split": split, "model": name, "metric": metric,
                         **{column: values[metric] for column, values in scores.items()}})

        print(f"{split} {name}: tuned (best cross-validated F1 = {search.best_score_:.3f})")
```

</details>

```text
70/30 Random Forest: tuned (best cross-validated F1 = 0.670)
70/30 XGBoost: tuned (best cross-validated F1 = 0.677)
80/20 Random Forest: tuned (best cross-validated F1 = 0.700)
80/20 XGBoost: tuned (best cross-validated F1 = 0.708)
```

<details>
<summary>Show Python · cell 37</summary>

```python
comparison = pd.DataFrame(rows)
comparison["test_change"] = comparison["tuned_test"] - comparison["default_test"]
comparison["default_gap"] = comparison["default_train"] - comparison["default_test"]
comparison["tuned_gap"] = comparison["tuned_train"] - comparison["tuned_test"]
comparison = comparison.round(4)
comparison.to_csv(OUTPUT_FILE, index=False)

print(comparison.set_index(["split", "model", "metric"]).to_string(float_format="{:.3f}".format))
print(f"\nSaved {len(comparison)} rows to {OUTPUT_FILE}")
```

</details>

```text
default_train  default_test  tuned_train  tuned_test  test_change  default_gap  tuned_gap
split model         metric                                                                                                         
70/30 Random Forest F1 (positive)                 1.000         0.626        0.781       0.689        0.064        0.374      0.091
                    Accuracy                      1.000         0.736        0.831       0.762        0.026        0.264      0.069
                    Balanced Accuracy             1.000         0.712        0.839       0.760        0.048        0.288      0.079
                    Precision (positive)          1.000         0.622        0.711       0.635        0.013        0.378      0.075
                    Recall (positive)             1.000         0.630        0.866       0.753        0.123        0.370      0.113
                    Macro F1                      1.000         0.711        0.821       0.748        0.037        0.289      0.073
                    ROC-AUC                       1.000         0.820        0.940       0.831        0.011        0.180      0.109
      XGBoost       F1 (positive)                 1.000         0.633        0.797       0.632       -0.001        0.367      0.165
                    Accuracy                      1.000         0.749        0.849       0.723       -0.026        0.251      0.126
                    Balanced Accuracy             1.000         0.719        0.849       0.713       -0.006        0.281      0.137
                    Precision (positive)          1.000         0.649        0.750       0.591       -0.058        0.351      0.159
                    Recall (positive)             1.000         0.617        0.850       0.679        0.062        0.383      0.171
                    Macro F1                      1.000         0.721        0.839       0.705       -0.016        0.279      0.134
                    ROC-AUC                       1.000         0.796        0.934       0.815        0.019        0.204      0.119
80/20 Random Forest F1 (positive)                 1.000         0.661        0.767       0.667        0.006        0.339      0.101
                    Accuracy                      1.000         0.740        0.819       0.727       -0.013        0.260      0.092
                    Balanced Accuracy             1.000         0.736        0.828       0.739        0.003        0.264      0.089
                    Precision (positive)          1.000         0.609        0.696       0.583       -0.026        0.391      0.113
                    Recall (positive)             1.000         0.722        0.855       0.778        0.056        0.278      0.077
                    Macro F1                      1.000         0.725        0.810       0.718       -0.007        0.275      0.092
                    ROC-AUC                       1.000         0.804        0.921       0.807        0.002        0.196      0.115
      XGBoost       F1 (positive)                 1.000         0.606        0.753       0.650        0.045        0.395      0.102
                    Accuracy                      1.000         0.721        0.813       0.721        0.000        0.279      0.092
                    Balanced Accuracy             1.000         0.696        0.814       0.725        0.030        0.304      0.088
                    Precision (positive)          1.000         0.600        0.697       0.580       -0.020        0.400      0.117
                    Recall (positive)             1.000         0.611        0.818       0.741        0.130        0.389      0.077
                    Macro F1                      1.000         0.695        0.801       0.709        0.014        0.305      0.092
                    ROC-AUC                       1.000         0.793        0.893       0.805        0.012        0.207      0.087

Saved 28 rows to tuned_results.csv
```

<details>
<summary>Show Python · cell 38</summary>

```python
for (split, name), run in runs.items():
    search = run["search"]
    fold_std = search.cv_results_["std_test_score"][search.best_index_]
    print(f"{split} {name}: cross-validated F1 = {search.best_score_:.3f} (std {fold_std:.3f} across folds)")
    for parameter, value in search.best_params_.items():
        print(f"    {parameter.replace('model__', '')} = {value}")
```

</details>

```text
70/30 Random Forest: cross-validated F1 = 0.670 (std 0.051 across folds)
    n_estimators = 400
    min_samples_leaf = 6
    max_features = 0.75
    max_depth = 6
70/30 XGBoost: cross-validated F1 = 0.677 (std 0.039 across folds)
    subsample = 0.6
    reg_lambda = 20
    n_estimators = 200
    min_child_weight = 1
    max_depth = 4
    learning_rate = 0.05
    colsample_bytree = 0.6
80/20 Random Forest: cross-validated F1 = 0.700 (std 0.016 across folds)
    n_estimators = 300
    min_samples_leaf = 6
    max_features = sqrt
    max_depth = 5
80/20 XGBoost: cross-validated F1 = 0.708 (std 0.022 across folds)
    subsample = 0.6
    reg_lambda = 1
    n_estimators = 50
    min_child_weight = 10
    max_depth = 4
    learning_rate = 0.05
    colsample_bytree = 0.8
```

<details>
<summary>Show Python · cell 39</summary>

```python
cv_f1 = pd.Series({key: run["search"].best_score_ for key, run in runs.items()})
cv_f1 = cv_f1.unstack()[MODEL_NAMES]      # rows = splits, columns = models
print(cv_f1.round(3).to_string(), "\n")

BEST_SPLIT = cv_f1.mean(axis=1).idxmax()   # highest average over both models
best_runs = {name: runs[BEST_SPLIT, name] for name in MODEL_NAMES}

# Both models share the same training and test patients within a split
X_train, y_train, X_test, y_test = (
    best_runs["XGBoost"][key] for key in ["X_train", "y_train", "X_test", "y_test"])
print(f"Split used below: {BEST_SPLIT}")
```

</details>

```text
Random Forest  XGBoost
70/30           0.67    0.677
80/20           0.70    0.708 

Split used below: 80/20
```

<details>
<summary>Show Python · cell 40</summary>

```python
# One colour per model, different from the outcome colours in the EDA plots
MODEL_COLOURS = {"Random Forest": "#6a4ce2", "XGBoost": "#008a17"}
TRAIN_COLOUR = "#8a8a8a"

SHORT_NAMES = {
    "Pregnancies": "Pregnancies", "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "Blood pressure", "SKIN_THICKNESS": "Skin thickness",
    "Insulin (mu U/ml)": "Insulin", "BMI": "BMI",
    "Diabetes_Pedigree_Func": "Diabetes pedigree", "Age": "Age",
}

sns.set_theme(style="ticks", rc={
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.edgecolor": "#c2c2c2", "grid.color": "#e7e7e7",
})


def save_plot(fig, filename):
    """Save a figure to the plots folder at 300 DPI, then display it."""
    path = PLOTS_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    print(f"Saved {path}")
```

</details>

## Model evaluation

<details>
<summary>Show Python · cell 41</summary>

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

for ax, name in zip(axes, MODEL_NAMES):
    matrix = confusion_matrix(y_test, best_runs[name]["y_pred"])
    row_share = matrix / matrix.sum(axis=1, keepdims=True)   # share of each actual class

    # Label each cell with its meaning, count and share of the actual class
    meanings = [["True negative", "False positive"], ["False negative", "True positive"]]
    labels = [[f"{meanings[i][j]}\n{matrix[i, j]} ({row_share[i, j]:.0%})" for j in range(2)]
              for i in range(2)]

    sns.heatmap(row_share, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                square=True, linewidths=2, linecolor="white", annot_kws={"fontsize": 12},
                xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"], ax=ax)
    ax.tick_params(length=0)
    ax.set(title=f"Tuned {name}", xlabel="Predicted outcome", ylabel="Actual outcome")

fig.suptitle(f"Confusion matrices on the test set ({BEST_SPLIT} split, n = {len(y_test)})", fontsize=14)
fig.tight_layout()
save_plot(fig, "5_confusion_matrices.png")
```

</details>

### Confusion matrices

![Confusion matrices](plots/Claude_plot_5.png)

```text
Saved plots/5_confusion_matrices.png
```

<details>
<summary>Show Python · cell 42</summary>

```python
fig, ax = plt.subplots(figsize=(6.5, 6))

for name, line_style in zip(MODEL_NAMES, ["-", "--"]):
    y_prob = best_runs[name]["y_prob"]
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, y_prob)
    ax.plot(false_positive_rate, true_positive_rate, line_style, linewidth=2,
            color=MODEL_COLOURS[name],
            label=f"Tuned {name} (AUC = {roc_auc_score(y_test, y_prob):.3f})")

ax.plot([0, 1], [0, 1], ":", color=TRAIN_COLOUR, label="Random guessing (AUC = 0.500)")
ax.set(title=f"ROC curves on the test set ({BEST_SPLIT} split, n = {len(y_test)})",
       xlabel="False positive rate", ylabel="True positive rate (recall)",
       xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), aspect="equal")
ax.grid(True)
ax.legend(loc="lower right", framealpha=1, edgecolor="white")
save_plot(fig, "6_roc_curves.png")
```

</details>

### ROC curves

![ROC curves](plots/Claude_plot_6.png)

```text
Saved plots/6_roc_curves.png
```

<details>
<summary>Show Python · cell 43</summary>

```python
MAX_TREES = 500


def probabilities_by_tree_count(pipeline, X_part):
    """Return predicted probabilities using the first 1, 2, 3, ... trees (one row each)."""
    model = pipeline["model"]
    X_imputed = pipeline["imputer"].transform(X_part)
    if isinstance(model, RandomForestClassifier):
        # A forest averages its trees, so a running average gives every smaller forest
        per_tree = np.array([tree.predict_proba(X_imputed)[:, 1] for tree in model.estimators_])
        return per_tree.cumsum(axis=0) / np.arange(1, len(per_tree) + 1)[:, None]
    # XGBoost can predict using only its first k boosting rounds
    return np.array([model.predict_proba(X_imputed, iteration_range=(0, k))[:, 1]
                     for k in range(1, model.n_estimators + 1)])


def learning_curve_f1(tuned_pipeline):
    """Return training and validation F1 by number of trees (rows = folds)."""
    curves = {"train": [], "validation": []}
    for fit_rows, validation_rows in CV.split(X_train, y_train):
        # Same tuned settings, but with enough trees to see past the chosen number
        pipeline = clone(tuned_pipeline).set_params(model__n_estimators=MAX_TREES)
        pipeline.fit(X_train.iloc[fit_rows], y_train.iloc[fit_rows])
        for part, part_rows in [("train", fit_rows), ("validation", validation_rows)]:
            probabilities = probabilities_by_tree_count(pipeline, X_train.iloc[part_rows])
            curves[part].append([f1_score(y_train.iloc[part_rows], row > 0.5, zero_division=0)
                                 for row in probabilities])
    return {part: np.array(values) for part, values in curves.items()}


curves = {name: learning_curve_f1(best_runs[name]["tuned"]) for name in MODEL_NAMES}
```

</details>

<details>
<summary>Show Python · cell 44</summary>

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
tree_counts = np.arange(1, MAX_TREES + 1)
x_labels = {"Random Forest": "Number of trees (n_estimators)",
            "XGBoost": "Boosting rounds (n_estimators)"}

for ax, name in zip(axes, MODEL_NAMES):
    for part, colour, label in [("train", TRAIN_COLOUR, "Training folds"),
                                ("validation", MODEL_COLOURS[name], "Validation fold")]:
        mean, std = curves[name][part].mean(axis=0), curves[name][part].std(axis=0)
        ax.plot(tree_counts, mean, color=colour, linewidth=2, label=f"{label} (mean of 5)")
        ax.fill_between(tree_counts, mean - std, mean + std, color=colour, alpha=0.15, linewidth=0)

    chosen = best_runs[name]["tuned"]["model"].n_estimators
    ax.axvline(chosen, color="#191919", linestyle=":", label=f"Tuned value ({chosen})")
    ax.set(title=f"Tuned {name}", xlabel=x_labels[name], ylabel="F1 (positive class)",
           xlim=(0, MAX_TREES), ylim=(0.4, 1.0))
    ax.tick_params(labelleft=True)
    ax.grid(True, axis="y")
    # Put the legend on the side away from the dotted line
    ax.legend(loc="lower left" if chosen > MAX_TREES / 2 else "lower right",
              framealpha=1, edgecolor="white")

fig.suptitle(f"Learning curves from the training data only ({BEST_SPLIT} split, "
             "shading = 1 standard deviation)", fontsize=14)
fig.tight_layout()
save_plot(fig, "7_learning_curves.png")

for name in MODEL_NAMES:
    validation = curves[name]["validation"].mean(axis=0)
    training = curves[name]["train"].mean(axis=0)
    shown = [10, 50, 100, 200, 300, 400, 500]
    print(f"\n{name} mean F1 by number of trees")
    print(pd.DataFrame({"training": [training[k - 1] for k in shown],
                        "validation": [validation[k - 1] for k in shown]},
                       index=shown).round(3).T.to_string())
```

</details>

### Learning curves

![Learning curves](plots/Claude_plot_7.png)

```text
Saved plots/7_learning_curves.png

Random Forest mean F1 by number of trees
              10     50     100    200    300    400    500
training    0.761  0.775  0.774  0.780  0.778  0.777  0.778
validation  0.694  0.698  0.699  0.693  0.700  0.697  0.693

XGBoost mean F1 by number of trees
             10     50     100   200    300    400    500
training    0.72  0.750  0.761  0.79  0.811  0.829  0.840
validation  0.70  0.708  0.692  0.68  0.667  0.657  0.659
```

<details>
<summary>Show Python · cell 45</summary>

```python
N_REPEATS = 50

built_in, permuted, permuted_std = {}, {}, {}
for name in MODEL_NAMES:
    pipeline = best_runs[name]["tuned"]
    built_in[name] = pd.Series(pipeline["model"].feature_importances_, index=X.columns)
    # The whole pipeline is passed in, so shuffled values are imputed in the usual way
    result = permutation_importance(pipeline, X_test, y_test, scoring="f1",
                                    n_repeats=N_REPEATS, random_state=SEED, n_jobs=-1)
    permuted[name] = pd.Series(result.importances_mean, index=X.columns)
    permuted_std[name] = pd.Series(result.importances_std, index=X.columns)

# One feature order for all four panels, so that rows can be compared across them
order = pd.DataFrame(built_in).mean(axis=1).sort_values().index
labels = [SHORT_NAMES[feature] for feature in order]

fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), sharex="col")
for row, name in enumerate(MODEL_NAMES):
    axes[row, 0].barh(labels, built_in[name][order], color=MODEL_COLOURS[name], height=0.65)
    axes[row, 0].set(title=f"Tuned {name}: built-in importance")
    axes[row, 1].barh(labels, permuted[name][order], xerr=permuted_std[name][order],
                      color=MODEL_COLOURS[name], height=0.65,
                      error_kw={"ecolor": "#666666", "elinewidth": 1, "capsize": 3})
    axes[row, 1].set(title=f"Tuned {name}: permutation importance")
    axes[row, 1].axvline(0, color="#666666", linewidth=1)

axes[1, 0].set_xlabel("Share of total importance (training data)")
axes[1, 1].set_xlabel(f"Fall in test F1 when shuffled (mean and std of {N_REPEATS} shuffles)")
for ax in axes.flat:
    ax.grid(True, axis="x")
    ax.tick_params(labelbottom=True)
fig.suptitle(f"Feature importance ({BEST_SPLIT} split)", fontsize=14)
fig.tight_layout()
save_plot(fig, "8_feature_importance.png")


def joint_permutation_drop(pipeline, columns):
    """Average fall in test F1 when several columns are shuffled together."""
    rng = np.random.default_rng(SEED)
    base = f1_score(y_test, pipeline.predict(X_test))
    drops = []
    for _ in range(N_REPEATS):
        shuffled = X_test.copy()
        new_order = rng.permutation(len(X_test))
        shuffled[columns] = X_test[columns].to_numpy()[new_order]   # rows stay paired
        drops.append(base - f1_score(y_test, pipeline.predict(shuffled)))
    return np.mean(drops)


pair = ["BMI", "SKIN_THICKNESS"]
print("\nFall in test F1 when shuffled")
print(pd.DataFrame({name: {
    "BMI alone": permuted[name]["BMI"],
    "Skin thickness alone": permuted[name]["SKIN_THICKNESS"],
    "BMI and skin thickness together": joint_permutation_drop(best_runs[name]["tuned"], pair),
} for name in MODEL_NAMES}).round(3).to_string())
```

</details>

### Feature importance

![Feature importance](plots/Claude_plot_8.png)

```text
Saved plots/8_feature_importance.png

Fall in test F1 when shuffled
                                 Random Forest  XGBoost
BMI alone                                0.047    0.057
Skin thickness alone                    -0.006   -0.006
BMI and skin thickness together          0.049    0.052
```

## Prediction errors

<details>
<summary>Show Python · cell 46</summary>

```python
N_EACH = 3
probability_columns = [f"{name} probability" for name in MODEL_NAMES]

# True = the model got this test patient wrong
wrong = pd.DataFrame({name: best_runs[name]["y_pred"] != y_test for name in MODEL_NAMES})
both_wrong = wrong.all(axis=1)

# Test patients' original values (before imputing) and both predicted probabilities
cases = X_test.rename(columns=SHORT_NAMES)
for name, column in zip(MODEL_NAMES, probability_columns):
    cases[column] = best_runs[name]["y_prob"]
average_probability = cases[probability_columns].mean(axis=1)

# Most confident shared errors: lowest for missed positives, highest for false alarms
false_negatives = average_probability[both_wrong & (y_test == 1)].nsmallest(N_EACH).index
false_positives = average_probability[both_wrong & (y_test == 0)].nlargest(N_EACH).index

# Typical training patients of each class, for comparison
typical = X_train.rename(columns=SHORT_NAMES).groupby(y_train).median()
typical.index = ["Typical negative", "Typical positive"]

table = pd.concat([
    cases.loc[false_negatives].rename(index=lambda row: f"FN row {row}"),
    cases.loc[false_positives].rename(index=lambda row: f"FP row {row}"),
    typical,
])
table = table.map(lambda value: "missing" if pd.isna(value) else f"{value:.3g}")
table.loc[typical.index, probability_columns] = "-"   # medians have no prediction

for name in MODEL_NAMES:
    print(f"{name}: {(wrong[name] & (y_test == 1)).sum()} false negatives, "
          f"{(wrong[name] & (y_test == 0)).sum()} false positives")
print(f"Wrong in both: {(both_wrong & (y_test == 1)).sum()} false negatives, "
      f"{(both_wrong & (y_test == 0)).sum()} false positives, out of {len(y_test)} test patients\n")
print(table.T.to_string())
print("\nFN = false negative, FP = false positive. "
      "Rows are numbered from 0, as in cleaned_data.csv when loaded by pandas.")
```

</details>

```text
Random Forest: 12 false negatives, 30 false positives
XGBoost: 14 false negatives, 29 false positives
Wrong in both: 12 false negatives, 27 false positives, out of 154 test patients

                          FN row 6 FN row 276 FN row 419 FP row 247 FP row 335 FP row 212 Typical negative Typical positive
Pregnancies                      3          7          3          0          0          7                2                4
Glucose                         78        106    missing        165        165        179              108              141
Blood pressure                  50         60         64         90         76         95               70             75.5
Skin thickness                  32         24         29         33         43         31               27               33
Insulin                         88    missing        115        680        255    missing              100              175
BMI                             31       26.5       26.4       52.3       47.9       34.2             30.1             34.5
Diabetes pedigree            0.248      0.296      0.219      0.427      0.259      0.164            0.342            0.461
Age                             26         29         28         23         26         60               27               36
Random Forest probability    0.123      0.198      0.174      0.826      0.835      0.836                -                -
XGBoost probability          0.119      0.107      0.132      0.857      0.836      0.834                -                -

FN = false negative, FP = false positive. Rows are numbered from 0, as in cleaned_data.csv when loaded by pandas.
```

<details>
<summary>Show Python · cell 47</summary>

```python
# How often were similar patients in the training data actually positive?
glucose, bmi, age = X_train["glucose_level (mg/dL)"], X_train["BMI"], X_train["Age"]
profiles = {
    "Low risk (glucose <= 106, BMI <= 31, age < 30)": (glucose <= 106) & (bmi <= 31) & (age < 30),
    "High risk (glucose >= 165)": glucose >= 165,
}
for label, matches in profiles.items():
    print(f"{label}: {y_train[matches].sum()} of {matches.sum()} positive ({y_train[matches].mean():.0%})")

print(f"Training median used when glucose is missing: {glucose.median():.0f}")
```

</details>

```text
Low risk (glucose <= 106, BMI <= 31, age < 30): 0 of 73 positive (0%)
High risk (glucose >= 165): 55 of 62 positive (89%)
Training median used when glucose is missing: 117
```
