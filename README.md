# Diabetes classification with Random Forest and XGBoost

University of Hertfordshire · MSc Data Science · MLNN 2026A

## View the results

The previews display saved results and figures. Expand any Python cell to inspect the implementation.

| Implementation | Read on GitHub | Run in Jupyter |
| --- | --- | --- |
| ChatGPT | [View results](previews/ChatGPT_Preview.md) | [MLNN_ChatGPT.ipynb](MLNN_ChatGPT.ipynb) |
| Claude | [View results](previews/Claude_Preview.md) | [MLNN_Claude.ipynb](MLNN_Claude.ipynb) |

## Study design

After removing eight duplicates, the dataset contains 768 records and eight predictors. Both notebooks compare stratified 70/30 and 80/20 splits across five baseline seeds. They tune both classifiers using five-fold cross-validation on training data at seed 42, with positive-class F1 as the selection metric.

## Reproduce the analysis

1. Download the repository and extract the files. Keep `MLNN_assignment_data_2026A.xlsx` beside both notebooks.
2. Use a Python 3.12 environment with Jupyter. Install dependencies with `python -m pip install -r requirements.txt`.
3. Open one notebook and run its cells in order. If installation changes packages already loaded in the kernel, restart it before continuing.
4. Save a separate copy of the outputs before running the second notebook. Both write `cleaned_data.csv`, `baseline_results.csv`, `tuned_results.csv` and figures in `plots/`.

The images under `previews/plots/` are copies of the saved notebook outputs used for browsing on GitHub.
