# Predicting band gap from atomic descriptors with machine learning

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.3+-f89939)
![pandas](https://img.shields.io/badge/pandas-2.0+-150458)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey)](LICENSE)

A machine learning pipeline that predicts a material's electronic band gap
from composition-derived descriptors, on a synthetic dataset.

## What this demonstrates

- Materials informatics workflow: physical descriptors → ML model →
  property prediction (same structure as pipelines
  built on the Materials Project / AFLOW / OQMD databases)
- Comparison of Linear Regression and Random Forest, with an explanation
  of the difference
- Feature importance analysis that relates the model output to bonding physics
- Fixed random seeds, so results are reproducible

## A note on the data

Real materials property databases (Materials Project, AFLOW) need an
internet connection, and the Materials Project also needs an API key. To keep this project fully reproducible
offline, the dataset is **synthetic but physically motivated**: band gap is
generated from atomic descriptors using real solid-state trends (e.g., band
gap increasing with electronegativity difference / bond ionicity, per
Pauling's and Phillips' models of semiconductor bonding), plus Gaussian
noise (σ = 0.25 eV).

The modeling code is written to be a drop-in replacement: swap
`generate_synthetic_materials_data()` for a Materials Project API query and
the rest of the pipeline (train/test split, model comparison, feature
importance) runs unchanged on real data.

## Results

| Model | MAE (eV) | R² |
|---|---|---|
| Linear Regression | 0.232 | 0.985 |
| Random Forest | 0.285 | 0.976 |

Linear Regression has the lower error (MAE 0.232 against 0.285 eV on an
80-sample test split) because the synthetic band gap is generated as a
linear function of these descriptors plus Gaussian noise. For a linear
target, the simpler model is the better choice.

![Materials ML results](plots/materials_ml_results.png)

*Left: predicted vs. actual band gap (Random Forest). Right: feature
importance, where electronegativity difference and ionic character dominate the
prediction, consistent with known semiconductor bonding physics.*

## How to run

```bash
pip install -r requirements.txt
python src/materials_bandgap_prediction.py
```

## Project structure

```
├── src/materials_bandgap_prediction.py
├── data/synthetic_materials_dataset.csv
├── plots/
├── results_summary.txt
├── requirements.txt
└── LICENSE
```

## Possible extensions

- Replace synthetic data with a real Materials Project API query
  (free API key at materialsproject.org)
- Add crystal structure descriptors (space group, coordination polyhedra)
- Try gradient boosting (XGBoost/LightGBM) and compare
- Use SHAP values instead of built-in feature importance for more rigorous interpretation

## Key technologies

Python, scikit-learn (train/test split, Linear Regression, Random Forest,
feature importances), pandas and NumPy (descriptor generation and the
synthetic dataset), Matplotlib (the results figure).

## About

Part of a portfolio of data science projects by a condensed matter physicist.
