# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecommunications customer is likely to leave (churn). The project demonstrates data understanding, exploratory analysis, preprocessing, model comparison, threshold-aware evaluation, and actionable retention insights.

## Business problem

Customer acquisition is often more expensive than retention. A churn-risk model can help a business prioritize customers for timely, relevant retention outreach. The model is a decision-support tool—not an automated reason to deny service or treat customers unfairly.

## Dataset

This project uses the IBM Telco Customer Churn sample dataset. The training script downloads the public CSV from IBM's sample-data repository on first run:

- Source: [IBM Telco Customer Churn](https://github.com/IBM/ telco-customer-churn-on-icp4d) (see the direct CSV URL in `src/data.py`)
- Target: `Churn` (Yes/No)
- Each row represents a customer and columns describe services, account tenure, billing, and customer attributes.

The dataset is used for educational purposes. Review the source repository's terms before reuse in commercial settings.

## Project structure

```
customer-churn-prediction/
├── data/                  # Downloaded dataset (git-ignored)
├── notebooks/
│   └── customer_churn_analysis.ipynb
├── reports/figures/       # Generated plots
├── src/
│   ├── data.py            # Download and load data
│   ├── preprocessing.py   # Train/test split and preprocessing
│   └── train.py           # Model training and evaluation
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Train and compare models:

```bash
python -m src.train
```

4. Explore the complete analysis in `notebooks/customer_churn_analysis.ipynb`.

The first run downloads the CSV into `data/`. An internet connection is required for this step.

## Methods

- Data quality checks and exploratory data analysis
- Median imputation for numeric features and most-frequent imputation for categorical features
- One-hot encoding for categorical variables and standardization for numeric variables
- Stratified train/test split
- Logistic Regression and Random Forest baselines
- Evaluation with confusion matrix, precision, recall, F1-score, ROC-AUC, and average precision
- Permutation feature importance for model interpretation

## Evaluation notes

Churn is typically a minority class, so accuracy alone can be misleading. Compare precision and recall, inspect the confusion matrix, and choose an operating threshold based on the business cost of missed churners versus unnecessary outreach. The script reports standard metrics at a 0.50 threshold; it does not claim a production-ready optimum.

## Reproducibility

- Random seed: `42`
- Model pipeline includes preprocessing to avoid train/test leakage.
- Generated model and figures are saved locally under `models/` and `reports/figures/` (these outputs are not committed by default).

## Limitations and responsible use

The dataset is historical and synthetic/sample-oriented; performance on it does not establish performance for a real company. Customer behavior and data distributions change over time. Validate on representative, recent data, monitor drift, assess subgroup performance and fairness, and involve domain experts before using predictions operationally. Avoid using sensitive or proxy attributes without a documented lawful basis and impact assessment.

## License

Code in this repository is provided under the MIT License. The dataset remains subject to its original source terms.
