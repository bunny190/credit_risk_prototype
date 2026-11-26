# Credit Risk Classifier – Prototype

Classifies loan applicants as **SAFE** or **RISKY** from their financial history.
Uses a synthetic 20,000-applicant dataset (replace `data/applicants.csv` with real data, keep the column names).

## Run
    ./run_all.sh            # install, generate data, train, demo
    python src/predict.py --csv data/applicants.csv    # batch scoring

## Pipeline
1. `src/generate_data.py` – synthetic data (12 features + `risky` label, ~3% missing values)
2. `src/train.py` – impute + scale + one-hot encode, compare Logistic Regression / Random Forest / Gradient Boosting
   with 5-fold CV ROC-AUC, pick the best, tune the decision threshold for F1, evaluate on a held-out 20% test set
3. `src/predict.py` – load saved model and score one applicant or a CSV

Outputs: `models/credit_model.joblib`, `reports/evaluation.png`, `reports/metrics.json`.

## Caveats
Data is synthetic, so metrics show the pipeline works, not real-world performance.
Real credit models also need fairness/bias audits, calibration, and monitoring for drift.
