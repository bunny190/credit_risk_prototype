"""Score a single applicant (demo) or a CSV file.

  python src/predict.py --demo
  python src/predict.py --csv data/applicants.csv --out reports/scored.csv
"""
import argparse, joblib, pandas as pd

def load(): return joblib.load("models/credit_model.joblib")

def score(df, art):
    p = art["pipeline"].predict_proba(df[art["features"]])[:, 1]
    out = df.copy()
    out["risk_probability"] = p.round(3)
    out["decision"] = ["RISKY - review/decline" if v >= art["threshold"] else "SAFE - approve" for v in p]
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--out", default="reports/scored.csv"); ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(); art = load()
    if a.csv:
        d = pd.read_csv(a.csv).drop(columns=["risky"], errors="ignore")
        r = score(d, art); r.to_csv(a.out, index=False); print(r.decision.value_counts()); print("saved", a.out)
    else:
        demo = pd.DataFrame([
            dict(age=35, annual_income=1_200_000, employment_years=9, credit_score=780, loan_amount=300_000,
                 loan_term_months=36, debt_to_income=0.22, credit_utilization=0.15, num_open_accounts=4,
                 past_delinquencies=0, home_ownership="OWN", loan_purpose="home"),
            dict(age=24, annual_income=350_000, employment_years=1, credit_score=560, loan_amount=380_000,
                 loan_term_months=12, debt_to_income=0.85, credit_utilization=0.92, num_open_accounts=7,
                 past_delinquencies=3, home_ownership="RENT", loan_purpose="business")])
        print(score(demo, art)[["credit_score", "debt_to_income", "past_delinquencies", "risk_probability", "decision"]].to_string())
