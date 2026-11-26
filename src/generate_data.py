"""Generate a SYNTHETIC loan-applicant dataset (20,000 users).

Real fintech data is confidential, so this stands in for it. The default
probability is driven by realistic factors (credit score, DTI, utilisation,
past delinquencies, ...) plus noise, so the model has a genuine signal to learn.
Swap this file out for a loader of your real CSV: only the column names matter.
"""
import numpy as np
import pandas as pd

def generate(n=20000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 66, n)
    income = np.round(rng.lognormal(mean=13.0, sigma=0.5, size=n), -2)          # annual, INR
    emp_years = np.clip(rng.normal((age - 21) * 0.5, 3), 0, 40).round(1)
    credit_score = np.clip(rng.normal(690, 70, n), 300, 900).round()
    loan_amount = np.round(income * rng.uniform(0.1, 1.2, n), -2)
    loan_term_m = rng.choice([12, 24, 36, 48, 60], n)
    monthly_debt = income / 12 * rng.beta(2, 6, n)
    emi = loan_amount / loan_term_m
    dti = (monthly_debt + emi) / (income / 12)                                   # debt-to-income
    utilization = np.clip(rng.beta(2, 3, n), 0, 1)                               # credit card use
    num_open_accounts = rng.poisson(4, n)
    past_delinq = rng.poisson(np.clip((750 - credit_score) / 150, 0.05, 3))
    home = rng.choice(["RENT", "MORTGAGE", "OWN"], n, p=[0.45, 0.35, 0.20])
    purpose = rng.choice(["debt_consolidation", "home", "education", "medical", "business", "personal"], n)

    z = (-1.2
         - 0.012 * (credit_score - 690)
         + 2.2 * (dti - 0.45)
         + 1.5 * (utilization - 0.4)
         + 0.45 * past_delinq
         - 0.03 * emp_years
         - 0.6 * (np.log(income) - 13.0)
         + 0.25 * (home == "RENT")
         + 0.2 * (purpose == "business")
         + rng.normal(0, 0.6, n))
    p_default = 1 / (1 + np.exp(-z))
    risky = (rng.random(n) < p_default).astype(int)

    df = pd.DataFrame(dict(age=age, annual_income=income, employment_years=emp_years,
        credit_score=credit_score, loan_amount=loan_amount, loan_term_months=loan_term_m,
        debt_to_income=dti.round(3), credit_utilization=utilization.round(3),
        num_open_accounts=num_open_accounts, past_delinquencies=past_delinq,
        home_ownership=home, loan_purpose=purpose, risky=risky))
    # real-world messiness: ~3% missing values in two columns
    for col in ["employment_years", "credit_utilization"]:
        df.loc[rng.random(n) < 0.03, col] = np.nan
    return df

if __name__ == "__main__":
    df = generate()
    df.to_csv("data/applicants.csv", index=False)
    print(df.shape, "| risky share:", round(df.risky.mean(), 3))
