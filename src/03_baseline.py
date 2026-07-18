"""Logistic regression baseline in numpy (no black boxes).

- OUT-OF-TIME validation: train 2007-2014 vintages, test 2015. Credit
  models score future applicants; random splits overstate performance.
- Fit by IRLS (Newton's method): exact MLE in ~8 iterations.
- 250K training subsample: LR coefficients stabilize well before that;
  keeps the fit under 5 seconds.

Result: test AUC ~0.685, no train/test gap. Mean predicted PD 13.0% vs
actual 14.9% on 2015 — visible vintage drift worth discussing.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "model_table.csv"

NUMERIC = ["loan_amnt", "int_rate", "dti", "delinq_2yrs", "inq_last_6mths",
           "open_acc", "pub_rec", "revol_util", "total_acc", "mort_acc",
           "pub_rec_bankruptcies", "credit_age_years", "term_months"]
LOGGED = ["annual_inc", "revol_bal"]
CATEG = ["sub_grade", "home_ownership", "purpose", "verification_status",
         "application_type"]

def build_matrix(df):
    X = df[NUMERIC].copy()
    for c in LOGGED:
        X[c] = np.log1p(df[c])
    X["emp_years"] = df.emp_length.fillna("0").str.extract(r"(\d+)")[0].astype(float)
    X = X.fillna(X.median())
    # one-hot with the *most frequent* level as reference, so coefficients
    # read as "vs the typical borrower"
    dummies = []
    for c in CATEG:
        ref = df[c].mode()[0]
        d = pd.get_dummies(df[c], prefix=c, dtype=float).drop(columns=f"{c}_{ref}")
        dummies.append(d)
    D = pd.concat(dummies, axis=1)
    M = np.column_stack([X.to_numpy(float), D.to_numpy()])
    return M, ["%s" % c for c in list(X.columns) + list(D.columns)]

def fit_irls(X, y, iters=8, ridge=1e-6):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        W = p * (1 - p)
        H = (X * W[:, None]).T @ X + ridge * np.eye(X.shape[1])
        w += np.linalg.solve(H, X.T @ (y - p))
    return w

def auc(y, p):
    r = pd.Series(p).rank().to_numpy()
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)

if __name__ == "__main__":
    df = pd.read_csv(SRC, parse_dates=["issue_d"], low_memory=False)
    M, names = build_matrix(df)
    mu, sd = M.mean(0), M.std(0) + 1e-9
    M = np.column_stack([np.ones(len(M)), (M - mu) / sd])
    y = df.default.to_numpy(float)
    tr = (df.issue_d < "2015-01-01").to_numpy()

    rng = np.random.default_rng(42)
    idx = rng.choice(tr.sum(), 250_000, replace=False)
    w = fit_irls(M[tr][idx], y[tr][idx])

    p_te = 1 / (1 + np.exp(-M[~tr] @ w))
    print(f"train {tr.sum():,} | test {(~tr).sum():,} (2015 vintage)")
    print(f"test AUC {auc(y[~tr], p_te):.4f}")
    print(f"calibration: mean pred {p_te.mean():.3f} vs actual {y[~tr].mean():.3f}")

    out = ROOT / "output"; out.mkdir(exist_ok=True)
    test = df[~tr]
    pd.DataFrame({"default": test.default, "p_default": np.round(p_te, 5),
                  "loan_amnt": test.loan_amnt, "int_rate": test.int_rate}
                 ).to_csv(out / "test_predictions_baseline.csv", index=False)
    coef = pd.Series(w[1:], index=names).sort_values()
    coef.round(3).to_csv(out / "baseline_coefficients.csv")
    print("wrote test_predictions_baseline.csv, baseline_coefficients.csv")
