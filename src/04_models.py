"""Gradient boosting vs the baseline (run locally: needs scikit-learn).

Uses sklearn's HistGradientBoostingClassifier — handles NaNs natively,
fast on 673K rows. Same out-of-time split as 03 so numbers are comparable.
Expected: AUC ~0.70-0.71 vs baseline 0.685 — boosting finds interactions
(e.g. DTI x income x purpose) that a linear model can't.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "model_table.csv", parse_dates=["issue_d"],
                 low_memory=False)

NUMERIC = ["loan_amnt", "int_rate", "dti", "delinq_2yrs", "inq_last_6mths",
           "open_acc", "pub_rec", "revol_util", "total_acc", "mort_acc",
           "pub_rec_bankruptcies", "credit_age_years", "term_months"]
CATEG = ["sub_grade", "home_ownership", "purpose", "verification_status",
         "application_type"]

X = df[NUMERIC].copy()
X["annual_inc"] = np.log1p(df.annual_inc)
X["revol_bal"] = np.log1p(df.revol_bal)
X["emp_years"] = df.emp_length.fillna("0").str.extract(r"(\d+)")[0].astype(float)
enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
Xc = pd.DataFrame(enc.fit_transform(df[CATEG].astype(str)), columns=CATEG)
X = pd.concat([X.reset_index(drop=True), Xc], axis=1)
y = df.default.to_numpy()
tr = (df.issue_d < "2015-01-01").to_numpy()

model = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.08, max_depth=None, max_leaf_nodes=31,
    categorical_features=[X.columns.get_loc(c) for c in CATEG],
    early_stopping=True, random_state=42)
model.fit(X[tr], y[tr])
p = model.predict_proba(X[~tr])[:, 1]
print(f"GBM test AUC (2015 out-of-time): {roc_auc_score(y[~tr], p):.4f}")
print(f"calibration: mean pred {p.mean():.3f} vs actual {y[~tr].mean():.3f}")

out = ROOT / "output"
pd.DataFrame({"default": y[~tr], "p_default": np.round(p, 5),
              "loan_amnt": df[~tr].loan_amnt, "int_rate": df[~tr].int_rate}
             ).to_csv(out / "test_predictions_gbm.csv", index=False)
print("wrote test_predictions_gbm.csv — rerun 05_threshold.py against it")
