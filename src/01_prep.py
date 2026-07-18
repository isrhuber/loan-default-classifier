"""Build the modeling table: labelable loans, origination-time features only.

Label: Charged Off = 1, Fully Paid = 0 (completed loans only).
Censoring control: keep vintages whose full term has elapsed by the data's
end (2018-12): 36-month loans issued <= 2015-12, 60-month <= 2013-12.

Feature policy: ONLY fields known at origination (application + credit
bureau pull). Anything observed during the loan's life is leakage.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path("/tmp/loan.csv") if Path("/tmp/loan.csv").exists() else ROOT.parent / "lending_project_data" / "loan.csv"
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)

# origination-time features (application + bureau) — the allowlist approach:
# safer to justify every inclusion than to prune exclusions
FEATURES = [
    "loan_amnt", "term", "int_rate", "grade", "sub_grade", "emp_length",
    "home_ownership", "annual_inc", "verification_status", "purpose",
    "addr_state", "dti", "delinq_2yrs", "earliest_cr_line", "inq_last_6mths",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "mort_acc", "pub_rec_bankruptcies", "application_type",
]
META = ["issue_d", "loan_status"]

parts = []
for chunk in pd.read_csv(RAW, usecols=FEATURES + META, chunksize=400_000,
                         low_memory=False):
    m = chunk.loan_status.isin(["Fully Paid", "Charged Off"])
    parts.append(chunk.loc[m])
df = pd.concat(parts, ignore_index=True)

df["issue_d"] = pd.to_datetime(df.issue_d, format="%b-%Y")
df["term_months"] = df.term.str.extract(r"(\d+)").astype(int)
cutoff = {36: "2015-12-01", 60: "2013-12-01"}
keep = pd.Series(False, index=df.index)
for t, c in cutoff.items():
    keep |= (df.term_months == t) & (df.issue_d <= c)
df = df[keep].copy()

df["default"] = (df.loan_status == "Charged Off").astype(int)
df["credit_age_years"] = (
    (df.issue_d - pd.to_datetime(df.earliest_cr_line, format="%b-%Y")).dt.days / 365.25
)
df = df.drop(columns=["loan_status", "term", "earliest_cr_line"])

df.to_csv(OUT / "model_table.csv", index=False)
print(f"modeling table: {len(df):,} loans | default rate {df.default.mean():.1%}")
print(df.groupby(df.issue_d.dt.year).default.agg(["count", "mean"]).round(3))
