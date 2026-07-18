"""EDA: where does default risk live in the loan book?"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/tmp/model_table.csv")
if not SRC.exists():
    SRC = ROOT / "data" / "model_table.csv"
df = pd.read_csv(SRC, parse_dates=["issue_d"], low_memory=False)
OUT = ROOT / "output"; OUT.mkdir(exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(13, 8))

ax = axes[0, 0]
g = df.groupby("sub_grade").default.mean()
ax.bar(g.index, 100 * g.values, color="#2266aa")
ax.set_title("Default rate by sub-grade"); ax.set_ylabel("%")
ax.tick_params(axis="x", labelsize=7)

ax = axes[0, 1]
bins = pd.cut(df.dti.clip(0, 40), np.arange(0, 42, 2))
g = df.groupby(bins, observed=True).default.mean()
ax.plot([b.mid for b in g.index], 100 * g.values, marker="o", ms=3, color="#2266aa")
ax.set_title("Default rate vs debt-to-income"); ax.set_xlabel("DTI"); ax.set_ylabel("%")

ax = axes[1, 0]
g = df.groupby("purpose").default.agg(["mean", "count"])
g = g[g["count"] > 2000].sort_values("mean")
ax.barh(g.index, 100 * g["mean"], color="#2266aa")
ax.set_title("Default rate by purpose (n>2k)"); ax.set_xlabel("%")
ax.tick_params(axis="y", labelsize=8)

ax = axes[1, 1]
for t, c in [(36, "#2266aa"), (60, "#cc5500")]:
    sub = df[df.term_months == t]
    g = sub.groupby(sub.issue_d.dt.to_period("Q")).default.mean()
    ax.plot(g.index.to_timestamp(), 100 * g.values, lw=1.4, color=c, label=f"{t}-month")
ax.legend(); ax.set_title("Default rate by vintage quarter"); ax.set_ylabel("%")

plt.suptitle("LendingClub completed loans — where default risk lives", y=0.99)
plt.tight_layout()
plt.savefig(OUT / "01_eda.png", dpi=110)
print("saved output/01_eda.png")
print("\nint_rate by grade (sanity: pricing tracks risk):")
print(df.groupby("grade").int_rate.mean().round(1).to_string())
