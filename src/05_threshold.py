"""From probabilities to a lending decision: expected-loss vs approval rate.

Economics calibrated from realized outcomes in the raw loan book
(2015 vintage, 36-month completed loans):
    fully paid  -> +14.2% of principal (interest collected)
    charged off -> -37.5% of principal (loss after recoveries)

For each cutoff t: approve loans with predicted PD < t, then score the
approved book with *actual* outcomes. This turns AUC into dollars — the
form a lending desk actually consumes.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GAIN, LOSS = 0.142, -0.375
ROOT = Path(__file__).resolve().parents[1]
pred_file = sys.argv[1] if len(sys.argv) > 1 else "test_predictions_baseline.csv"
df = pd.read_csv(ROOT / "output" / pred_file)

rows = []
for t in np.arange(0.04, 0.60, 0.01):
    a = df[df.p_default < t]
    if len(a) < 100:
        continue
    ret = np.where(a.default == 1, LOSS, GAIN) * a.loan_amnt
    rows.append({"threshold": t,
                 "approval_rate": len(a) / len(df),
                 "default_rate_approved": a.default.mean(),
                 "profit_per_dollar": ret.sum() / a.loan_amnt.sum(),
                 "total_profit_M": ret.sum() / 1e6})
res = pd.DataFrame(rows)
res.to_csv(ROOT / "output" / "threshold_analysis.csv", index=False)

everyone = np.where(df.default == 1, LOSS, GAIN) * df.loan_amnt
best = res.loc[res.total_profit_M.idxmax()]
print(f"approve-everyone: ${everyone.sum()/1e6:.1f}M "
      f"({everyone.sum()/df.loan_amnt.sum()*100:.1f} cents/$)")
print(f"best cutoff PD<{best.threshold:.2f}: ${best.total_profit_M:.1f}M "
      f"({100*best.profit_per_dollar:.1f} cents/$, "
      f"approves {best.approval_rate:.0%}, default rate {best.default_rate_approved:.1%})")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
ax.plot(100 * res.approval_rate, res.total_profit_M, lw=1.8, color="#2266aa")
ax.axhline(everyone.sum() / 1e6, ls="--", color="#888", lw=1,
           label="approve everyone")
ax.scatter([100 * best.approval_rate], [best.total_profit_M], color="#cc5500", zorder=5)
ax.set_xlabel("approval rate (%)"); ax.set_ylabel("portfolio profit ($M)")
ax.set_title("Profit vs approval rate"); ax.legend()
ax = axes[1]
ax.plot(res.threshold, 100 * res.default_rate_approved, lw=1.8, color="#2266aa")
ax.set_xlabel("PD cutoff"); ax.set_ylabel("default rate in approved book (%)")
ax.set_title("Credit quality of the approved book")
plt.tight_layout()
plt.savefig(ROOT / "output" / "02_threshold.png", dpi=110)
print("wrote 02_threshold.png, threshold_analysis.csv")
