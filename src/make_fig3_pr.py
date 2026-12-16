# Precision-recall plot for the three colon cancer systems, with F1 contour lines.
import numpy as np
import matplotlib.pyplot as plt

systems = [
    ("BiomedBERT (any relation)", 0.108, 0.700, 0.187),
    ("Sonnet, Prompt 1 (any relation)", 0.175, 0.850, 0.291),
    ("Sonnet, Prompt 2 (direct target)", 0.882, 0.750, 0.811),
]

fig, ax = plt.subplots(figsize=(7.5, 6))

# F1 = 2PR / (P + R)  ->  R = F*P / (2P - F), drawn only where R is in [0, 1]
p = np.linspace(0.01, 1.0, 400)
for f in [0.2, 0.4, 0.6, 0.8]:
    denom = 2 * p - f
    r = np.where(denom > 0, f * p / np.where(denom > 0, denom, 1), np.nan)
    r = np.where((r >= 0) & (r <= 1), r, np.nan)
    ax.plot(p, r, color="0.8", linewidth=1, zorder=1)
    idx = np.nanargmin(np.abs(r - 0.97)) if np.any(~np.isnan(r)) else None
    ax.text(0.99, f * 0.99 / (2 * 0.99 - f) + 0.01, f"F1 = {f:.1f}", fontsize=9, color="0.5",
            ha="right", va="bottom")

colors = ["#9AA5B1", "#1F6F78", "#14213D"]
for (name, prec, rec, f1), c in zip(systems, colors):
    ax.scatter(prec, rec, s=160, color=c, zorder=3, edgecolor="white", linewidth=1.2)
    left = prec > 0.5
    ax.annotate(f"{name}\nP {prec:.3f}, R {rec:.3f}, F1 {f1:.3f}",
                (prec, rec), xytext=(-14, -8) if left else (10, -4),
                textcoords="offset points", fontsize=9, va="top",
                ha="right" if left else "left")

ax.set_xlim(0, 1.0)
ax.set_ylim(0, 1.05)
ax.set_xlabel("Precision (fraction of flagged pairs that are correct)")
ax.set_ylabel("Recall (fraction of gold positives found)")
ax.set_title("Colon cancer candidates: precision vs. recall", fontsize=11)
ax.grid(alpha=0.2)
fig.text(0.01, 0.01,
         "20 gold positives among 313 candidate pairs from 77 abstracts. Grey curves are equal-F1 lines.",
         fontsize=8, color="0.35")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("report/figures/fig3_precision_recall.png", dpi=200)
print("saved report/figures/fig3_precision_recall.png")