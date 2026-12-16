"""Makes the two report figures from the numbers in the report.

Figure 1: positive F1 on the colon cancer candidates, with 95% intervals. Three bars:
BERT, Sonnet with the first (any-relation) prompt, and Sonnet with the direct-target prompt.
Figure 2: dev positive F1 for the three BERT seeds at each epoch, with the zero-shot
Sonnet dev score as a reference line.

Numbers are copied from the run logs in results/ and data/colon/. Writes PNG files to
report/figures/. Run from the project folder: python src/make_figures.py"""
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path("report/figures")

# Colon cancer candidates (313 pairs, 20 gold positives). Intervals resample abstracts.
COLON = [
    ("BERT\n(any relation)", 0.187, 0.090, 0.286),
    ("Sonnet\n(any relation)", 0.291, 0.158, 0.449),
    ("Sonnet\n(direct target)", 0.811, 0.615, 0.939),
]

# BiomedBERT dev positive F1 by epoch, three seeds (results/phase3_dev_log.csv).
DEV_BERT = {
    "Seed 1": [0.465, 0.505, 0.521],
    "Seed 2": [0.478, 0.526, 0.552],
    "Seed 3": [0.454, 0.517, 0.561],
}
SONNET_DEV = 0.404  # zero-shot, any relation, full dev split (3,062 pairs)


def figure_colon():
    names = [c[0] for c in COLON]
    f1 = [c[1] for c in COLON]
    low = [c[1] - c[2] for c in COLON]
    high = [c[3] - c[1] for c in COLON]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, f1, yerr=[low, high], capsize=6, color=["#8c8c8c", "#6aa6d6", "#1f5f99"])
    for bar, (_, value, _, upper) in zip(bars, COLON):
        ax.text(bar.get_x() + bar.get_width() / 2, upper + 0.03, f"{value:.3f}", ha="center")
    ax.set_ylabel("Positive F1")
    ax.set_ylim(0, 1)
    ax.set_title("Colon cancer candidates: F1 with 95% intervals (20 positives)")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_colon_f1.png", dpi=200)
    plt.close(fig)


def figure_dev():
    epochs = [1, 2, 3]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for seed, scores in DEV_BERT.items():
        ax.plot(epochs, scores, marker="o", label=seed)
    ax.axhline(SONNET_DEV, color="black", linestyle="--", label="Sonnet, zero-shot (0.404)")
    ax.set_xticks(epochs)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Positive F1 (dev)")
    ax.set_ylim(0.3, 0.7)
    ax.set_title("BiomedBERT dev F1 by epoch, and zero-shot Sonnet")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig2_dev_f1.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    figure_colon()
    figure_dev()


if __name__ == "__main__":
    main()