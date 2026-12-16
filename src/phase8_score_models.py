"""Phase 8: scores both systems on the colon candidates and draws the hand-check sheet.

Scores each system with precision, recall, and F1 on the positive pairs. The 95%
interval resamples whole abstracts, because pairs from one abstract are not
independent. McNemar's exact test compares the two systems on the pairs where
exactly one of them is right. Also writes 20 random disagreements, with the
abstract, for a hand check. Writes results/colon_scores.csv and
data/colon/colon_handcheck.csv. Run it on your own machine after phases 6 and 7."""
import math
from pathlib import Path

import numpy as np
import pandas as pd

PREDICTIONS = Path("data/colon/colon_predictions.csv")
SAMPLE = Path("data/colon/colon_sample.csv")
SCORES = Path("results/colon_scores.csv")
HANDCHECK = Path("data/colon/colon_handcheck.csv")
SEED = 6900
BOOTSTRAPS = 1000
CHECK_N = 20


def scores(df, col):
    tp = ((df[col] == 1) & (df.gold == 1)).sum()
    fp = ((df[col] == 1) & (df.gold == 0)).sum()
    fn = ((df[col] == 0) & (df.gold == 1)).sum()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-9)


def bootstrap_f1(df, col, rng):
    groups = [g for _, g in df.groupby("pmid")]
    draws = []
    for _ in range(BOOTSTRAPS):
        pick = rng.integers(0, len(groups), len(groups))
        draws.append(scores(pd.concat([groups[i] for i in pick]), col)[2])
    return np.percentile(draws, [2.5, 97.5])


def mcnemar_exact(df):
    bert_right = df.bert_pos == df.gold
    llm_right = df.llm_pos == df.gold
    b = int((bert_right & ~llm_right).sum())
    c = int((~bert_right & llm_right).sum())
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    Path("results").mkdir(exist_ok=True)
    df = pd.read_csv(PREDICTIONS, dtype={"pmid": str, "gene_entrez": str})
    abstracts = pd.read_csv(SAMPLE, dtype={"pmid": str})[["pmid", "abstract"]]
    df = df.merge(abstracts, on="pmid", how="left")

    rng = np.random.default_rng(SEED)
    rows = []
    for name, col in [("BERT", "bert_pos"), ("Sonnet", "llm_pos")]:
        precision, recall, f1 = scores(df, col)
        low, high = bootstrap_f1(df, col, rng)
        rows.append({"system": name, "precision": round(precision, 3), "recall": round(recall, 3),
                     "f1": round(f1, 3), "f1_95ci_low": round(low, 3), "f1_95ci_high": round(high, 3),
                     "mcnemar_p": round(mcnemar_exact(df), 4) if name == "Sonnet" else ""})
    pd.DataFrame(rows).to_csv(SCORES, index=False)

    disagree = df[df.bert_pos != df.llm_pos]
    check = disagree.sample(min(CHECK_N, len(disagree)), random_state=SEED)
    check = check[["pmid", "drug_text", "gene_symbol", "gold", "bert_label", "llm_label", "abstract"]].copy()
    check["right_system"] = ""
    check.to_csv(HANDCHECK, index=False)


if __name__ == "__main__":
    main()