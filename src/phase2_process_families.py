"""Phase 2: splits the BioRED pairs into train, dev, and test by gene family.

Genes are grouped by HGNC gene family, and each family goes to exactly one
split, so the test set contains gene families the model never saw in training.
A pair with genes from two different splits is dropped. A pair with no gene
(chemical-disease, chemical-chemical, and so on) goes to a split based on its
document. Reads data/processed/ from Phase 1 and the HGNC table at
data/raw/hgnc/hgnc_complete_set.txt. Writes data/processed/biored_split.csv."""
import random
from pathlib import Path

import pandas as pd

PROCESSED = Path("data/processed")
HGNC_PATH = Path("data/raw/hgnc/hgnc_complete_set.txt")
OUT_PATH = PROCESSED / "biored_split.csv"
SEED = 6900
GENE_TYPE = "GeneOrGeneProduct"


def assign_splits(keys, weights):
    rng = random.Random(SEED)
    keys = sorted(keys)
    rng.shuffle(keys)
    total = sum(weights[k] for k in keys)

    assigned, cumulative = {}, 0
    for key in keys:
        share = cumulative / total
        if share < 0.20:
            assigned[key] = "test"
        elif share < 0.30:
            assigned[key] = "dev"
        else:
            assigned[key] = "train"
        cumulative += weights[key]
    return assigned


def gene_family_map():
    hgnc = pd.read_csv(HGNC_PATH, sep="\t", dtype=str, usecols=["entrez_id", "gene_group"])
    hgnc = hgnc.dropna(subset=["entrez_id", "gene_group"])
    hgnc["family"] = hgnc["gene_group"].str.split("|").str[0]
    return dict(zip(hgnc["entrez_id"], hgnc["family"]))


def main():
    relations = pd.read_csv(PROCESSED / "biored_relations.csv")
    negatives = pd.read_csv(PROCESSED / "biored_negative_pairs.csv")
    pairs = pd.concat([relations, negatives], ignore_index=True)
    pairs = pairs.drop(columns=["text"], errors="ignore").rename(columns={"split": "original_split"})

    family_of = gene_family_map()

    def genes_in(row):
        return [
            ident
            for ident, typ in [(row.entity1, row.type1), (row.entity2, row.type2)]
            if typ == GENE_TYPE
        ]

    pairs["genes"] = [genes_in(row) for row in pairs.itertuples()]
    pairs["families"] = [
        [family_of.get(g, "gene:" + g) for g in genes] for genes in pairs["genes"]
    ]

    family_weights = {}
    for families in pairs["families"]:
        for fam in families:
            family_weights[fam] = family_weights.get(fam, 0) + 1
    family_split = assign_splits(family_weights.keys(), family_weights)

    no_gene = pairs[pairs["genes"].str.len() == 0]
    doc_weights = no_gene.groupby("doc_id").size().to_dict()
    doc_split = assign_splits(doc_weights.keys(), doc_weights)

    def split_for(row):
        if not row.genes:
            return doc_split[row.doc_id]
        splits = {family_split[f] for f in row.families}
        return splits.pop() if len(splits) == 1 else None

    pairs["split"] = [split_for(row) for row in pairs.itertuples()]
    pairs = pairs.dropna(subset=["split"])
    pairs.drop(columns=["genes", "families"]).to_csv(OUT_PATH, index=False)


if __name__ == "__main__":
    main()