"""Phase 1: turns the BioRED BioC JSON files into tables.
 
Reads the annotated relations and entities from train, dev, and test, counts
relations by entity-type pair, and builds "No_relation" pairs from entity
pairs in the same abstract that BioRED did not annotate. """
import json
from itertools import combinations
from pathlib import Path
 
import pandas as pd
 
SRC_DIR = Path("data/raw/biored/BioRED")
OUT_DIR = Path("data/processed")
SPLITS = ["Train", "Dev", "Test"]
RELATED_TYPES = {
    "GeneOrGeneProduct",
    "DiseaseOrPhenotypicFeature",
    "ChemicalEntity",
    "SequenceVariant",
}
 
 
def parse_split(split):
    docs = json.load(open(SRC_DIR / f"{split}.BioC.JSON"))["documents"]
    relations, entities = [], []
 
    for doc in docs:
        doc_id = doc["id"]
        text = " ".join(p["text"] for p in doc["passages"])
 
        first_mention = {}
        for passage in doc["passages"]:
            for ann in passage.get("annotations", []):
                loc = ann["locations"][0]
                info = {
                    "type": ann["infons"]["type"],
                    "text": ann["text"],
                    "start": loc["offset"],
                    "length": loc["length"],
                }
                for ident in ann["infons"]["identifier"].split(","):
                    first_mention.setdefault(ident, info)
 
        for ident, info in first_mention.items():
            entities.append({"split": split, "doc_id": doc_id, "identifier": ident, **info})
 
        for rel in doc.get("relations", []):
            infons = rel["infons"]
            id1, id2 = infons["entity1"], infons["entity2"]
            relations.append({
                "split": split,
                "doc_id": doc_id,
                "entity1": id1,
                "entity2": id2,
                "type1": first_mention[id1]["type"],
                "type2": first_mention[id2]["type"],
                "relation": infons["type"],
                "novel": infons["novel"],
                "text": text,
            })
 
    return relations, entities
 
 
def count_pair_types(relations):
    relations["pair_type"] = [
        "-".join(sorted([a, b])) for a, b in zip(relations["type1"], relations["type2"])
    ]
    return (
        relations.groupby(["pair_type", "relation", "split"])
        .size()
        .rename("count")
        .reset_index()
    )
 
 
def build_negatives(relations, entities):
    entities = entities[entities["type"].isin(RELATED_TYPES)]
    annotated = {
        frozenset((r.doc_id, r.entity1, r.entity2)) for r in relations.itertuples()
    }
 
    rows = []
    for (split, doc_id), group in entities.groupby(["split", "doc_id"]):
        for a, b in combinations(group.itertuples(), 2):
            if frozenset((doc_id, a.identifier, b.identifier)) in annotated:
                continue
            rows.append({
                "split": split,
                "doc_id": doc_id,
                "entity1": a.identifier,
                "entity2": b.identifier,
                "type1": a.type,
                "type2": b.type,
                "relation": "No_relation",
            })
    return pd.DataFrame(rows)
 
 
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
 
    all_relations, all_entities = [], []
    for split in SPLITS:
        relations, entities = parse_split(split)
        all_relations += relations
        all_entities += entities
 
    relations = pd.DataFrame(all_relations)
    entities = pd.DataFrame(all_entities)
 
    relations.to_csv(OUT_DIR / "biored_relations.csv", index=False)
    entities.to_csv(OUT_DIR / "biored_entities.csv", index=False)
    count_pair_types(relations.copy()).to_csv(OUT_DIR / "biored_pair_type_counts.csv", index=False)
    build_negatives(relations, entities).to_csv(OUT_DIR / "biored_negative_pairs.csv", index=False)
 
 
if __name__ == "__main__":
    main()
 