"""Phase 6: builds the colon cancer answer key and the candidate pairs.

First, asks ChEMBL for drugs approved for a colon or colorectal indication (max
phase 4), gets each drug's names and mechanism targets, and maps each target to a
human gene ID with the HGNC table.

Then, asks PubTator3 for the drug and gene mentions in each sampled abstract,
pairs every approved colon drug with every gene mentioned in the same abstract,
and labels a pair 1 when ChEMBL lists that gene as a target of that drug.

Writes data/colon/colon_candidates.csv. Needs internet access to ebi.ac.uk and
ncbi.nlm.nih.gov. Run it on your own machine, not in the sandbox."""
import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
PUBTATOR = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson"
SAMPLE = Path("data/colon/colon_sample.csv")
HGNC = Path("data/raw/hgnc/hgnc_complete_set.txt")
OUT = Path("data/colon/colon_candidates.csv")
SAME_DRUG = {"CHEMBL3989514": "CHEMBL481"}  # CPT-11 is irinotecan

COLON_DRUGS = [
    "fluorouracil", "capecitabine", "oxaliplatin", "irinotecan", "trifluridine",
    "bevacizumab", "cetuximab", "panitumumab", "ramucirumab", "aflibercept",
    "regorafenib", "fruquintinib", "encorafenib", "nivolumab", "pembrolizumab", "ipilimumab",
]


def get_json(url):
    time.sleep(0.3)
    with urllib.request.urlopen(url) as resp:
        return json.loads(resp.read())


def approved_drugs():
    ids = set()
    for name in COLON_DRUGS:
        page = get_json(f"{CHEMBL}/molecule.json?pref_name__icontains={name}&limit=100")
        ids |= {SAME_DRUG.get(m["molecule_chembl_id"], m["molecule_chembl_id"]) for m in page["molecules"]}
    return ids


ALIASES = {
    "fluorouracil": ["5-fu", "5-fluorouracil"],
    "capecitabine": ["5'dfur", "xeloda"],
    "trifluridine": ["tas-102", "tipiracil"],
}


def drug_names(chembl_id):
    mol = get_json(f"{CHEMBL}/molecule/{chembl_id}.json")
    pref = (mol.get("pref_name") or "").lower()
    names = {pref}
    names |= {s["molecule_synonym"].lower() for s in mol.get("molecule_synonyms", [])}
    for key, extra in ALIASES.items():
        if key in pref:
            names |= set(extra)
    return {n for n in names if n}


def target_accessions(chembl_id):
    mechs = get_json(f"{CHEMBL}/mechanism.json?molecule_chembl_id={chembl_id}&limit=1000")["mechanisms"]
    accessions = set()
    for m in mechs:
        if not m["target_chembl_id"]:
            continue
        target = get_json(f"{CHEMBL}/target/{m['target_chembl_id']}.json")
        accessions |= {c["accession"] for c in target.get("target_components", []) if c.get("accession")}
    return accessions


def load_hgnc():
    hgnc = pd.read_csv(HGNC, sep="\t", dtype=str).dropna(subset=["entrez_id"])
    uniprot_to_entrez, entrez_to_symbol = {}, {}
    for row in hgnc.itertuples():
        entrez_to_symbol[row.entrez_id] = row.symbol
        if isinstance(row.uniprot_ids, str):
            for u in row.uniprot_ids.split("|"):
                uniprot_to_entrez[u] = row.entrez_id
    return uniprot_to_entrez, entrez_to_symbol


def pubtator_mentions(pmids):
    mentions = []
    for start in range(0, len(pmids), 100):
        batch = pmids[start:start + 100]
        data = get_json(f"{PUBTATOR}?pmids={','.join(batch)}")
        for doc in data["PubTator3"]:
            for passage in doc["passages"]:
                for ann in passage.get("annotations", []):
                    mentions.append((str(doc["id"]), ann["infons"]["type"], ann["text"], ann["infons"].get("identifier", "")))
    return mentions


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    uniprot_to_entrez, entrez_to_symbol = load_hgnc()

    name_to_drug, gold = {}, {}
    for chembl_id in approved_drugs():
        for name in drug_names(chembl_id):
            name_to_drug.setdefault(name, chembl_id)
        accessions = target_accessions(chembl_id)
        gold[chembl_id] = {uniprot_to_entrez[a] for a in accessions if a in uniprot_to_entrez}

    samples = pd.read_csv(SAMPLE, dtype={"pmid": str})
    drug_hits, gene_hits = {}, {}
    for pmid, kind, text, ident in pubtator_mentions(list(samples.pmid)):
        if kind == "Chemical" and text.lower() in name_to_drug:
            drug_hits.setdefault(pmid, {})[name_to_drug[text.lower()]] = text
        if kind == "Gene":
            human = [g for g in re.split(r"[,;]", ident) if g in entrez_to_symbol]
            gene_hits.setdefault(pmid, set()).update(human)

    rows = []
    for pmid in samples.pmid:
        for drug_id, drug_text in drug_hits.get(pmid, {}).items():
            for gene_id in gene_hits.get(pmid, set()):
                rows.append({
                    "pmid": pmid,
                    "drug_chembl_id": drug_id,
                    "drug_text": drug_text,
                    "gene_entrez": gene_id,
                    "gene_symbol": entrez_to_symbol.get(gene_id, ""),
                    "label": int(gene_id in gold[drug_id]),
                })

    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()