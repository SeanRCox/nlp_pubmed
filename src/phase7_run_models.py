"""Phase 7: runs both systems on the colon cancer candidate pairs.

First, the best BERT checkpoint (seed 3) labels each candidate pair. A pair is
predicted positive when the top label is anything other than No_relation.

Then, Claude Sonnet 5.5 answers one question per pair, in one Message Batch:
does the abstract say the drug directly acts on the gene's product? A pair is
predicted positive when the answer is Direct_target. Invalid replies count as
negative. The supporting sentence is saved for the hand check.

Each candidate's two mentions are found in PubTator's annotations for its
abstract, so BERT gets the right character positions. Writes
data/colon/colon_predictions.csv. Run it on your own machine, with the BERT
checkpoints in models/ and ANTHROPIC_API_KEY set."""
import json
import time
import urllib.request
from pathlib import Path

import anthropic
import pandas as pd
import torch
from transformers import AutoTokenizer

import phase3_finetune as p

PUBTATOR = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson"
CANDIDATES = Path("data/colon/colon_candidates.csv")
MODELS = Path("models")
RESULTS = Path("results")
OUT = Path("data/colon/colon_predictions.csv")
BERT_SEED = 3
LLM_MODEL = "claude-sonnet-5-5"
BATCH_PATH = RESULTS / f"colon_batch_direct_target_{LLM_MODEL}.txt"
NO_RELATION = "No_relation"
DIRECT = "Direct_target"
SYSTEM = (
    "You are checking a biomedical abstract. Decide whether the abstract states that the "
    "drug directly acts on the gene's protein or gene product: it binds, inhibits, "
    "activates, or otherwise targets that protein. Changes in expression, resistance, or "
    "downstream effects do not count unless the abstract says the drug acts on that "
    "gene product. Reply with JSON only, in the form "
    '{"label": "Direct_target" or "No_direct_target", "evidence_sentence": "<sentence from '
    'the abstract that supports the label>"}.'
)


def fetch_docs(pmids):
    docs = {}
    for start in range(0, len(pmids), 100):
        batch = pmids[start:start + 100]
        time.sleep(0.3)
        with urllib.request.urlopen(f"{PUBTATOR}?pmids={','.join(batch)}") as resp:
            data = json.loads(resp.read())
        for doc in data["PubTator3"]:
            text = " ".join(p_["text"] for p_ in doc["passages"])
            anns = []
            for passage in doc["passages"]:
                for ann in passage.get("annotations", []):
                    loc = ann["locations"][0]
                    anns.append((ann["infons"]["type"], ann["text"],
                                 ann["infons"].get("identifier", ""), loc["offset"], loc["length"]))
            docs[str(doc["id"])] = (text, anns)
    return docs


def find_mentions(row, docs):
    text, anns = docs[row.pmid]
    drug = gene = None
    for kind, name, ident, offset, length in anns:
        if drug is None and kind == "Chemical" and name.lower() == row.drug_text.lower():
            if text[offset:offset + length].lower() == name.lower():
                drug = (name, offset)
        if gene is None and kind == "Gene" and row.gene_entrez in ident.replace(";", ",").split(","):
            if text[offset:offset + length] == name:
                gene = (name, offset)
    return text, drug, gene


def build_requests(rows):
    requests = []
    for i, row in enumerate(rows):
        user_text = (
            f"Abstract:\n{row['text']}\n\n"
            f"Drug: {row['drug_mention']}\n"
            f"Gene or protein: {row['gene_mention']}"
        )
        requests.append({
            "custom_id": f"row{i}",
            "params": {
                "model": LLM_MODEL,
                "max_tokens": 1024,
                "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": user_text}],
            },
        })
    return requests


def parse_answer(text):
    try:
        obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
        label = obj.get("label")
        if label not in (DIRECT, "No_direct_target"):
            label = None
        return label, obj.get("evidence_sentence", "")
    except (ValueError, AttributeError):
        return None, ""


def run_llm(rows):
    RESULTS.mkdir(exist_ok=True)
    client = anthropic.Anthropic()
    if not BATCH_PATH.exists():
        batch = client.messages.batches.create(requests=build_requests(rows))
        BATCH_PATH.write_text(batch.id)
    batch_id = BATCH_PATH.read_text().strip()
    while client.messages.batches.retrieve(batch_id).processing_status != "ended":
        time.sleep(60)

    labels = [None] * len(rows)
    evidence = [""] * len(rows)
    for entry in client.messages.batches.results(batch_id):
        if entry.result.type != "succeeded":
            continue
        message = entry.result.message
        text = next((b.text for b in message.content if b.type == "text"), "")
        i = int(entry.custom_id[3:])
        labels[i], evidence[i] = parse_answer(text)
    return labels, evidence


def main():
    cands = pd.read_csv(CANDIDATES, dtype={"pmid": str, "gene_entrez": str})
    docs = fetch_docs(sorted(set(cands.pmid)))

    rows = []
    for row in cands.itertuples():
        text, drug, gene = find_mentions(row, docs)
        if drug and gene:
            rows.append({
                "pmid": row.pmid, "drug_chembl_id": row.drug_chembl_id, "drug_text": row.drug_text,
                "gene_symbol": row.gene_symbol, "gene_entrez": row.gene_entrez, "gold": row.label,
                "text": text, "start1": drug[1], "start2": gene[1],
                "drug_mention": drug[0], "gene_mention": gene[0],
            })
    rows_df = pd.DataFrame(rows)

    labels = json.load(open(MODELS / "labels.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(p.MODEL_NAME)
    encoded, _ = p.encode(tokenizer, rows_df)
    encoded["y"] = [0] * len(rows_df)
    model = p.RelationClassifier(len(labels)).to(device)
    model.load_state_dict(torch.load(MODELS / f"seed{BERT_SEED}.pt", map_location=device))
    bert_idx = p.evaluate(model, p.batches(encoded, p.BATCH_SIZE, tokenizer.pad_token_id), device)
    rows_df["bert_label"] = [labels[i] for i in bert_idx]

    llm_labels, llm_evidence = run_llm(rows)
    rows_df["llm_label"] = llm_labels
    rows_df["llm_evidence"] = llm_evidence

    rows_df["bert_pos"] = (rows_df.bert_label != NO_RELATION).astype(int)
    rows_df["llm_pos"] = [int(l == DIRECT) for l in llm_labels]
    rows_df.drop(columns=["text"]).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()