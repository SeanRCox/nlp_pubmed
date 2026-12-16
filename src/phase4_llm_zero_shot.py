"""Phase 4: asks an LLM to label each entity pair, with no training examples.

Runs Claude Opus 5.5 on the dev split. To run the test split later, change SPLIT.

For each pair the model sees the abstract, the two entities, and the label
definitions in data/label_definitions.json, and returns one label plus the
sentence that supports it.

Cost savings: all requests go in one Message Batch (about half the price, results
usually within an hour, always within a day), and the shared system prompt with
the label definitions is marked for prompt caching. Caching only activates if the
shared part is long enough for the model, so the summary reports cache hits.

Resumable: the batch ID is saved, so rerunning after an interruption picks up the
same batch. A reply that is invalid or uses an unknown label is scored as
No_relation and counted in the summary."""
import json
import time
from pathlib import Path

import anthropic
import numpy as np

import phase3_finetune as p

MODEL = "claude-sonnet-5-5"
SPLIT = "dev"
DEFINITIONS = Path("data/label_definitions.json")
RESULTS = Path("results")
NO_RELATION = "No_relation"
SYSTEM = (
    "You classify the relationship between two entities mentioned in a biomedical "
    "abstract. Choose exactly one label from the list you are given. Reply with JSON "
    'only, in the form {"label": "<label>", "evidence_sentence": "<sentence from the '
    'abstract that supports the label>"}.'
)


def build_pairs(split):
    pairs = p.load_pairs()
    pairs = pairs[pairs.split == split].copy()
    pairs["mention1"] = [t[s:s + n] for t, s, n in zip(pairs.text, pairs.start1, pairs.length1)]
    pairs["mention2"] = [t[s:s + n] for t, s, n in zip(pairs.text, pairs.start2, pairs.length2)]
    return pairs


def build_request(row, custom_id, system_text, model):
    user_text = (
        f"Abstract:\n{row.text}\n\n"
        f"Entity 1: {row.mention1} ({row.type1})\n"
        f"Entity 2: {row.mention2} ({row.type2})"
    )
    return {
        "custom_id": custom_id,
        "params": {
            "model": model,
            "max_tokens": 1024,
            "system": [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user_text}],
        },
    }


def parse_answer(text, labels):
    try:
        obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
        label = obj.get("label")
        return (label if label in labels else None), obj.get("evidence_sentence", "")
    except (ValueError, AttributeError):
        return None, ""


def wait_for_batch(client, batch_id):
    while client.messages.batches.retrieve(batch_id).processing_status != "ended":
        time.sleep(60)


def main():
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"phase4_{MODEL}_{SPLIT}.jsonl"
    batch_path = RESULTS / f"phase4_batch_{MODEL}_{SPLIT}.txt"

    definitions = json.load(open(DEFINITIONS))
    labels = list(definitions)
    labels_text = "\n".join(f"- {label}: {text}" for label, text in definitions.items())
    system_text = f"{SYSTEM}\n\nLabels:\n{labels_text}"

    pairs = build_pairs(SPLIT)
    keys = {row.Index: f"{row.doc_id}|{row.entity1}|{row.entity2}" for row in pairs.itertuples()}
    custom_ids = {row.Index: f"row{row.Index}" for row in pairs.itertuples()}
    key_of_custom_id = {custom_ids[i]: keys[i] for i in keys}

    done = {}
    if out_path.exists():
        for line in open(out_path):
            rec = json.loads(line)
            done[rec["key"]] = rec

    client = anthropic.Anthropic()
    if len(done) < len(pairs):
        if not batch_path.exists():
            requests = [
                build_request(row, custom_ids[row.Index], system_text, MODEL)
                for row in pairs.itertuples()
                if keys[row.Index] not in done
            ]
            batch = client.messages.batches.create(requests=requests)
            batch_path.write_text(batch.id)

        batch_id = batch_path.read_text().strip()
        wait_for_batch(client, batch_id)

        with open(out_path, "a") as f:
            for entry in client.messages.batches.results(batch_id):
                key = key_of_custom_id[entry.custom_id]
                if key in done:
                    continue
                if entry.result.type == "succeeded":
                    message = entry.result.message
                    raw = next((b.text for b in message.content if b.type == "text"), "")
                    label, evidence = parse_answer(raw, labels)
                    usage = {
                        "input": message.usage.input_tokens,
                        "cache_write": message.usage.cache_creation_input_tokens,
                        "cache_read": message.usage.cache_read_input_tokens,
                        "output": message.usage.output_tokens,
                    }
                else:
                    raw, label, evidence, usage = "", None, "", {"error": entry.result.type}
                rec = {"key": key, "pred": label, "evidence": evidence, "raw": raw, "usage": usage}
                f.write(json.dumps(rec) + "\n")
                done[key] = rec

    gold_by_key = {keys[row.Index]: row.relation for row in pairs.itertuples()}
    label_id = {label: i for i, label in enumerate(labels)}
    keys_done = list(gold_by_key)
    gold = np.array([label_id[gold_by_key[k]] for k in keys_done])
    pred = np.array([label_id[(done[k]["pred"] or NO_RELATION)] for k in keys_done])
    cache_read = sum(done[k].get("usage", {}).get("cache_read", 0) for k in keys_done)
    summary = {
        "model": MODEL,
        "split": SPLIT,
        "pairs": len(keys_done),
        "positive_f1": p.positive_f1(pred, gold, label_id[NO_RELATION]),
        "invalid": sum(done[k]["pred"] is None for k in keys_done),
        "cache_read_tokens": cache_read,
    }
    summary_path = RESULTS / "phase4_summary.csv"
    write_header = not summary_path.exists()
    with open(summary_path, "a") as f:
        if write_header:
            f.write(",".join(summary) + "\n")
        f.write(",".join(str(v) for v in summary.values()) + "\n")


if __name__ == "__main__":
    main()