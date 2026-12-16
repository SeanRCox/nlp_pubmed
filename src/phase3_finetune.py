"""Phase 3: fine-tunes BiomedBERT to label the relation between two entities.

Each pair is shown with its two mentions marked: "@@" before the first entity and
"##" before the second. The model reads the vectors at those two markers, joins
them, and passes them to a linear classifier. Classes are weighted by the square
root of inverse frequency in the training split. Abstracts longer than the model's
limit are cut to a window around the two entities, so both markers survive.

Speed-ups: training uses 16-bit mixed precision on the GPU, and batches group
abstracts of similar length so each batch is padded only to its longest member.

Each epoch is scored on dev F1 over the positive labels, and the best epoch is
saved. The test split is not used here.

Needs a GPU (Colab or the cluster). Too slow on a laptop CPU."""
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

RAW = Path("data/raw/biored/BioRED")
PROCESSED = Path("data/processed")
RESULTS = Path("results")
MODELS = Path("models")
MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
SEEDS = [1, 2, 3]
EPOCHS = 3
BATCH_SIZE = 8
LR = 2e-5
MAX_LEN = 512
NO_RELATION = "No_relation"


def load_texts():
    texts = []
    for split in ["Train", "Dev", "Test"]:
        docs = json.load(open(RAW / f"{split}.BioC.JSON"))["documents"]
        for doc in docs:
            texts.append({"doc_id": int(doc["id"]), "text": " ".join(p["text"] for p in doc["passages"])})
    return pd.DataFrame(texts)


def load_pairs():
    pairs = pd.read_csv(PROCESSED / "biored_split.csv")
    texts = load_texts()
    entities = pd.read_csv(PROCESSED / "biored_entities.csv")

    for n in ["1", "2"]:
        mention = entities[["doc_id", "identifier", "start", "length"]].rename(columns={
            "identifier": f"entity{n}", "start": f"start{n}", "length": f"length{n}",
        })
        pairs = pairs.merge(mention, on=["doc_id", f"entity{n}"], how="left")

    return pairs.merge(texts, on="doc_id", how="left")


def mark(text, start1, start2):
    items = sorted([(start1, "@@", 1), (start2, "##", 2)])
    out, positions, last = "", {}, 0
    for start, marker, k in items:
        out += text[last:start]
        positions[k] = len(out)
        out += marker
        last = start
    out += text[last:]
    return out, positions[1], positions[2]


def fit_window(body, j1, j2, max_body):
    if len(body) <= max_body:
        return body, j1, j2, False

    lo, hi = min(j1, j2), max(j1, j2)
    span = hi - lo + 1
    pad = max(0, (max_body - span) // 2)
    start = max(0, min(lo - pad, len(body) - max_body))
    window = body[start:start + max_body]

    def shift(j):
        return min(max(j - start, 0), max_body - 1)

    return window, shift(j1), shift(j2), span > max_body


def encode(tokenizer, pairs):
    marked = [mark(t, s1, s2) for t, s1, s2 in zip(pairs.text, pairs.start1, pairs.start2)]
    enc = tokenizer([m[0] for m in marked], truncation=False, return_offsets_mapping=True)

    encoded = {"ids": [], "idx1": [], "idx2": []}
    truncated = unfit = 0
    for ids, offsets, (_, p1, p2) in zip(enc["input_ids"], enc["offset_mapping"], marked):
        starts = [s if e > s else -1 for s, e in offsets]
        j1 = starts.index(p1) - 1
        j2 = starts.index(p2) - 1

        body, j1, j2, too_long_for_window = fit_window(ids[1:-1], j1, j2, MAX_LEN - 2)
        truncated += len(ids) > MAX_LEN
        unfit += too_long_for_window

        encoded["ids"].append([ids[0]] + body + [ids[-1]])
        encoded["idx1"].append(j1 + 1)
        encoded["idx2"].append(j2 + 1)

    stats = {"pairs": len(pairs), "truncated": truncated, "unfit": unfit}
    return encoded, stats


def length_batches(lengths, batch_size, rng):
    order = list(range(len(lengths)))
    rng.shuffle(order)
    chunk = batch_size * 50
    batches = []
    for i in range(0, len(order), chunk):
        block = sorted(order[i:i + chunk], key=lambda j: lengths[j])
        batches += [block[k:k + batch_size] for k in range(0, len(block), batch_size)]
    rng.shuffle(batches)
    return batches


def pad_rows(rows, pad_id):
    width = max(len(r) for r in rows)
    ids = [r + [pad_id] * (width - len(r)) for r in rows]
    mask = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
    return ids, mask


def batches(encoded, batch_size, pad_id, rng=None):
    n = len(encoded["ids"])
    if rng is None:
        groups = [list(range(i, min(i + batch_size, n))) for i in range(0, n, batch_size)]
    else:
        groups = length_batches([len(x) for x in encoded["ids"]], batch_size, rng)

    for idx in groups:
        ids, mask = pad_rows([encoded["ids"][i] for i in idx], pad_id)
        yield (
            torch.tensor(ids),
            torch.tensor(mask),
            torch.tensor([encoded["idx1"][i] for i in idx]),
            torch.tensor([encoded["idx2"][i] for i in idx]),
            torch.tensor([encoded["y"][i] for i in idx]),
        )


class RelationClassifier(nn.Module):
    def __init__(self, n_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME)
        self.head = nn.Linear(2 * self.encoder.config.hidden_size, n_labels)

    def forward(self, input_ids, attention_mask, idx1, idx2):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        rows = torch.arange(hidden.size(0), device=hidden.device)
        pair = torch.cat([hidden[rows, idx1], hidden[rows, idx2]], dim=1)
        return self.head(pair)


def class_weights(train_y, n_labels, device):
    counts = torch.bincount(train_y, minlength=n_labels).float()
    return torch.sqrt(len(train_y) / (n_labels * counts)).to(device)


def train_epoch(model, batch_iter, optimizer, scheduler, loss_fn, scaler, device, max_steps=None):
    model.train()
    use_amp = device.type == "cuda"
    steps = 0
    for input_ids, attention_mask, idx1, idx2, y in batch_iter:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids.to(device), attention_mask.to(device), idx1.to(device), idx2.to(device))
        loss = loss_fn(logits.float(), y.to(device))
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        steps += 1
        if max_steps and steps >= max_steps:
            break
    return steps


def positive_f1(pred, gold, no_relation_id):
    is_pos = gold != no_relation_id
    pred_pos = pred != no_relation_id
    tp = np.sum(is_pos & (pred == gold))
    fp = np.sum(pred_pos & (pred != gold))
    fn = np.sum(is_pos & (pred != gold))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return 2 * precision * recall / max(precision + recall, 1e-9)


def evaluate(model, batch_iter, device):
    model.eval()
    use_amp = device.type == "cuda"
    preds = []
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        for input_ids, attention_mask, idx1, idx2, _ in batch_iter:
            logits = model(input_ids.to(device), attention_mask.to(device), idx1.to(device), idx2.to(device))
            preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(preds).numpy()


def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = tokenizer.pad_token_id

    pairs = load_pairs()
    labels = sorted(pairs.relation.unique())
    label_id = {label: i for i, label in enumerate(labels)}
    no_relation_id = label_id[NO_RELATION]
    json.dump(labels, open(MODELS / "labels.json", "w"))

    train = pairs[pairs.split == "train"]
    dev = pairs[pairs.split == "dev"]
    train_y = torch.tensor(train.relation.map(label_id).values)
    dev_y = dev.relation.map(label_id).values
    weights = class_weights(train_y, len(labels), device)

    train_enc, train_stats = encode(tokenizer, train)
    dev_enc, dev_stats = encode(tokenizer, dev)
    train_enc["y"] = train_y.tolist()
    dev_enc["y"] = dev_y.tolist()
    pd.DataFrame([{"split": "train", **train_stats}, {"split": "dev", **dev_stats}]).to_csv(
        RESULTS / "phase3_encoding_stats.csv", index=False
    )

    steps_per_epoch = math.ceil(len(train_y) / BATCH_SIZE)
    log = []
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        model = RelationClassifier(len(labels)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        total_steps = EPOCHS * steps_per_epoch
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        best_f1 = -1
        for epoch in range(1, EPOCHS + 1):
            rng = random.Random(seed * 100 + epoch)
            train_epoch(model, batches(train_enc, BATCH_SIZE, pad_id, rng), optimizer, scheduler,
                        loss_fn, scaler, device)
            preds = evaluate(model, batches(dev_enc, BATCH_SIZE, pad_id), device)
            f1 = positive_f1(preds, dev_y, no_relation_id)
            log.append({"seed": seed, "epoch": epoch, "dev_f1": f1})
            if f1 > best_f1:
                best_f1 = f1
                torch.save(model.state_dict(), MODELS / f"seed{seed}.pt")

    pd.DataFrame(log).to_csv(RESULTS / "phase3_dev_log.csv", index=False)


if __name__ == "__main__":
    main()