import argparse
import copy
import time

import torch
from sklearn.metrics import accuracy_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import DEVICE, SEED, load_labels, load_split, save_results, score

BERT = "google-bert/bert-base-uncased"
BATCH = 32
AMP = DEVICE == "cuda"


def encode(tok, texts):
    return tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)


def predict(model, tok, labels, texts):
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    preds = [""] * len(texts)
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]
        with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.float16, enabled=AMP):
            best = model(**encode(tok, [texts[i] for i in idx])).logits.argmax(-1).tolist()
        for i, b in zip(idx, best):
            preds[i] = labels[b]
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BERT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    labels = load_labels()
    train, val, test = (load_split(s) for s in ["train", "val", "test"])
    if args.limit:
        train, val, test = (d.head(args.limit) for d in [train, val, test])

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), dtype=torch.float32
    ).to(DEVICE)
    x = train["input"].tolist()
    y = torch.tensor([labels.index(i) for i in train["output"]])
    steps = args.epochs * -(-len(x) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(DEVICE, enabled=AMP)
    best_acc, best_state = -1, None

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(x)).tolist()
        for s in range(0, len(x), BATCH):
            idx = perm[s:s + BATCH]
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=AMP):
                loss = model(**encode(tok, [x[i] for i in idx]), labels=y[idx].to(DEVICE)).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        acc = accuracy_score(val["output"], predict(model, tok, labels, val["input"].tolist()))
        print("epoch", epoch + 1, "val accuracy", round(acc, 4))
        if acc > best_acc:
            best_acc, best_state = acc, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    texts, gold = test["input"].tolist(), test["output"].tolist()
    start = time.time()
    preds = predict(model, tok, labels, texts)
    save_results("bert", texts, gold, preds, score(gold, preds, labels, time.time() - start))


if __name__ == "__main__":
    main()
