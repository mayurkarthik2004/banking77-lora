import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

SEED = 42
MODEL = "Qwen/Qwen2.5-3B-Instruct"
DATA = Path("data")
RESULTS = Path("results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INSTRUCTION = "Classify this banking support question into one intent. Reply with only the intent name."


def load_split(name):
    df = pd.read_json(DATA / f"{name}.jsonl", lines=True)
    df["output"] = df["output"].str.lower()
    return df


def load_labels():
    return sorted(load_split("test")["output"].unique())


def score(gold, preds, labels, seconds):
    valid = set(labels)
    return {
        "n": len(gold),
        "accuracy": round(accuracy_score(gold, preds), 4),
        "macro_f1": round(f1_score(gold, preds, labels=labels, average="macro", zero_division=0), 4),
        "invalid_outputs": sum(p not in valid for p in preds),
        "seconds_per_1000": round(seconds / len(gold) * 1000, 1),
    }


def save_results(name, texts, gold, preds, report):
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame({"text": texts, "gold": gold, "pred": preds}).to_csv(RESULTS / f"{name}_predictions.csv", index=False)
    (RESULTS / f"{name}_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(name, report)
