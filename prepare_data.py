import pandas as pd
from datasets import load_dataset

from common import DATA, INSTRUCTION, SEED

MAX_PER_INTENT = 50
VAL_FRACTION = 0.2


def load(ds, split):
    names = ds["train"].features["label"].names
    df = ds[split].to_pandas()
    df["intent"] = df["label"].map(lambda i: names[i])
    df["key"] = df["text"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.split().str.join(" ")
    return df


def save(df, name):
    out = pd.DataFrame({"instruction": INSTRUCTION, "input": df["text"].str.strip(), "output": df["intent"]})
    out.to_json(DATA / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)


def main():
    DATA.mkdir(exist_ok=True)
    ds = load_dataset("PolyAI/banking77")
    full = load(ds, "train")
    test = load(ds, "test")

    clean = full[~full["key"].isin(test["key"])].drop_duplicates("key")
    sampled = clean.sample(frac=1, random_state=SEED).groupby("intent").head(MAX_PER_INTENT)
    val = sampled.groupby("intent").sample(frac=VAL_FRACTION, random_state=SEED)
    train = sampled.drop(val.index).sample(frac=1, random_state=SEED)

    assert not set(train["key"]) & set(test["key"])
    assert not set(train["key"]) & set(val["key"])
    assert not set(val["key"]) & set(test["key"])

    for name, df in [("train", train), ("val", val), ("test", test)]:
        save(df, name)
        print(name, len(df), "questions,", df["intent"].nunique(), "intents")


if __name__ == "__main__":
    main()
