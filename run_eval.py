import argparse
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DEVICE, INSTRUCTION, MODEL, load_labels, load_split, save_results, score


def baseline_prompt(labels):
    return (
        "You classify banking support questions. Choose the single best intent from this list:\n"
        + "\n".join(labels)
        + "\n\nReply with only the intent name, copied exactly from the list."
    )


def predict(model, tok, system, texts, batch_size):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    preds = [""] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": texts[i]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for i in idx
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
        answers = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, answer in zip(idx, answers):
            lines = answer.strip().lower().splitlines()
            preds[i] = lines[0].strip(" .\"'") if lines else ""
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["baseline", "finetuned"])
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--adapter", default="adapter")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    labels = load_labels()
    df = load_split(args.split).head(args.limit) if args.limit else load_split(args.split)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(DEVICE)
    system = baseline_prompt(labels)
    if args.mode == "finetuned":
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        system = INSTRUCTION
    model.eval()

    texts, gold = df["input"].tolist(), df["output"].tolist()
    start = time.time()
    preds = predict(model, tok, system, texts, args.batch_size)
    report = score(gold, preds, labels, time.time() - start)
    name = args.mode if args.split == "test" else f"{args.mode}_{args.split}"
    save_results(name, texts, gold, preds, report)


if __name__ == "__main__":
    main()
