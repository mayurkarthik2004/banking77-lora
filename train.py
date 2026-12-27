import json

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from common import DATA, MODEL, SEED

OUTPUT = "adapter"


def to_chat(row):
    return {
        "prompt": [
            {"role": "system", "content": row["instruction"]},
            {"role": "user", "content": row["input"]},
        ],
        "completion": [{"role": "assistant", "content": row["output"].lower()}],
    }


def main():
    files = {"train": str(DATA / "train.jsonl"), "val": str(DATA / "val.jsonl")}
    data = load_dataset("json", data_files=files)
    chat = data.map(to_chat, remove_columns=["instruction", "input", "output"])

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    args = SFTConfig(
        output_dir="checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        max_length=256,
        fp16=True,
        bf16=False,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        seed=SEED,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, dtype=torch.float16, device_map={"": 0}
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=chat["train"],
        eval_dataset=chat["val"],
        processing_class=AutoTokenizer.from_pretrained(MODEL),
        peft_config=lora,
    )
    trainer.train()
    trainer.save_model(OUTPUT)
    with open(f"{OUTPUT}/training_log.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print("best checkpoint:", trainer.state.best_model_checkpoint)


if __name__ == "__main__":
    main()
