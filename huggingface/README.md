---
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
pipeline_tag: text-generation
license: other
license_name: qwen-research
license_link: LICENSE
language:
- en
datasets:
- PolyAI/banking77
tags:
- lora
- intent-classification
- banking
---

# Qwen2.5-3B Banking77 LoRA adapter

**Built with Qwen.** This LoRA adapter teaches Qwen2.5-3B-Instruct to label a banking support question with one of the 77 [Banking77](https://huggingface.co/datasets/PolyAI/banking77) intents.

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Base model, prompted with all 77 intents | 51.1% | 0.503 |
| **Base model + this adapter** | **89.6%** | **0.902** |
| BERT-base trained on the same data | 90.1% | 0.902 |

Scores are on the official test set of 3,080 questions. For fixed-label classification like this, the BERT model is just as accurate and much faster.

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen2.5-3B-Instruct"
adapter = "YOUR_USERNAME/qwen2.5-3b-banking77-lora"

tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, adapter)

messages = [
    {"role": "system", "content": "Classify this banking support question into one intent. Reply with only the intent name."},
    {"role": "user", "content": "I am still waiting on my card?"},
]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
enc = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**enc, max_new_tokens=24, do_sample=False)
print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

Use the exact system prompt shown above, because the adapter was trained with it. Labels are lowercase.

## Training

QLoRA (4-bit), `r=16`, `alpha=32`, dropout 0.05, all linear layers, learning rate 2e-4, batch size 16. Trained on 3,061 questions for 3 epochs, and the epoch 2 checkpoint was kept because it had the lowest validation loss.

## Limits

- About 1% of test answers were not valid intents, so check the output against the label list.
- It covers English banking questions only and always tries to pick an intent, even for unrelated questions.
- It is a portfolio project and has not been tested for production use.

## License

Non-commercial use only, under the Qwen Research License. See `LICENSE` and `NOTICE`.
