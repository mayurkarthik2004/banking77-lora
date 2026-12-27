# Fine-tuning Qwen2.5-3B to route banking support questions

I fine-tuned a 3B-parameter open LLM with LoRA to read a bank customer's question and pick one of 77 intents, such as `card_arrival` or `passcode_forgotten`. Accuracy on a held-out test set went from **51.1% to 89.6%**. I also trained a much smaller BERT classifier on the same data, and it matched the LLM.

## Results

All three models were scored on the same 3,080 test questions, 40 per intent, on a free Colab T4 GPU.

| Model | Accuracy | Macro F1 | Invalid labels | Seconds per 1,000 questions |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct, prompted | 51.1% | 0.503 | 244 | 170 |
| **Qwen2.5-3B-Instruct + LoRA** | **89.6%** | **0.902** | **34** | **28** |
| BERT-base classifier | 90.1% | 0.902 | 0 | 0.5 |

An invalid label is an answer that isn't one of the 77 intents. These count as wrong.

**What I take from this**

- **Fine-tuning worked.** The base model confused similar intents and made up labels. It got 0 of 40 `unable_to_verify_identity` questions right. The fine-tuned model got 39.
- **It also got about 6x faster.** The base model needs all 77 intents in its prompt (426 tokens). The fine-tuned model has learned them, so its prompt is 31 tokens.
- **BERT is the better choice for this exact task.** The accuracy gap between BERT and the fine-tuned LLM is not statistically significant (McNemar exact test, p = 0.39), and BERT ran about 56x faster. An LLM makes more sense when the output is open-ended, such as extracting fields or writing a reply.

## Data

[Banking77](https://huggingface.co/datasets/PolyAI/banking77) (CC BY 4.0) has 13,083 customer questions labeled with 77 intents.

| Split | Questions | How it was made |
|---|---|---|
| Train | 3,061 | Up to 50 questions per intent from the official training set, minus validation |
| Validation | 765 | 20% of each intent's sample |
| Test | 3,080 | The official test set, unchanged |

I removed training questions that also appear in the test set, ignoring case and punctuation. The test set was not used to choose prompts, settings, or checkpoints.

## Method

- **Baseline:** the base model with a prompt listing all 77 intents. I checked the prompt on validation, then ran the test set once.
- **Fine-tuning:** QLoRA with the base model in 4-bit, `r=16`, `alpha=32`, dropout 0.05, on all linear layers. This trains 0.96% of the parameters.
- **Training:** 3 epochs, batch size 16, learning rate 2e-4 with a cosine schedule. It took 15.7 minutes. Loss is computed only on the label, not on the prompt.
- **Checkpoint choice:** validation loss was 0.106, 0.075, then 0.080. Epoch 3 had started to overfit, so I kept epoch 2.
- **BERT:** `bert-base-uncased` on the same training questions, 10 epochs, best epoch chosen by validation accuracy.

## Where it still fails

![Confusion matrix for the 12 hardest intents](results/confusion_matrix.png)

The chart covers only the 12 hardest intents, so mistakes that landed on other intents are not shown and rows may not add up to 40.

| Question | Correct label | Predicted | Likely reason |
|---|---|---|---|
| I think my statement has a fraudulent charge | `card_payment_not_recognised` | `compromised_card` | The intents overlap |
| How do you fix my card payment? | `declined_card_payment` | `reverted_card_payment?` | The question is vague |
| How long does it take for an international transfer into my account? | `balance_not_updated_after_bank_transfer` | `transfer_timing` | The label looks questionable |
| I need some help with identity verification. | `verify_my_identity` | `unable_to_verify_identity` | The intents overlap |
| Please stop my purchase. | `request_refund` | `cancel_transfer` | No intent fits well |

Some label noise is expected. [Ying and Thomas (2022)](https://aclanthology.org/2022.insights-1.19) describe label errors in this dataset. I left the labels as they are.

## Limitations

- The before and after prompts differ. The base model sees the list of intents and the fine-tuned model does not.
- This is one training run with one random seed.
- I did not compare against a large API model or measure dollar cost.
- BERT and the LLM were each trained with one set of hyperparameters. Neither was tuned.
- The data is in English and covers one bank's style of questions.

## Run it

You need an NVIDIA GPU for training. A free Colab T4 is enough.

```bash
pip install -r requirements.txt
python prepare_data.py
python run_eval.py baseline
python train.py
python run_eval.py finetuned
python bert_baseline.py
```

Each evaluation writes metrics and predictions to `results/`. Exact numbers may shift slightly between GPUs and library versions.

The original Colab runs, with their outputs, are in `notebooks/`. In the saved Qwen prediction files, answers that weren't one of the 77 intents appear as `(invalid label)`.

## License notes

Built with Qwen. Qwen2.5-3B-Instruct uses the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), which allows non-commercial use only. That also applies to the adapter trained here. Banking77 is by [Casanueva et al. (2020)](https://arxiv.org/abs/2003.04807).

## Acknowledgments

I built this project with Claude as a coding assistant.
