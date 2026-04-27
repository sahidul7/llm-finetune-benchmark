---
language: en
license: apache-2.0
base_model: mistralai/Mistral-7B-v0.1
datasets:
  - pubmed_qa
tags:
  - medical
  - biomedical
  - question-answering
  - fine-tuned
  - lora
  - qlora
pipeline_tag: text-generation
---

# Mistral 7B — PubMedQA Fine-tuned

Domain-adapted version of [Mistral 7B](https://huggingface.co/mistralai/Mistral-7B-v0.1)
fine-tuned on the [PubMedQA](https://huggingface.co/datasets/pubmed_qa) biomedical
question-answering dataset using QLoRA (4-bit quantization + LoRA adapters).

## Benchmark results

Evaluated on a held-out test set (10% of PubMedQA, no leakage from training).

| Metric     | Base model | Fine-tuned | Delta    |
|------------|-----------|------------|----------|
| Accuracy   | 0.XXXX    | 0.XXXX     | +0.XXXX  |
| F1 Macro   | 0.XXXX    | 0.XXXX     | +0.XXXX  |
| ROUGE-L    | 0.XXXX    | 0.XXXX     | +0.XXXX  |
| BLEU       | 0.XXXX    | 0.XXXX     | +0.XXXX  |

> Fill in your actual numbers after running `src/evaluation/evaluate.py`.

## Training details

| Parameter         | Value                        |
|-------------------|------------------------------|
| Base model        | mistralai/Mistral-7B-v0.1    |
| Method            | QLoRA (4-bit NF4 + LoRA)     |
| LoRA rank (r)     | 16                           |
| LoRA alpha        | 32                           |
| Target modules    | q_proj, v_proj, k_proj, o_proj |
| Epochs            | 3                            |
| Learning rate     | 2e-4                         |
| Batch size        | 4 × 4 grad accum = eff. 16  |
| Sequence length   | 512 tokens                   |
| Hardware          | NVIDIA A100 40GB (RunPod)    |
| Training time     | ~3 hours                     |

Full experiment logs: [Weights & Biases report](https://wandb.ai) *(update link)*

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "your-username/mistral-7b-pubmedqa"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
)

SYSTEM = (
    "You are a biomedical expert. Answer the medical question. "
    "Respond with 'yes', 'no', or 'maybe', then explain."
)
question = "Does metformin reduce cardiovascular risk in type 2 diabetes?"

prompt = f"<s>[INST] <<SYS>>\n{SYSTEM}\n<</SYS>>\n\n{question} [/INST]"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=200, temperature=0.1)

answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(answer)
```

## Dataset

The model was trained on PubMedQA `pqa_labeled` — 1,000 expert-labeled
biomedical research questions with yes/no/maybe answers and supporting abstracts.

The cleaned, formatted training dataset is published separately:
[your-username/pubmedqa-instruct](https://huggingface.co/datasets)

## Limitations

- Trained only on PubMedQA — may not generalize to clinical or real-world medical decisions.
- **Not for clinical use.** This is a research and portfolio project.
- Performance degrades on questions outside the PubMed domain.
- Base model biases are not fully mitigated by domain fine-tuning.

## Reproduce this

```bash
git clone https://github.com/your-username/llm-finetune-benchmark
cd llm-finetune-benchmark
pip install -r requirements.txt

# 1. Prepare data
python -m src.data.prepare_dataset

# 2. Train
python -m src.training.train

# 3. Benchmark
python -m src.evaluation.evaluate
```

See the full [README](https://github.com/your-username/llm-finetune-benchmark) for details.
