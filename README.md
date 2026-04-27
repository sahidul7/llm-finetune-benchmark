# LLM Fine-Tuning & Benchmarking

Domain fine-tuning of **Mistral 7B** on the **PubMedQA** biomedical QA dataset
using QLoRA. Includes full data preparation, training, evaluation pipeline,
and a live Gradio demo.

**Live demo:** [HuggingFace Spaces](https://huggingface.co/spaces) *(update link)*  
**Model:** [HuggingFace Hub](https://huggingface.co) *(update link)*  
**Experiments:** [W&B Report](https://wandb.ai) *(update link)*

---

## Results

| Metric     | Base Mistral 7B | Fine-tuned | Delta   |
|------------|----------------|------------|---------|
| Accuracy   | 0.XXXX         | 0.XXXX     | +X.XX%  |
| F1 Macro   | 0.XXXX         | 0.XXXX     | +X.XX%  |
| ROUGE-L    | 0.XXXX         | 0.XXXX     | +X.XX%  |
| BLEU       | 0.XXXX         | 0.XXXX     | +X.XX%  |

> Fill in your actual numbers after running the evaluation script.

---

## Project structure

```
llm-finetune-benchmark/
├── config/
│   └── training_config.yaml     # all hyperparameters live here
├── src/
│   ├── data/
│   │   └── prepare_dataset.py   # load, clean, format, split, push to Hub
│   ├── training/
│   │   └── train.py             # QLoRA fine-tuning with W&B tracking
│   ├── evaluation/
│   │   ├── evaluate.py          # base vs fine-tuned benchmark
│   │   └── metrics.py           # accuracy, F1, ROUGE, BLEU
│   └── inference/
│       └── inference.py         # single-query inference wrapper
├── app/
│   └── gradio_app.py            # HuggingFace Spaces demo
├── scripts/
│   └── run_all.sh               # end-to-end pipeline runner
├── outputs/                     # gitignored — created at runtime
│   ├── dataset/
│   ├── checkpoints/
│   ├── final_model/
│   └── benchmark_results.json
├── MODEL_CARD.md
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/your-username/llm-finetune-benchmark
cd llm-finetune-benchmark
pip install -r requirements.txt
```

### 2. Configure

Edit `config/training_config.yaml`:

```yaml
hub:
  hub_model_id: "YOUR-HF-USERNAME/mistral-7b-pubmedqa"

dataset:
  hub_dataset_name: "YOUR-HF-USERNAME/pubmedqa-instruct"
```

Set your tokens:

```bash
huggingface-cli login    # HF token for pushing models
wandb login              # W&B token for experiment tracking
```

### 3. Run the full pipeline

```bash
bash scripts/run_all.sh
```

Or step by step:

```bash
# Step 1: Prepare and push dataset
python -m src.data.prepare_dataset

# Step 2: Fine-tune
python -m src.training.train --config config/training_config.yaml

# Step 3: Benchmark
python -m src.evaluation.evaluate --config config/training_config.yaml

# Step 4: Run demo locally
python app/gradio_app.py
```

---

## Method

### Model
- **Base:** `mistralai/Mistral-7B-v0.1`
- **Quantization:** 4-bit NF4 via BitsAndBytes
- **Adapter:** LoRA (rank=16, alpha=32) on attention projections
- **Framework:** HuggingFace PEFT + TRL SFTTrainer

### Dataset
PubMedQA `pqa_labeled` — 1,000 expert-labeled biomedical QA pairs.
Formatted into Llama-2 instruction format, split 80/10/10 train/val/test.

### Training
- 3 epochs, lr=2e-4 with cosine scheduler
- Effective batch size 16 (4 per device × 4 gradient accumulation steps)
- Early stopping on validation loss (patience=3)
- All runs tracked in Weights & Biases

### Ablations

| Run         | LoRA r | LR    | Val Loss | Accuracy |
|-------------|--------|-------|----------|----------|
| baseline    | 8      | 2e-4  | X.XXX    | 0.XXX    |
| **best**    | **16** | **2e-4** | **X.XXX** | **0.XXX** |
| overfit     | 64     | 2e-4  | X.XXX    | 0.XXX    |

---

## Deploy to HuggingFace Spaces

1. Create a new Space (Gradio SDK)
2. Copy `app/gradio_app.py` → `app.py` in the Space repo
3. Set `HF_MODEL_ID` secret to your model Hub ID
4. Add `requirements.txt`

---

## Swap the domain

This project is domain-agnostic. To fine-tune on a different dataset:

1. Change `dataset.name` in `training_config.yaml`
2. Update `format_instruction()` in `src/data/prepare_dataset.py`
3. Update the system prompt in `src/inference/inference.py` and `app/gradio_app.py`

Example alternatives: `code_search_net` (code), `lexglue` (legal), `financial_phrasebank` (finance).

---

## License

Apache 2.0 — see `LICENSE`.  
Base model license: [Mistral AI Research License](https://mistral.ai/licenses/MRL-0.1.md).
