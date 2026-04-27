"""
Benchmark evaluation script.

Runs both the base model and fine-tuned model on the held-out test set,
computes all metrics, prints a comparison table, and saves results to JSON.

Run:
    python src/evaluation/evaluate.py --config config/training_config.yaml
"""

import os
import json
import time
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import yaml
import torch
import wandb
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from src.evaluation.metrics import compute_all_metrics, format_results_table

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ── Inference helpers ─────────────────────────────────────────────────────────

def build_pipeline(model_path: str, tokenizer_path: str = None):
    """Build a text-generation pipeline for a given model path."""
    tok_path = tokenizer_path or model_path
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=128,
        temperature=0.1,
        do_sample=False,
        repetition_penalty=1.1,
    )
    return pipe


def run_inference(pipe, prompts: List[str], batch_size: int = 8) -> Tuple[List[str], float]:
    """
    Run batched inference. Returns (predictions, avg_latency_ms).
    """
    predictions = []
    latencies   = []

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        t0 = time.perf_counter()
        outputs = pipe(batch, batch_size=batch_size)
        elapsed = (time.perf_counter() - t0) / len(batch) * 1000  # ms per sample

        for out in outputs:
            generated = out[0]["generated_text"]
            # Strip the prompt — keep only the new part
            predictions.append(generated.split("[/INST]")[-1].strip())

        latencies.append(elapsed)
        logger.info(f"Batch {i//batch_size + 1}: {elapsed:.1f} ms/sample")

    avg_latency = sum(latencies) / len(latencies)
    return predictions, avg_latency


# ── Test set loading ──────────────────────────────────────────────────────────

def load_test_data(config: dict) -> Tuple[List[str], List[str], List[str]]:
    """
    Returns (prompts, labels, references) from the saved test split.
    """
    dataset_path = Path(config["paths"]["outputs"]) / "dataset"
    ds = load_from_disk(str(dataset_path))["test"]

    prompts    = ds["instruction"]
    labels     = ds["label"]
    references = ds["response"]

    logger.info(f"Test set size: {len(prompts)}")
    return prompts, labels, references


def wrap_as_prompt(instruction: str) -> str:
    """Wrap instruction in the same template used during training."""
    system = (
        "You are a biomedical expert. Answer the medical question based on your knowledge. "
        "Respond with 'yes', 'no', or 'maybe', followed by a concise explanation."
    )
    return f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{instruction} [/INST]"


# ── Main evaluation ───────────────────────────────────────────────────────────

def evaluate(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    out_dir = Path(config["paths"]["outputs"])
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts, labels, references = load_test_data(config)
    formatted_prompts = [wrap_as_prompt(p) for p in prompts]

    results = {}

    # ── 1. Base model ──────────────────────────────────────────────────────
    logger.info("Evaluating BASE model...")
    base_pipe = build_pipeline(config["model"]["base_model"])
    base_preds, base_latency = run_inference(base_pipe, formatted_prompts)
    base_metrics = compute_all_metrics(base_preds, labels, references)
    base_metrics["avg_latency_ms"] = round(base_latency, 2)
    results["base_model"] = base_metrics
    logger.info(f"Base — Accuracy: {base_metrics['accuracy']:.4f}, F1: {base_metrics['f1_macro']:.4f}")

    del base_pipe
    torch.cuda.empty_cache()

    # ── 2. Fine-tuned model ────────────────────────────────────────────────
    ft_path = Path(config["paths"]["final_model"]) / "merged"
    logger.info(f"Evaluating FINE-TUNED model from {ft_path}...")
    ft_pipe = build_pipeline(str(ft_path))
    ft_preds, ft_latency = run_inference(ft_pipe, formatted_prompts)
    ft_metrics = compute_all_metrics(ft_preds, labels, references)
    ft_metrics["avg_latency_ms"] = round(ft_latency, 2)
    results["fine_tuned"] = ft_metrics
    logger.info(f"Fine-tuned — Accuracy: {ft_metrics['accuracy']:.4f}, F1: {ft_metrics['f1_macro']:.4f}")

    del ft_pipe
    torch.cuda.empty_cache()

    # ── 3. Print comparison ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    print(format_results_table(base_metrics, ft_metrics))
    delta_acc = ft_metrics["accuracy"] - base_metrics["accuracy"]
    delta_f1  = ft_metrics["f1_macro"] - base_metrics["f1_macro"]
    print(f"\nAccuracy delta: {delta_acc:+.4f} ({delta_acc*100:+.2f}%)")
    print(f"F1 delta:       {delta_f1:+.4f} ({delta_f1*100:+.2f}%)")
    print("="*60 + "\n")

    # ── 4. Save to JSON ────────────────────────────────────────────────────
    results_path = Path(config["paths"]["benchmark_results"])
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved to {results_path}")

    # ── 5. Log to W&B ──────────────────────────────────────────────────────
    if config["training"]["report_to"] == "wandb":
        wandb.init(project="llm-finetune-benchmark", name="benchmark-eval")
        wandb.log({
            "base/accuracy":    base_metrics["accuracy"],
            "base/f1_macro":    base_metrics["f1_macro"],
            "base/rouge_l":     base_metrics["rougeL"],
            "ft/accuracy":      ft_metrics["accuracy"],
            "ft/f1_macro":      ft_metrics["f1_macro"],
            "ft/rouge_l":       ft_metrics["rougeL"],
            "delta/accuracy":   delta_acc,
            "delta/f1_macro":   delta_f1,
        })
        wandb.finish()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/training_config.yaml")
    args = parser.parse_args()
    evaluate(args.config)
