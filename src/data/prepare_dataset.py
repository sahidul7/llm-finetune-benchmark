"""
Dataset preparation for LLM fine-tuning.

Loads PubMedQA (or any HuggingFace dataset), formats into
instruction-response pairs, splits, and optionally pushes to Hub.
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional

import yaml
from datasets import load_dataset, DatasetDict, Dataset
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ── Prompt templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a biomedical expert. Answer the medical question based on your knowledge. "
    "Respond with 'yes', 'no', or 'maybe', followed by a concise explanation."
)

def format_instruction(sample: dict) -> str:
    """Format a raw sample into an instruction-tuning prompt."""
    context = " ".join(sample.get("context", {}).get("contexts", []))
    question = sample["question"]
    answer = sample.get("final_decision", "")
    long_answer = sample.get("long_answer", "")

    instruction = f"{question}\n\nContext: {context[:800]}" if context else question
    response = f"{answer}. {long_answer}" if long_answer else answer

    return {
        "text": (
            f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
            f"{instruction} [/INST] {response} </s>"
        ),
        "instruction": instruction,
        "response": response,
        "label": answer,
    }


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_raw_dataset(config: dict) -> DatasetDict:
    """Load dataset from HuggingFace Hub."""
    logger.info(f"Loading dataset: {config['dataset']['name']}")
    ds = load_dataset(
        config["dataset"]["name"],
        config["dataset"].get("subset"),
        trust_remote_code=True,
    )
    logger.info(f"Raw dataset: {ds}")
    return ds


def clean_dataset(ds: DatasetDict, config: dict) -> Dataset:
    """
    Merge all splits into one, deduplicate, remove bad rows.
    Returns a single Dataset ready for re-splitting.
    """
    from datasets import concatenate_datasets

    splits = list(ds.values())
    combined = concatenate_datasets(splits)
    original_len = len(combined)

    # Drop rows missing required fields
    required = [config["dataset"]["text_column"], config["dataset"]["label_column"]]
    combined = combined.filter(
        lambda x: all(x.get(f) not in (None, "", []) for f in required)
    )

    # Remove duplicates by question text
    seen = set()
    def is_unique(example):
        key = example[config["dataset"]["text_column"]]
        if key in seen:
            return False
        seen.add(key)
        return True
    combined = combined.filter(is_unique)

    logger.info(f"After cleaning: {len(combined)} rows (removed {original_len - len(combined)})")
    return combined


def format_dataset(ds: Dataset) -> Dataset:
    """Apply instruction formatting to every sample."""
    return ds.map(format_instruction, remove_columns=ds.column_names, desc="Formatting")


def split_dataset(ds: Dataset, config: dict) -> DatasetDict:
    """Split into train / val / test with no leakage."""
    train_ratio = config["dataset"]["train_split"]
    val_ratio   = config["dataset"]["val_split"]

    # First split off test
    split1 = ds.train_test_split(test_size=1 - train_ratio, seed=42)
    val_test_ratio = val_ratio / (1 - train_ratio)
    split2 = split1["test"].train_test_split(test_size=1 - val_test_ratio, seed=42)

    final = DatasetDict({
        "train":      split1["train"],
        "validation": split2["train"],
        "test":       split2["test"],
    })
    logger.info(f"Split sizes — train: {len(final['train'])}, val: {len(final['validation'])}, test: {len(final['test'])}")
    return final


# ── Tokenization check ────────────────────────────────────────────────────────

def check_token_lengths(ds: DatasetDict, tokenizer, max_length: int = 512):
    """Log how many samples exceed max_length so you can tune it."""
    train_texts = ds["train"]["text"]
    lengths = [len(tokenizer.encode(t)) for t in train_texts[:500]]  # sample 500
    over = sum(1 for l in lengths if l > max_length)
    avg  = sum(lengths) / len(lengths)
    logger.info(f"Token stats (sample of 500) — avg: {avg:.0f}, over {max_length}: {over} ({100*over/len(lengths):.1f}%)")


# ── Main ──────────────────────────────────────────────────────────────────────

def prepare(config_path: str = "config/training_config.yaml") -> DatasetDict:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    raw   = load_raw_dataset(config)
    clean = clean_dataset(raw, config)
    fmt   = format_dataset(clean)
    split = split_dataset(fmt, config)

    # Tokenizer length check
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["base_model"], trust_remote_code=True
    )
    check_token_lengths(split, tokenizer, config["model"]["max_seq_length"])

    # Save locally
    out = Path(config["paths"]["outputs"]) / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    split.save_to_disk(str(out))
    logger.info(f"Dataset saved to {out}")

    # Optionally push to Hub
    if config["dataset"].get("push_to_hub"):
        hub_name = config["dataset"]["hub_dataset_name"]
        logger.info(f"Pushing dataset to Hub: {hub_name}")
        split.push_to_hub(hub_name, private=False)
        logger.info("Dataset pushed.")

    return split


if __name__ == "__main__":
    prepare()
