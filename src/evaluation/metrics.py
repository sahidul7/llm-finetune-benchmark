"""
Evaluation metrics for fine-tuned LLM benchmarking.
Computes accuracy, F1, ROUGE-L, and BLEU on the held-out test set.
"""

import re
import logging
from typing import List, Dict, Any

import numpy as np
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


# ── Label extraction ──────────────────────────────────────────────────────────

LABEL_PATTERN = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)

def extract_label(text: str) -> str:
    """Pull first yes/no/maybe from model output. Falls back to 'maybe'."""
    match = LABEL_PATTERN.search(text)
    return match.group(1).lower() if match else "maybe"


# ── Classification metrics ────────────────────────────────────────────────────

def classification_metrics(
    preds: List[str],
    labels: List[str],
    label_set: List[str] = ["yes", "no", "maybe"],
) -> Dict[str, Any]:
    """Accuracy + macro F1 for label-based answers."""
    pred_labels  = [extract_label(p) for p in preds]
    true_labels  = [l.lower().strip() for l in labels]

    acc = accuracy_score(true_labels, pred_labels)
    f1  = f1_score(true_labels, pred_labels, labels=label_set, average="macro", zero_division=0)

    report = classification_report(
        true_labels, pred_labels, labels=label_set, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(true_labels, pred_labels, labels=label_set).tolist()

    return {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1, 4),
        "per_class": report,
        "confusion_matrix": cm,
        "label_set": label_set,
    }


# ── Generation metrics ────────────────────────────────────────────────────────

def rouge_metrics(preds: List[str], references: List[str]) -> Dict[str, float]:
    """ROUGE-1, ROUGE-2, ROUGE-L on free-text responses."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = {"rouge1": [], "rouge2": [], "rougeL": []}

    for pred, ref in zip(preds, references):
        result = scorer.score(ref, pred)
        for key in scores:
            scores[key].append(result[key].fmeasure)

    return {k: round(float(np.mean(v)), 4) for k, v in scores.items()}


def bleu_metric(preds: List[str], references: List[str]) -> float:
    """Corpus-level BLEU with smoothing."""
    smooth = SmoothingFunction().method1
    scores = []
    for pred, ref in zip(preds, references):
        pred_tokens = pred.split()
        ref_tokens  = [ref.split()]
        if pred_tokens:
            scores.append(sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smooth))
    return round(float(np.mean(scores)), 4) if scores else 0.0


# ── Combined ──────────────────────────────────────────────────────────────────

def compute_all_metrics(
    preds: List[str],
    labels: List[str],
    references: List[str],
) -> Dict[str, Any]:
    """
    Run all metrics in one call.

    Args:
        preds:      Raw model output strings
        labels:     Ground truth labels (yes/no/maybe)
        references: Ground truth long-form answers for ROUGE/BLEU
    """
    clf   = classification_metrics(preds, labels)
    rouge = rouge_metrics(preds, references)
    bleu  = bleu_metric(preds, references)

    return {
        **clf,
        **rouge,
        "bleu": bleu,
    }


def format_results_table(base: Dict, finetuned: Dict) -> str:
    """Pretty-print comparison table for README / model card."""
    rows = [
        ("Accuracy",  base["accuracy"],  finetuned["accuracy"]),
        ("F1 Macro",  base["f1_macro"],  finetuned["f1_macro"]),
        ("ROUGE-L",   base["rougeL"],    finetuned["rougeL"]),
        ("ROUGE-1",   base["rouge1"],    finetuned["rouge1"]),
        ("BLEU",      base["bleu"],      finetuned["bleu"]),
    ]

    lines = [
        "| Metric     | Base model | Fine-tuned | Delta   |",
        "|------------|------------|------------|---------|",
    ]
    for name, b, ft in rows:
        delta = ft - b
        sign  = "+" if delta >= 0 else ""
        lines.append(f"| {name:<10} | {b:.4f}     | {ft:.4f}     | {sign}{delta:.4f} |")

    return "\n".join(lines)
