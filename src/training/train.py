"""
QLoRA fine-tuning script using PEFT + TRL.

Run:
    python src/training/train.py --config config/training_config.yaml

Tracks experiments with Weights & Biases.
Pushes best checkpoint + merged model to HuggingFace Hub.
"""

import os
import sys
import logging
import argparse
from pathlib import Path

import yaml
import torch
import wandb
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    EarlyStoppingCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from trl import SFTTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_tokenizer(model_name: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(config: dict) -> AutoModelForCausalLM:
    qcfg = config["quantization"]
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=qcfg["load_in_4bit"],
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, qcfg["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=qcfg["bnb_4bit_use_double_quant"],
    )
    model = AutoModelForCausalLM.from_pretrained(
        config["model"]["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    return model


def apply_lora(model, config: dict):
    model = prepare_model_for_kbit_training(model)
    lora_cfg = config["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model, peft_config


# ── Training ──────────────────────────────────────────────────────────────────

def build_training_args(config: dict) -> TrainingArguments:
    tcfg = config["training"]
    return TrainingArguments(
        output_dir=config["paths"]["checkpoints"],
        num_train_epochs=tcfg["num_train_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tcfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
        warmup_ratio=tcfg["warmup_ratio"],
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        fp16=tcfg["fp16"],
        bf16=tcfg["bf16"],
        max_grad_norm=tcfg["max_grad_norm"],
        logging_steps=tcfg["logging_steps"],
        evaluation_strategy="steps",
        eval_steps=tcfg["eval_steps"],
        save_strategy="steps",
        save_steps=tcfg["save_steps"],
        save_total_limit=tcfg["save_total_limit"],
        load_best_model_at_end=tcfg["load_best_model_at_end"],
        metric_for_best_model=tcfg["metric_for_best_model"],
        report_to=tcfg["report_to"],
        run_name=tcfg["run_name"],
        push_to_hub=config["hub"]["push_to_hub"],
        hub_model_id=config["hub"]["hub_model_id"],
        hub_strategy=config["hub"]["hub_strategy"],
        group_by_length=True,
    )


def train(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Init W&B
    if config["training"]["report_to"] == "wandb":
        wandb.init(
            project="llm-finetune-benchmark",
            name=config["training"]["run_name"],
            config={
                "base_model":  config["model"]["base_model"],
                "lora_r":      config["lora"]["r"],
                "lora_alpha":  config["lora"]["lora_alpha"],
                "epochs":      config["training"]["num_train_epochs"],
                "lr":          config["training"]["learning_rate"],
                "batch_size":  config["training"]["per_device_train_batch_size"],
                "dataset":     config["dataset"]["name"],
            },
        )

    # Load dataset (run prepare_dataset.py first)
    dataset_path = Path(config["paths"]["outputs"]) / "dataset"
    if not dataset_path.exists():
        logger.info("Dataset not found locally — running prepare_dataset...")
        from src.data.prepare_dataset import prepare
        prepare(config_path)

    dataset = load_from_disk(str(dataset_path))
    logger.info(f"Loaded dataset: {dataset}")

    tokenizer = load_tokenizer(config["model"]["base_model"])
    model     = load_model(config)
    model, peft_config = apply_lora(model, config)

    training_args = build_training_args(config)

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=config["model"]["max_seq_length"],
        tokenizer=tokenizer,
        args=training_args,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    logger.info("Starting training...")
    trainer.train()

    # Save best model (LoRA adapters)
    adapter_path = Path(config["paths"]["final_model"]) / "adapter"
    adapter_path.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    logger.info(f"Adapter saved to {adapter_path}")

    # Merge and save full model
    logger.info("Merging LoRA weights into base model...")
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(
        config["model"]["base_model"],
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    merged = PeftModel.from_pretrained(base, str(adapter_path))
    merged = merged.merge_and_unload()

    merged_path = Path(config["paths"]["final_model"]) / "merged"
    merged_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_path))
    tokenizer.save_pretrained(str(merged_path))
    logger.info(f"Merged model saved to {merged_path}")

    if config["hub"]["push_to_hub"]:
        merged.push_to_hub(config["hub"]["hub_model_id"])
        tokenizer.push_to_hub(config["hub"]["hub_model_id"])
        logger.info(f"Model pushed to Hub: {config['hub']['hub_model_id']}")

    if config["training"]["report_to"] == "wandb":
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/training_config.yaml")
    args = parser.parse_args()
    train(args.config)
