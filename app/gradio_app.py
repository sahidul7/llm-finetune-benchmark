"""
Gradio demo app — deploy this on HuggingFace Spaces.

Usage:
    python app/gradio_app.py

Or set HF_MODEL_ID env var to load directly from Hub:
    HF_MODEL_ID=your-username/mistral-7b-pubmedqa python app/gradio_app.py
"""

import os
import json
import logging
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_ID = os.getenv("HF_MODEL_ID", "./outputs/final_model/merged")
BENCHMARK_PATH = "./outputs/benchmark_results.json"

SYSTEM_PROMPT = (
    "You are a biomedical expert. Answer the medical question based on your knowledge. "
    "Respond with 'yes', 'no', or 'maybe', followed by a concise explanation."
)

EXAMPLES = [
    ["Does this gene mutation increase cancer risk?", "BRCA1 mutation carriers show higher incidence of breast and ovarian cancers in clinical studies."],
    ["Is metformin effective for type 2 diabetes?", "Multiple RCTs show HbA1c reduction of 1-2% with metformin monotherapy in T2D patients."],
    ["Can aspirin prevent cardiovascular events?", "Meta-analyses of aspirin use in primary prevention show mixed results with bleeding risk."],
    ["Is this antibiotic effective against MRSA?", "Vancomycin maintains efficacy against most MRSA strains with MIC ≤2 μg/mL."],
]


# ── Load model ────────────────────────────────────────────────────────────────

logger.info(f"Loading model: {MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
    trust_remote_code=True,
)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=256,
    temperature=0.1,
    do_sample=False,
    repetition_penalty=1.1,
)
logger.info("Model ready.")


# ── Load benchmark results ────────────────────────────────────────────────────

def load_benchmark_summary() -> str:
    if not Path(BENCHMARK_PATH).exists():
        return "Benchmark results not yet generated. Run `python src/evaluation/evaluate.py` first."

    with open(BENCHMARK_PATH) as f:
        res = json.load(f)

    base = res.get("base_model", {})
    ft   = res.get("fine_tuned", {})

    lines = [
        "### Benchmark results (held-out test set)",
        "",
        "| Metric | Base model | Fine-tuned | Delta |",
        "|--------|-----------|------------|-------|",
    ]
    metrics = [
        ("Accuracy", "accuracy"),
        ("F1 Macro", "f1_macro"),
        ("ROUGE-L",  "rougeL"),
        ("BLEU",     "bleu"),
    ]
    for label, key in metrics:
        b  = base.get(key, 0)
        ft_val = ft.get(key, 0)
        d  = ft_val - b
        lines.append(f"| {label} | {b:.4f} | {ft_val:.4f} | {'+' if d>=0 else ''}{d:.4f} |")

    return "\n".join(lines)


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(question: str, context: str) -> str:
    if not question.strip():
        return "Please enter a question."

    instruction = f"{question}\n\nContext: {context[:600]}" if context.strip() else question
    prompt = (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"{instruction} [/INST]"
    )

    output = pipe(prompt)[0]["generated_text"]
    answer = output.split("[/INST]")[-1].strip()
    return answer


# ── UI ────────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Medical QA — Fine-tuned Mistral 7B") as demo:
    gr.Markdown("# Medical QA — Fine-tuned Mistral 7B")
    gr.Markdown(
        "Domain-tuned on PubMedQA using QLoRA (LoRA r=16). "
        "Ask a yes/no/maybe medical question with optional context."
    )

    with gr.Row():
        with gr.Column(scale=2):
            question_box = gr.Textbox(
                label="Medical question",
                placeholder="Does elevated homocysteine increase stroke risk?",
                lines=2,
            )
            context_box = gr.Textbox(
                label="Context / abstract (optional)",
                placeholder="Paste relevant abstract or leave blank...",
                lines=4,
            )
            submit_btn = gr.Button("Ask", variant="primary")
            answer_box = gr.Textbox(label="Model answer", lines=4, interactive=False)

            gr.Examples(
                examples=EXAMPLES,
                inputs=[question_box, context_box],
                label="Try an example",
            )

        with gr.Column(scale=1):
            gr.Markdown(load_benchmark_summary())
            gr.Markdown(
                "**Model:** [HuggingFace Hub](https://huggingface.co)\n\n"
                "**W&B Report:** [View experiments](https://wandb.ai)\n\n"
                "**GitHub:** [Source code](https://github.com)"
            )

    submit_btn.click(fn=predict, inputs=[question_box, context_box], outputs=answer_box)
    question_box.submit(fn=predict, inputs=[question_box, context_box], outputs=answer_box)


if __name__ == "__main__":
    demo.launch(share=True)
