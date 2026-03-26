"""
app.py — Gradio web app for the fine-tuned BERT News Classifier.

Run:
    python app.py
"""

import torch
import torch.nn.functional as F
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
MODEL_DIR   = "./models/bert-agnews"   # path to saved fine-tuned model
MAX_LENGTH  = 128
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
LABEL_EMOJI = {"World": "🌍", "Sports": "⚽", "Business": "💼", "Sci/Tech": "🔬"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
# Load model once at startup
# ─────────────────────────────────────────────
print(f"Loading model from {MODEL_DIR} on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)
model.eval()
print("Model ready ✅")


# ─────────────────────────────────────────────
# Inference function
# ─────────────────────────────────────────────
def classify(headline: str):
    """Classify a news headline and return per-class probabilities."""
    headline = headline.strip()
    if not headline:
        return {f"{LABEL_EMOJI[l]} {l}": 0.0 for l in LABEL_NAMES}

    inputs = tokenizer(
        headline,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = F.softmax(logits, dim=-1).squeeze().cpu().tolist()
    return {f"{LABEL_EMOJI[l]} {l}": round(p, 4) for l, p in zip(LABEL_NAMES, probs)}


# ─────────────────────────────────────────────
# Gradio Interface
# ─────────────────────────────────────────────
demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(
        lines=3,
        placeholder="Paste or type a news headline here…",
        label="📰 News Headline",
    ),
    outputs=gr.Label(
        num_top_classes=4,
        label="Topic Probabilities",
    ),
    title="📰 News Topic Classifier — BERT",
    description=(
        "Fine-tuned `bert-base-uncased` on the AG News dataset.\n"
        "Classifies headlines into **World · Sports · Business · Sci/Tech**."
    ),
    examples=[
        ["NASA launches new telescope to study distant galaxies"],
        ["Stock markets rally as Fed holds interest rates steady"],
        ["Champions League: Real Madrid defeats Bayern Munich 3-1"],
        ["World leaders gather for UN climate summit in Geneva"],
        ["Apple unveils new M4 chip with neural engine upgrades"],
        ["Serena Williams announces comeback after two-year retirement"],
    ],
    theme=gr.themes.Soft(primary_hue="blue"),
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch(share=True)   # share=True generates a public link
