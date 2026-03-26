"""
predict.py — Load the fine-tuned model and run inference on custom text.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
MODEL_DIR   = "./models/bert-agnews"


class NewsClassifier:
    """Thin wrapper around the fine-tuned BERT model for inference."""

    def __init__(self, model_dir: str = MODEL_DIR):
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model     = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded on {self.device}")

    def predict(self, text: str):
        """Return predicted label and per-class probabilities."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = F.softmax(logits, dim=-1).squeeze().cpu().tolist()
        label_idx = int(torch.argmax(logits, dim=-1))

        return {
            "label": LABEL_NAMES[label_idx],
            "label_id": label_idx,
            "confidence": round(probs[label_idx], 4),
            "scores": {l: round(p, 4) for l, p in zip(LABEL_NAMES, probs)},
        }

    def predict_batch(self, texts: list[str]):
        return [self.predict(t) for t in texts]


# ─────────────────────────────────────────────
# Quick CLI test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    sample_headlines = [
        "NASA launches new telescope to study distant galaxies",
        "Stock markets rally as Fed holds interest rates steady",
        "Champions League: Real Madrid defeats Bayern Munich",
        "World leaders gather for climate summit in Geneva",
    ]

    clf = NewsClassifier()
    print("\n── Predictions ──────────────────────────────")
    for headline in sample_headlines:
        result = clf.predict(headline)
        bar = "█" * int(result["confidence"] * 20)
        print(f"\n  '{headline[:60]}…'" if len(headline) > 60 else f"\n  '{headline}'")
        print(f"  ➜  {result['label']}  ({result['confidence']*100:.1f}%)  {bar}")
        for lbl, score in result["scores"].items():
            print(f"     {lbl:<12} {score:.4f}")
