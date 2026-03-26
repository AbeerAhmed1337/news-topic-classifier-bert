"""
train.py — Fine-tune BERT on AG News dataset
"""

import os
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
import json

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
MODEL_CHECKPOINT = "bert-base-uncased"
OUTPUT_DIR       = "./models/bert-agnews"
MAX_LENGTH       = 128
BATCH_SIZE       = 32
EPOCHS           = 3
LEARNING_RATE    = 2e-5
SEED             = 42

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

# ─────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────
def load_ag_news():
    print("📥 Loading AG News dataset from Hugging Face …")
    dataset = load_dataset("ag_news")
    print(f"   Train samples : {len(dataset['train'])}")
    print(f"   Test  samples : {len(dataset['test'])}")
    return dataset


# ─────────────────────────────────────────────
# 2. Tokenise
# ─────────────────────────────────────────────
def tokenize_dataset(dataset, tokenizer):
    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    print("🔤 Tokenising …")
    tokenized = dataset.map(tokenize_fn, batched=True, batch_size=1000)
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "token_type_ids", "labels"],
    )
    return tokenized


# ─────────────────────────────────────────────
# 3. Metrics
# ─────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc   = accuracy_score(labels, preds)
    f1    = f1_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1": f1}


# ─────────────────────────────────────────────
# 4. Train
# ─────────────────────────────────────────────
def train(tokenized_dataset, tokenizer):
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=len(LABEL_NAMES),
        id2label={i: l for i, l in enumerate(LABEL_NAMES)},
        label2id={l: i for i, l in enumerate(LABEL_NAMES)},
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=100,
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("🚀 Starting training …")
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ Model saved to {OUTPUT_DIR}")
    return trainer


# ─────────────────────────────────────────────
# 5. Evaluate
# ─────────────────────────────────────────────
def evaluate(trainer, tokenized_dataset):
    print("\n📊 Evaluating on test set …")
    preds_output = trainer.predict(tokenized_dataset["test"])
    preds  = np.argmax(preds_output.predictions, axis=-1)
    labels = preds_output.label_ids

    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average="weighted")

    print(f"\n  Accuracy : {acc:.4f}")
    print(f"  F1 Score : {f1:.4f}\n")
    print(classification_report(labels, preds, target_names=LABEL_NAMES))

    results = {"accuracy": acc, "f1_weighted": f1}
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(f"{OUTPUT_DIR}/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    torch.manual_seed(SEED)

    tokenizer          = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    dataset            = load_ag_news()
    tokenized_dataset  = tokenize_dataset(dataset, tokenizer)
    trainer            = train(tokenized_dataset, tokenizer)
    results            = evaluate(trainer, tokenized_dataset)

    print("\n🎉 Training complete!")
    print(json.dumps(results, indent=2))
