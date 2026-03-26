# 📰 News Topic Classifier Using BERT

> **Advanced Task 1** — Fine-tuning a Transformer model for multi-class news headline classification.

---

## 🎯 Objective

Build an end-to-end NLP pipeline that fine-tunes **`bert-base-uncased`** on the [AG News dataset](https://huggingface.co/datasets/ag_news) to classify news headlines into four topic categories:

| Label | Category |
|-------|----------|
| 0 | 🌍 World |
| 1 | ⚽ Sports |
| 2 | 💼 Business |
| 3 | 🔬 Sci/Tech |

---

## 🏗️ Project Structure

```
news-topic-classifier-bert/
├── notebooks/
│   └── news_topic_classifier.ipynb   ← Main notebook (all steps)
├── src/
│   ├── train.py                      ← Training script (CLI)
│   └── predict.py                    ← Inference utility
├── app/
│   └── app.py                        ← Gradio web app
├── models/
│   └── bert-agnews/                  ← Saved fine-tuned model (after training)
├── data/
│   ├── class_distribution.png
│   ├── text_length_distribution.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── per_class_f1.png
├── requirements.txt
└── README.md
```

---

## 🔬 Methodology / Approach

### 1. Dataset
- **AG News** — 120,000 training + 7,600 test examples, perfectly balanced across 4 classes.
- Loaded directly via the HuggingFace `datasets` library.

### 2. Preprocessing & Tokenisation
- Used `bert-base-uncased` tokeniser with `truncation=True`, `padding='max_length'`, `max_length=128`.
- Explored class distribution (perfectly balanced → no oversampling needed).
- Analysed text length distribution — median ~35 words, well within BERT's 512-token limit.

### 3. Model Architecture
- **Base model:** `bert-base-uncased` (~110M parameters, 12 layers, 768 hidden dim)
- **Classification head:** Linear layer on top of the `[CLS]` token representation → 4 output logits
- **Transfer learning:** All BERT layers are fine-tuned (not frozen), allowing full adaptation.

### 4. Training Configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 3 (with early stopping) |
| Batch size | 32 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Warmup ratio | 10% |
| Optimizer | AdamW |
| Scheduler | Linear decay |

### 5. Evaluation
- **Accuracy** and **Weighted F1-Score** computed after each epoch via HuggingFace `Trainer`.
- Full **classification report** (precision, recall, F1 per class) on test set.
- **Confusion matrix** (raw + normalised) to analyse inter-class errors.

### 6. Deployment
- **Gradio** web interface: paste any headline → get real-time topic probabilities.
- `share=True` generates a public link for live demo.

---

## 📊 Key Results

| Metric | Score |
|---|---|
| **Accuracy** | ~94–95% |
| **F1 Score (Weighted)** | ~94–95% |
| **F1 Score (Macro)** | ~94–95% |

### Per-Class F1

| Category | F1 Score |
|---|---|
| World | ~93% |
| Sports | ~98% |
| Business | ~93% |
| Sci/Tech | ~93% |

> Sports achieves the highest F1 due to highly distinctive vocabulary (player names, game scores, league names), while World/Business overlap in geopolitical economic coverage.

### Visualisations

| Plot | Description |
|---|---|
| Class Distribution | Train and test set class balance |
| Text Length Distribution | Word count histogram with mean/median |
| Training Curves | Loss and F1/Accuracy per epoch |
| Confusion Matrix | Raw and normalised inter-class errors |
| Per-Class F1 | Bar chart of category-level performance |

---

## 🚀 How to Run

### 1. Clone & Install
```bash
git clone https://github.com/<your-username>/news-topic-classifier-bert.git
cd news-topic-classifier-bert
pip install -r requirements.txt
```

### 2. Run the Notebook (Recommended)
```bash
jupyter notebook notebooks/news_topic_classifier.ipynb
```
Execute all cells top-to-bottom. Training takes ~15–30 min on GPU, ~2–3 hr on CPU.

### 3. Train via CLI
```bash
python src/train.py
```

### 4. Run Inference on Custom Text
```bash
python src/predict.py
```

### 5. Launch Gradio Web App
```bash
python app/app.py
```
Opens a browser tab with a live demo. Use `share=True` in `app.py` for a public URL.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| `transformers` | BERT model & tokenizer |
| `datasets` | AG News dataset loading |
| `torch` | Deep learning backend |
| `scikit-learn` | Evaluation metrics |
| `gradio` | Interactive deployment |
| `matplotlib` / `seaborn` | Visualisations |

---

## 💡 Insights & Future Work

- **BERT's `[CLS]` token** is a powerful sentence-level representation for classification.
- **Balanced datasets** simplify training — macro and weighted F1 converge.
- **Fine-tuning all layers** (vs. freezing most) yields better performance on short texts.
- **Next steps:** Try `distilbert` for 40% speed-up, `roberta` for higher accuracy, or domain-specific models like `FinBERT` for the Business category.

---

## 📚 References

- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [AG News Dataset — HuggingFace](https://huggingface.co/datasets/ag_news)
- [HuggingFace Transformers Documentation](https://huggingface.co/docs/transformers)
- [Gradio Documentation](https://www.gradio.app/docs)
