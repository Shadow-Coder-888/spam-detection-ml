# spam-detection-ml

A machine learning pipeline that classifies SMS messages as **spam** or **ham** using a Naive Bayes classifier. Built from scratch to understand the end-to-end ML workflow — data cleaning, text preprocessing, vectorization, model training, and evaluation.

---

## How It Works

1. Load a labelled SMS dataset (ham/spam)
2. Clean the text — lowercase, remove punctuation, strip English stopwords
3. Vectorize using **Bag of Words** (`CountVectorizer`)
4. Train a **Multinomial Naive Bayes** model
5. Evaluate with accuracy score and a full classification report

---

## Stack

- **Python**
- **Pandas** — data loading and manipulation
- **NLTK** — stopword removal
- **Scikit-learn** — vectorization, model training, evaluation

---

## Project Structure

```
├── src/
│   └── train.py        Full training pipeline
├── data/
│   └── spam.csv        Labelled SMS dataset (ham/spam)
└── requirements.txt
```

---

## Getting Started

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Run the training pipeline:**
```bash
python src/train.py
```

Output:
```
Accuracy: 0.98xx
              precision    recall  f1-score   support
           0       0.99      0.99      0.99       965
           1       0.96      0.93      0.95       150
```

---

## Dataset

The `data/spam.csv` file contains SMS messages with two columns:

| Column | Description |
|---|---|
| `label` | `ham` (legitimate) or `spam` |
| `text` | Raw SMS message content |

~5,500 messages total — approximately 87% ham, 13% spam.

---

## What I Learned

- Full NLP preprocessing pipeline — lowercasing, punctuation removal, stopword filtering
- Bag of Words vs TF-IDF vectorization and when to use each
- Why Naive Bayes works well for text classification despite its simplicity
- Reading precision/recall/F1 tradeoffs for imbalanced datasets

---

## License

MIT
