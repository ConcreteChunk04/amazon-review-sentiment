# Amazon Product Review Sentiment Analysis

A complete, runnable NLP project that predicts whether a product review is
**positive** or **negative**. Built as a learn-by-reading tutorial — every
function in `sentiment_analysis.py` is commented like a lesson.

## What it does

Takes raw review text and runs the full machine-learning pipeline:

```
raw text  →  cleaning  →  TF-IDF features  →  Logistic Regression  →  evaluation
```

## Results (from the included run)

| Metric | Score |
|---|---|
| Accuracy | ~0.90 |
| ROC-AUC | ~0.93 |

It also prints the words most predictive of each sentiment (model
interpretability) and saves two charts: `confusion_matrix.png` and
`roc_curve.png`.

## How to run

```bash
pip install scikit-learn pandas numpy matplotlib
python sentiment_analysis.py
```

Runs in seconds, no internet needed — it generates realistic synthetic
reviews (with mixed-signal phrasing and 5% label noise so accuracy stays
believable, never a fake 100%).

## Read it in this order

1. `make_dataset()` — where the data comes from
2. `build_pipeline()` — how text becomes numbers, then the model
3. `evaluate()` — how we measure success (and why accuracy alone lies)
4. `main()` — glues it together

## The one sentence to remember

> Convert text to TF-IDF vectors, train a strong simple baseline first, and
> always report more than accuracy.

## Extensions — make it real

Swap the synthetic data for the **real Amazon Reviews dataset** in ~5 lines.
Download from Kaggle ("Amazon Product Reviews") or Hugging Face
(`amazon_polarity`), then replace `make_dataset()` with:

```python
df = pd.read_csv("amazon_reviews.csv")          # your downloaded file
df = df.rename(columns={"text": "review", "sentiment": "label"})
df = df[["review", "label"]].dropna()
```

Everything else works unchanged. Further upgrades to mention in your SOP:

- **Bigger model:** swap Logistic Regression for `LinearSVC` or a fine-tuned
  `DistilBERT` (Hugging Face `transformers`) and compare.
- **3 classes:** add a "neutral" label for 3-star reviews.
- **Aspect-based:** detect sentiment per aspect (price, quality, shipping).
- **Class imbalance:** real review data skews positive — handle with
  `class_weight="balanced"`.

## Talking points for interviews / SOP

- Why TF-IDF over raw word counts (down-weights common words)
- Why bigrams matter ("not good" vs "good")
- Why a confusion matrix beats accuracy on imbalanced data
- What ROC-AUC measures (ranking quality, threshold-independent)
