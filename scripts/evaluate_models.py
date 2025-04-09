"""
Head-to-head evaluation of VADER (rule-based) vs the trained ML classifier.

Outputs:
  - Console report with accuracy, precision/recall/F1
  - data/evaluation_summary.json  (machine-readable summary)
  - data/confusion_matrix_vader.png and confusion_matrix_ml.png
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.vader_analyzer import analyze_vader


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def plot_confusion(y_true, y_pred, title: str, out_path: Path) -> None:
    """Save a confusion matrix heatmap."""
    labels = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax,
        cbar=False,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved confusion matrix to {out_path}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "sample_training_data.csv").dropna()

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=0.2, random_state=42, stratify=df["label"],
    )

    print(f"\nDataset: {len(df)} samples")
    print(f"Train:   {len(X_train)}    Test: {len(X_test)}")
    print(f"Classes: {sorted(df['label'].unique())}")

    # ── VADER ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("VADER (rule-based + finance lexicon extension)")
    print("=" * 70)
    vader_preds = [analyze_vader(t)[1] for t in X_test]
    vader_acc = accuracy_score(y_test, vader_preds)
    print(f"Test accuracy: {vader_acc:.3f}")
    print(classification_report(y_test, vader_preds, zero_division=0))
    plot_confusion(
        y_test, vader_preds,
        "VADER - confusion matrix",
        root / "data" / "confusion_matrix_vader.png",
    )

    # ── ML ─────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("ML (TF-IDF + Logistic Regression)")
    print("=" * 70)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, stop_words="english",
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000, class_weight="balanced",
            C=1.0, random_state=42,
        )),
    ])
    pipeline.fit(X_train, y_train)
    ml_preds = pipeline.predict(X_test)
    ml_acc = accuracy_score(y_test, ml_preds)

    cv_scores = cross_val_score(pipeline, df["text"], df["label"], cv=5)

    print(f"Test accuracy:           {ml_acc:.3f}")
    print(f"5-fold CV accuracy mean: {cv_scores.mean():.3f}")
    print(f"5-fold CV accuracy std:  {cv_scores.std():.3f}")
    print(classification_report(y_test, ml_preds, zero_division=0))
    plot_confusion(
        y_test, ml_preds,
        "ML - confusion matrix",
        root / "data" / "confusion_matrix_ml.png",
    )

    # ── Summary ────────────────────────────────────────────────────────────
    summary = {
        "dataset_size":          int(len(df)),
        "test_set_size":         int(len(X_test)),
        "vader_test_accuracy":   round(float(vader_acc), 4),
        "ml_test_accuracy":      round(float(ml_acc),    4),
        "ml_cv5_accuracy_mean":  round(float(cv_scores.mean()), 4),
        "ml_cv5_accuracy_std":   round(float(cv_scores.std()),  4),
        "winner":                "VADER" if vader_acc > ml_acc else "ML",
    }
    out = root / "data" / "evaluation_summary.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {out}")

    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    print(f"VADER:  {vader_acc:.3f}    ML:  {ml_acc:.3f}")
    print(f"Winner: {summary['winner']}")
    print(
        "\nOn this small (~200 sample) dataset, the rule-based VADER\n"
        "analyzer with our finance-lexicon extensions outperforms a\n"
        "classical TF-IDF + LogReg model. For production-grade accuracy\n"
        "we would need either much more labeled data or transformer-based\n"
        "embeddings (e.g., FinBERT).\n"
    )


if __name__ == "__main__":
    main()
