"""
ML-based sentiment classifier.

Trains a TF-IDF + Logistic Regression pipeline on labeled finance/social
text. Acts as a complement to VADER: VADER uses fixed lexicon rules;
this model learns from data and can pick up patterns VADER misses.

Workflow:
    python scripts/train_model.py    # produces models/sentiment_pipeline.pkl
    # SentimentClassifier() then loads it automatically
"""
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "sentiment_pipeline.pkl"


def train_model(
    training_csv: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[Pipeline, Dict]:
    """
    Train a TF-IDF + Logistic Regression pipeline and persist it.

    Expected CSV columns: text, label where label is in
    {POSITIVE, NEGATIVE, NEUTRAL}.
    """
    df = pd.read_csv(training_csv)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)

    logger.info(f"Loaded {len(df)} training samples")
    logger.info(f"Label distribution:\n{df['label'].value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            min_df=2,
            stop_words="english",
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=random_state,
        )),
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    logger.info(f"Test accuracy: {accuracy:.4f}")
    logger.info(f"Classification report:\n{report}")

    joblib.dump(pipeline, MODEL_PATH)
    logger.info(f"Model saved to {MODEL_PATH}")

    return pipeline, {"accuracy": accuracy, "report": report}


class SentimentClassifier:
    """Loads the trained pipeline on first use and exposes a simple predict()."""

    def __init__(self, model_path: Optional[Path] = None):
        path = model_path or MODEL_PATH
        if not path.exists():
            self.pipeline: Optional[Pipeline] = None
            logger.warning(
                f"No trained model at {path}. "
                "Run `python scripts/train_model.py` to create one. "
                "ML predictions will be skipped until then."
            )
        else:
            self.pipeline = joblib.load(path)
            logger.info(f"Loaded sentiment model from {path}")

    def predict(self, text: str) -> Tuple[Optional[float], Optional[str]]:
        """Return (confidence, label), or (None, None) if no model loaded."""
        if self.pipeline is None or not text or not text.strip():
            return None, None

        label = self.pipeline.predict([text])[0]
        proba = self.pipeline.predict_proba([text])[0]
        confidence = float(max(proba))
        return round(confidence, 4), label
