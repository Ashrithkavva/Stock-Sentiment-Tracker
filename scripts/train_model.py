"""Train the sentiment classification model on labeled data."""
import logging
import sys
from pathlib import Path

# Make project root importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.sentiment_model import train_model


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    training_data = project_root / "data" / "sample_training_data.csv"

    if not training_data.exists():
        print(f"ERROR: Training data not found at {training_data}")
        sys.exit(1)

    _, metrics = train_model(str(training_data))
    print(f"\n[ok] Model trained successfully")
    print(f"     Test accuracy: {metrics['accuracy']:.4f}")
