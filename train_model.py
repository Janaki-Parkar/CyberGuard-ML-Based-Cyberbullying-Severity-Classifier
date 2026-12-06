
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from text_preprocessing import normalize_text


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "training_data.csv"
MODEL_PATH = BASE_DIR / "moderation_model.joblib"
LABELS = {"SAFE", "MILD", "MODERATE", "SEVERE"}


def build_pipeline() -> Pipeline:
    features = FeatureUnion([("word", TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize_text, analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)),])
    return Pipeline([("features", features),("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),])

def _train_model() -> int:
    if not DATA_PATH.exists():
        print(f"Dataset not found: {DATA_PATH}")
        return 1
    data = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"])
    data["text"] = data["text"].astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.strip().str.upper()
    data = data[data["text"] != ""]
    unknown = sorted(set(data["label"]) - LABELS)
    if unknown:
        print(f"Unknown labels: {unknown}. Use only: {sorted(LABELS)}")
        return 1
    counts = data["label"].value_counts()
    missing = sorted(LABELS - set(counts.index))
    if missing:
        print(f"Add examples for every class before training. Missing: {missing}")
        return 1
    if counts.min() < 4:
        print("Add at least 4 examples per class for this demonstration split; more reviewed examples are strongly recommended.")
        return 1

    x_train, x_test, y_train, y_test = train_test_split(data["text"], data["label"], test_size=0.25, random_state=42, stratify=data["label"])

    model = build_pipeline()
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    print("Held-out evaluation (small datasets produce unstable metrics):")
    print(classification_report(y_test, predicted, labels=sorted(LABELS), zero_division=0))
    print("Confusion matrix; label order:", sorted(LABELS))
    print(confusion_matrix(y_test, predicted, labels=sorted(LABELS)))

    model.fit(data["text"], data["label"])
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print("The app will load it on its next start.")
    return 0


def main() -> int:
    try:
        return _train_model()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Training could not finish: {exc}")
        return 1
    except Exception as exc:
        print(f"Unexpected training error ({type(exc).__name__}): {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
