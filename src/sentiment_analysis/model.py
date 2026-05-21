from joblib import dump, load
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator


def build_pipeline() -> Pipeline:
    """Build a text classification pipeline for sentiment analysis."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    solver="saga",
                    max_iter=1000,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_pipeline(pipeline: Pipeline, X_train, y_train) -> Pipeline:
    """Train the provided pipeline on text and label data."""
    return pipeline.fit(X_train, y_train)


def evaluate_pipeline(pipeline: Pipeline, X, y) -> dict[str, object]:
    """Evaluate the trained pipeline and return metrics."""
    y_pred = pipeline.predict(X)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "report": classification_report(y, y_pred, target_names=["negative", "positive"], zero_division=0),
    }


def save_pipeline(pipeline: BaseEstimator, path: str) -> None:
    """Save the trained pipeline to disk."""
    dump(pipeline, path)


def load_pipeline(path: str) -> BaseEstimator:
    """Load a saved pipeline from disk."""
    return load(path)


def predict_sentiment(pipeline: Pipeline, texts: list[str]) -> list[str]:
    """Predict sentiment labels for a list of raw review texts."""
    labels = pipeline.predict(texts)
    return ["positive" if label == 1 else "negative" for label in labels]
