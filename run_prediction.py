import argparse
import os
import sys

sys.path.insert(0, os.path.abspath("src"))

from sentiment_analysis.model import load_pipeline, predict_sentiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict sentiment for an IMDb movie review.")
    parser.add_argument(
        "--review",
        required=True,
        help="Raw movie review text to classify.",
    )
    parser.add_argument(
        "--model-path",
        default="models/movie_review_pipeline.joblib",
        help="Path to the saved model pipeline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = load_pipeline(args.model_path)
    label = predict_sentiment(pipeline, [args.review])[0]
    print(label)


if __name__ == "__main__":
    main()
