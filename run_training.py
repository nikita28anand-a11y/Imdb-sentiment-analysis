import argparse
import os
import sys

sys.path.insert(0, os.path.abspath("src"))

from sentiment_analysis.data import load_imdb_dataset, prepare_dataset, split_train_validation
from sentiment_analysis.model import build_pipeline, train_pipeline, evaluate_pipeline, save_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an IMDb review sentiment analysis model.")
    parser.add_argument(
        "--model-path",
        default="models/movie_review_pipeline.joblib",
        help="Path to save the trained model pipeline.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional number of samples to use from train and test splits for faster iteration.",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.1,
        help="Fraction of the training set to use as a validation split.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df, test_df = load_imdb_dataset(sample_size=args.sample_size)
    train_df, valid_df = split_train_validation(train_df, valid_size=args.validation_size)

    X_train, y_train = prepare_dataset(train_df)
    X_valid, y_valid = prepare_dataset(valid_df)
    X_test, y_test = prepare_dataset(test_df)

    pipeline = build_pipeline()
    trained_pipeline = train_pipeline(pipeline, X_train, y_train)

    print("Validation evaluation:")
    valid_metrics = evaluate_pipeline(trained_pipeline, X_valid, y_valid)
    print(f"Validation accuracy: {valid_metrics['accuracy']:.4f}")
    print(valid_metrics["report"])

    print("Test evaluation:")
    test_metrics = evaluate_pipeline(trained_pipeline, X_test, y_test)
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(test_metrics["report"])

    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    save_pipeline(trained_pipeline, args.model_path)
    print(f"Saved trained pipeline to {args.model_path}")


if __name__ == "__main__":
    main()
