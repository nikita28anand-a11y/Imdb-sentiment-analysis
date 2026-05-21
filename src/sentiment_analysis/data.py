from datasets import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd


def load_imdb_dataset(sample_size: int | None = None, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load IMDb reviews from the Hugging Face dataset library."""
    dataset = load_dataset("imdb")
    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])

    if sample_size is not None:
        train_df = train_df.sample(n=min(sample_size, len(train_df)), random_state=random_state).reset_index(drop=True)
        test_df = test_df.sample(n=min(sample_size, len(test_df)), random_state=random_state).reset_index(drop=True)

    return train_df, test_df


def prepare_dataset(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Prepare text and label series for training or evaluation."""
    return df["text"].astype(str), df["label"].astype(int)


def split_train_validation(df: pd.DataFrame, valid_size: float = 0.1, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a validation split from the training DataFrame."""
    train_df, valid_df = train_test_split(df, test_size=valid_size, random_state=random_state, stratify=df["label"])
    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True)
