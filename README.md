# IMDb Movie Review Sentiment Analysis

This project builds a sentiment analysis system to classify IMDb movie reviews as positive or negative.

## What it does
- Loads the IMDb Movie Reviews dataset from Hugging Face `datasets`
- Trains a `TfidfVectorizer + LogisticRegression` text classification pipeline
- Saves the trained model for inference
- Provides a prediction script for new reviews

## Setup
1. Create a Python environment
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Training

```bash
python run_training.py --model-path models/movie_review_pipeline.joblib
```

## Prediction

```bash
python run_prediction.py --review "A gripping movie with a strong emotional core."
```

## Quality
- Uses a reusable training pipeline
- Includes evaluation on the IMDb test split
- Contains a lightweight regression-style unit test
