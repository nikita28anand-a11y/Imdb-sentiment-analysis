import tempfile
import pandas as pd
from sentiment_analysis.model import build_pipeline, save_pipeline, load_pipeline


def test_pipeline_training_and_prediction() -> None:
    sample_data = pd.DataFrame(
        {
            "text": [
                "This movie was excellent and I loved it.",
                "A terrible film with weak acting.",
                "An outstanding performance and a great story.",
                "Bad direction and poor dialogue.",
            ],
            "label": [1, 0, 1, 0],
        }
    )

    pipeline = build_pipeline()
    trained_pipeline = pipeline.fit(sample_data["text"], sample_data["label"])
    prediction = trained_pipeline.predict([
        "A wonderful movie with strong emotion.",
        "I disliked the plot and the actors.",
    ])

    assert list(prediction) == [1, 0]

    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = f"{temp_dir}/pipeline.joblib"
        save_pipeline(trained_pipeline, file_path)
        loaded_pipeline = load_pipeline(file_path)
        assert loaded_pipeline.predict(["Very enjoyable."])[0] == 1
