
import numpy as np
import pandas as pd

import app as networkids_app
from src import config


def test_ut21_ml_feature_preparation(tmp_path, monkeypatch):
    """
    UT21: Verify ML feature selection, order,
    float32 conversion, and inference input shape.
    """

    feature_names = list(config.ML_FEATURES)

    # Arrange: construct two controlled flow records.
    records = []

    for row_index in range(2):
        record = {
            "flow_id": f"FLOW_{row_index + 1}",
        }

        for feature_index, feature in enumerate(feature_names):
            record[feature] = (
                feature_index + 1 + row_index * 0.5
            )

        records.append(record)

    input_csv = tmp_path / "flow_features.csv"
    output_csv = tmp_path / "flow_predictions.csv"

    pd.DataFrame(records).to_csv(input_csv, index=False)

    # Mock model records exactly what the real
    # run_random_forest() function passes into it.
    class RecordingModel:
        def __init__(self):
            self.predict_input = None
            self.proba_input = None

        def predict(self, X):
            self.predict_input = X.copy()

            return np.array([
                config.LABEL_BENIGN,
                config.LABEL_ATTACK,
            ])

        def predict_proba(self, X):
            self.proba_input = X.copy()

            probabilities = np.zeros(
                (len(X), len(networkids_app.MODEL_CLASSES)),
                dtype=float,
            )

            attack_index = networkids_app.ATTACK_CLASS_INDEX

            probabilities[:, attack_index] = [0.2, 0.8]

            for column_index in range(probabilities.shape[1]):
                if column_index != attack_index:
                    probabilities[:, column_index] = (
                        [0.8, 0.2]
                    )
                    break

            return probabilities

    mock_model = RecordingModel()

    monkeypatch.setattr(
        networkids_app,
        "MODEL",
        mock_model,
    )

    # Act: execute actual ML feature preparation.
    result = networkids_app.run_random_forest(
        input_csv,
        output_csv,
    )

    # Assert: both model methods received input.
    assert mock_model.predict_input is not None
    assert mock_model.proba_input is not None

    X = mock_model.predict_input

    # Verify feature count and exact ordering.
    assert X.shape == (2, len(feature_names))
    assert list(X.columns) == feature_names

    # Verify conversion to float32.
    assert all(dtype == np.float32 for dtype in X.dtypes)

    # Verify expected numeric feature values.
    assert np.isclose(X.iloc[0, 0], 1.0)
    assert np.isclose(X.iloc[1, 0], 1.5)

    # Verify predict() and predict_proba()
    # received identical feature data.
    pd.testing.assert_frame_equal(
        mock_model.predict_input,
        mock_model.proba_input,
    )

    # Verify resulting flow rows.
    assert len(result) == 2
    assert result["prediction"].tolist() == [
        "Benign",
        "Attack",
    ]

    assert np.allclose(
        result["attack_probability"].to_numpy(),
        [0.2, 0.8],
    )

    # Verify predictions were saved.
    assert output_csv.exists()

    saved = pd.read_csv(output_csv)

    assert len(saved) == 2
    assert saved["flow_id"].tolist() == [
        "FLOW_1",
        "FLOW_2",
    ]


def test_ut22_random_forest_prediction_output(tmp_path):
    """
    UT22: Verify prediction output using the
    actual trained Random Forest model.
    """

    # Arrange: create two valid feature records.
    feature_names = list(config.ML_FEATURES)

    feature_records = []

    for index in range(2):
        record = {"flow_id": f"FLOW_{index + 1}"}

        for feature in feature_names:
            record[feature] = 0.0

        feature_records.append(record)

    input_csv = tmp_path / "flow_features.csv"
    output_csv = tmp_path / "flow_predictions.csv"

    pd.DataFrame(feature_records).to_csv(
        input_csv,
        index=False,
    )

    # Act: execute inference with the actual model.
    result = networkids_app.run_random_forest(
        input_csv,
        output_csv,
    )

    # Assert: two flow predictions were generated.
    assert len(result) == 2

    # Assert: predictions use valid configured labels.
    valid_labels = {
        config.LABEL_BENIGN,
        config.LABEL_ATTACK,
    }

    assert set(result["prediction_label"]).issubset(
        valid_labels
    )

    # Assert: output labels are readable.
    assert set(result["prediction"]).issubset({
        "Benign",
        "Attack",
    })

    # Assert: attack probabilities are finite
    # and within the expected probability range.
    probabilities = result[
        "attack_probability"
    ].to_numpy(dtype=float)

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (
        probabilities <= 1
    )).all()

    # Independently verify probability output
    # from the actual loaded model.
    X = pd.DataFrame(feature_records)[
        feature_names
    ].astype(np.float32)

    raw_probabilities = networkids_app.MODEL.predict_proba(X)

    assert raw_probabilities.shape == (
        2,
        len(networkids_app.MODEL_CLASSES),
    )

    assert np.allclose(
        raw_probabilities.sum(axis=1),
        1.0,
    )

    assert np.allclose(
        probabilities,
        raw_probabilities[
            :,
            networkids_app.ATTACK_CLASS_INDEX,
        ],
    )

    # Assert: prediction file was created.
    assert output_csv.exists()

    saved = pd.read_csv(output_csv)

    assert len(saved) == 2
    assert {
        "prediction_label",
        "prediction",
        "attack_probability",
    }.issubset(saved.columns)

    assert np.allclose(
        saved["attack_probability"].to_numpy(),
        probabilities,
    )


def test_ut23_missing_ml_features_validation(
    tmp_path,
    monkeypatch,
):
    """
    UT23: Verify that Random Forest inference
    rejects a flow CSV with missing ML features.
    """

    import pytest

    # Arrange: obtain the required feature list.
    feature_names = list(config.ML_FEATURES)

    assert len(feature_names) >= 2

    missing_feature = feature_names[-1]

    # Create a flow record without the last required feature.
    record = {
        "flow_id": "FLOW_1",
    }

    for feature in feature_names[:-1]:
        record[feature] = 1.0

    input_csv = tmp_path / "flow_features.csv"
    output_csv = tmp_path / "flow_predictions.csv"

    pd.DataFrame([record]).to_csv(
        input_csv,
        index=False,
    )

    # Ensure prediction methods are never reached.
    class ForbiddenModel:
        def predict(self, X):
            pytest.fail(
                "predict() must not run when features are missing."
            )

        def predict_proba(self, X):
            pytest.fail(
                "predict_proba() must not run when features are missing."
            )

    monkeypatch.setattr(
        networkids_app,
        "MODEL",
        ForbiddenModel(),
    )

    # Act: attempt inference with incomplete features.
    with pytest.raises(ValueError) as error:
        networkids_app.run_random_forest(
            input_csv,
            output_csv,
        )

    # Assert: error identifies the missing feature.
    error_message = str(error.value)

    assert "Flow dataset is missing Random Forest features" in (
        error_message
    )

    assert missing_feature in error_message

    # Assert: no prediction file was generated.
    assert not output_csv.exists()


def test_ut24_invalid_numeric_feature_validation(
    tmp_path,
    monkeypatch,
):
    """
    UT24: Verify invalid numeric feature handling.

    Case A: Infinite feature value.
    Case B: Non-numeric feature value.

    Invalid inputs must prevent model inference.
    """

    import pytest

    feature_names = list(config.ML_FEATURES)
    assert feature_names

    test_feature = feature_names[0]

    # Model prediction must never be reached.
    class ForbiddenModel:
        def predict(self, X):
            pytest.fail(
                "predict() must not run with invalid features."
            )

        def predict_proba(self, X):
            pytest.fail(
                "predict_proba() must not run with invalid features."
            )

    monkeypatch.setattr(
        networkids_app,
        "MODEL",
        ForbiddenModel(),
    )

    # Test both invalid numeric scenarios.
    test_cases = [
        ("infinite", np.inf),
        ("non_numeric", "not_a_number"),
    ]

    for case_name, invalid_value in test_cases:

        # Arrange: all required features exist.
        record = {
            "flow_id": f"FLOW_{case_name}",
        }

        for feature in feature_names:
            record[feature] = 1.0

        # Inject one invalid feature value.
        record[test_feature] = invalid_value

        input_csv = (
            tmp_path / f"{case_name}_features.csv"
        )

        output_csv = (
            tmp_path / f"{case_name}_predictions.csv"
        )

        pd.DataFrame([record]).to_csv(
            input_csv,
            index=False,
        )

        # Act: invalid input must raise ValueError.
        with pytest.raises(ValueError) as error:
            networkids_app.run_random_forest(
                input_csv,
                output_csv,
            )

        # Assert: error should be relevant.
        error_message = str(error.value)

        if case_name == "infinite":
            assert "infinite values" in error_message
        else:
            assert "not_a_number" in error_message

        # Assert: inference output was not created.
        assert not output_csv.exists()


def test_ut37_empty_flow_dataset_handling(
    tmp_path,
    monkeypatch,
):
    """
    UT37: Verify that Random Forest inference
    rejects an empty flow dataset.

    Expected:
    - RuntimeError
    - No model inference
    - No prediction output file
    """

    import pytest

    # Arrange: create a CSV containing column headers
    # but zero flow records.
    input_csv = tmp_path / "empty_flow_features.csv"
    output_csv = tmp_path / "flow_predictions.csv"

    columns = ["flow_id", *config.ML_FEATURES]

    pd.DataFrame(columns=columns).to_csv(
        input_csv,
        index=False,
    )

    # Model must not be called for an empty dataset.
    class ForbiddenModel:
        def predict(self, X):
            pytest.fail(
                "predict() must not run for an empty dataset."
            )

        def predict_proba(self, X):
            pytest.fail(
                "predict_proba() must not run for an empty dataset."
            )

    monkeypatch.setattr(
        networkids_app,
        "MODEL",
        ForbiddenModel(),
    )

    # Act: attempt inference using an empty CSV.
    with pytest.raises(RuntimeError) as error:
        networkids_app.run_random_forest(
            input_csv,
            output_csv,
        )

    # Assert: appropriate error message.
    assert (
        "No TCP/UDP flows were generated"
        in str(error.value)
    )

    # Assert: no prediction output was created.
    assert not output_csv.exists()
