
import numpy as np
import pandas as pd

import app as networkids_app
from src import config


def test_ut25_local_shap_explanation_generation(
    monkeypatch,
):
    """
    UT25: Verify local SHAP explanation generation.

    Checks:
    - Correct flow feature selection
    - Attack-class SHAP extraction
    - Contribution sorting and direction
    - Plain-language explanation
    - SHAP result caching
    """

    feature_names = list(config.ML_FEATURES)
    assert len(feature_names) >= 3

    # Arrange: create one controlled flow.
    flow_record = {
        "flow_id": "FLOW_UT25",
        "prediction": "Attack",
        "attack_probability": 0.85,
    }

    for index, feature in enumerate(feature_names):
        flow_record[feature] = float(index + 1)

    flow_df = pd.DataFrame([flow_record])

    # Isolate application state during this test.
    test_state = dict(networkids_app.APP_STATE)
    test_state["flow_df"] = flow_df
    test_state["shap_cache"] = {}

    monkeypatch.setattr(
        networkids_app,
        "APP_STATE",
        test_state,
    )

    # Mock SHAP values have the format:
    # (samples, features, classes).
    n_features = len(feature_names)
    n_classes = len(networkids_app.MODEL_CLASSES)

    shap_values = np.zeros(
        (1, n_features, n_classes),
        dtype=float,
    )

    attack_index = networkids_app.ATTACK_CLASS_INDEX

    shap_values[0, 0, attack_index] = 0.10
    shap_values[0, 1, attack_index] = -0.35
    shap_values[0, 2, attack_index] = 0.60

    class MockExplainer:
        def __init__(self):
            self.call_count = 0
            self.received_features = None

        def shap_values(self, X, check_additivity=False):
            self.call_count += 1
            self.received_features = X.copy()

            return shap_values

    mock_explainer = MockExplainer()

    monkeypatch.setattr(
        networkids_app,
        "get_shap_explainer",
        lambda: mock_explainer,
    )

    # Act: generate the local SHAP explanation.
    result = networkids_app.calculate_shap("FLOW_UT25")

    # Assert: correct flow and prediction metadata.
    assert result["flow_id"] == "FLOW_UT25"
    assert result["prediction"] == "Attack"
    assert np.isclose(result["attack_probability"], 0.85)

    # Assert: correct ML feature ordering and data type.
    X = mock_explainer.received_features

    assert X.shape == (1, n_features)
    assert list(X.columns) == feature_names
    assert all(dtype == np.float32 for dtype in X.dtypes)

    # Assert: contributions sorted by absolute SHAP value.
    contributions = result["top_contributions"]

    assert len(contributions) == min(10, n_features)

    assert contributions[0]["feature"] == feature_names[2]
    assert np.isclose(
        contributions[0]["shap_value"], 0.60
    )
    assert contributions[0]["direction"] == "Attack"

    assert contributions[1]["feature"] == feature_names[1]
    assert np.isclose(
        contributions[1]["shap_value"], -0.35
    )
    assert contributions[1]["direction"] == "Benign"

    assert contributions[2]["feature"] == feature_names[0]
    assert np.isclose(
        contributions[2]["shap_value"], 0.10
    )
    assert contributions[2]["direction"] == "Attack"

    # Remaining zero-value features are Neutral.
    for contribution in contributions[3:]:
        assert contribution["shap_value"] == 0
        assert contribution["direction"] == "Neutral"

    # Assert: plain-language explanation was generated.
    explanation = result["plain_explanation"]

    assert isinstance(explanation, str)
    assert "Attack" in explanation
    assert "85.00%" in explanation
    assert len(explanation.strip()) > 0

    # Assert: repeated requests reuse the cached result.
    second_result = networkids_app.calculate_shap(
        "FLOW_UT25"
    )

    assert second_result == result
    assert mock_explainer.call_count == 1


def test_ut26_shap_attack_class_extraction():
    """
    UT26: Verify correct Attack-class SHAP extraction.

    Checks:
    - Attack class index follows model.classes_
    - SHAP values use the correct class
    - Base values use the same class
    - 2D single-output SHAP values are supported
    """

    import shap
    from src import shap_explain

    # Arrange: reverse the class ordering deliberately.
    # Attack is at index 0, NOT index 1.
    class ControlledModel:
        classes_ = np.array([
            config.LABEL_ATTACK,
            config.LABEL_BENIGN,
        ])

    model = ControlledModel()

    # Act: find actual Attack class index.
    attack_index = (
        shap_explain.get_attack_class_index(model)
    )

    assert attack_index == 0

    # Two samples, three features, two classes.
    values = np.array([
        [
            [0.10, -0.10],
            [0.20, -0.20],
            [0.30, -0.30],
        ],
        [
            [0.40, -0.40],
            [0.50, -0.50],
            [0.60, -0.60],
        ],
    ])

    base_values = np.array([
        [0.70, 0.30],
        [0.65, 0.35],
    ])

    # Construct a real SHAP Explanation object.
    explanation = shap.Explanation(
        values=values,
        base_values=base_values,
    )

    # Act: call actual project helper functions.
    attack_values = (
        shap_explain.extract_attack_values(
            explanation,
            attack_index,
        )
    )

    attack_base_values = (
        shap_explain.extract_attack_base_values(
            explanation,
            n_samples=2,
            attack_class_index=attack_index,
        )
    )

    # Assert: correct output dimensions.
    assert attack_values.shape == (2, 3)
    assert attack_base_values.shape == (2,)

    # Assert: only Attack class contributions selected.
    np.testing.assert_allclose(
        attack_values,
        np.array([
            [0.10, 0.20, 0.30],
            [0.40, 0.50, 0.60],
        ]),
    )

    # Assert: correct Attack class base values.
    np.testing.assert_allclose(
        attack_base_values,
        [0.70, 0.65],
    )

    # Verify support for 2D SHAP output.
    single_output = shap.Explanation(
        values=np.array([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]),
        base_values=np.array([0.7, 0.65]),
    )

    extracted_2d = (
        shap_explain.extract_attack_values(
            single_output,
            attack_index,
        )
    )

    assert extracted_2d.shape == (2, 3)

    np.testing.assert_allclose(
        extracted_2d,
        attack_values,
    )


def test_ut27_shap_additivity_verification():
    """
    UT27: Verify SHAP additivity using the actual
    trained Random Forest and TreeSHAP.

    Expected:
        Base Value + Sum(SHAP Values)
        ~= Random Forest P(Attack)
    """

    import shap
    from src import shap_explain

    # Arrange: use the actual trained Random Forest.
    model = networkids_app.MODEL

    shap_explain.validate_model_compatibility(model)

    attack_index = shap_explain.get_attack_class_index(
        model
    )

    # Two controlled ML feature vectors.
    feature_names = list(config.ML_FEATURES)

    X = pd.DataFrame(
        [
            {feature: 0.0 for feature in feature_names},
            {feature: 1.0 for feature in feature_names},
        ],
        columns=feature_names,
    ).astype(np.float32)

    # Act: calculate REAL TreeSHAP explanations.
    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
    )

    shap_output = explainer(X)

    # Extract the configured Attack class.
    attack_values = shap_explain.extract_attack_values(
        shap_output,
        attack_index,
    )

    attack_base_values = (
        shap_explain.extract_attack_base_values(
            shap_output,
            n_samples=len(X),
            attack_class_index=attack_index,
        )
    )

    # Assert: output dimensions.
    assert attack_values.shape == (
        len(X),
        len(feature_names),
    )

    assert attack_base_values.shape == (len(X),)

    # Act: run the actual project's additivity checker.
    passed, max_error, mean_error = (
        shap_explain.check_additivity(
            shap_values_attack=attack_values,
            base_values_attack=attack_base_values,
            model=model,
            X_data=X,
            attack_class_index=attack_index,
        )
    )

    # Assert: SHAP additivity passes.
    assert passed is True, (
        f"SHAP additivity failed. "
        f"Max discrepancy: {max_error}"
    )

    assert max_error <= (
        shap_explain.ADDITIVITY_TOLERANCE
    )

    assert mean_error <= max_error

    # Independently verify reconstructed probabilities.
    reconstructed = (
        attack_base_values + attack_values.sum(axis=1)
    )

    actual_probabilities = model.predict_proba(X)[
        :,
        attack_index,
    ]

    np.testing.assert_allclose(
        reconstructed,
        actual_probabilities,
        atol=shap_explain.ADDITIVITY_TOLERANCE,
        rtol=0,
    )


def test_ut35_shap_optional_ground_truth_handling(tmp_path):
    """
    UT35: Verify unseen SHAP dataset loading.

    Checks:
    - Ground-truth labels are optional.
    - Available labels are preserved.
    - Missing labels remain missing.
    - NaN ML features are not imputed.
    - Optional metadata is retained.
    """

    from src import shap_explain

    feature_names = list(config.ML_FEATURES)

    def make_flow_record(flow_id):
        record = {
            "flow_id": flow_id,
            "timestamp": 1000.0,
            "src_ip": "192.168.1.10",
            "dst_ip": "192.168.1.20",
        }

        for feature in feature_names:
            record[feature] = 1.0

        return record

    # Case A: Dataset contains ground-truth label.
    labelled_record = make_flow_record("FLOW_A")
    labelled_record[config.LABEL_COLUMN] = (
        config.LABEL_ATTACK
    )
    labelled_record["day"] = "Monday"

    labelled_csv = tmp_path / "labelled_flow.csv"
    pd.DataFrame([labelled_record]).to_csv(
        labelled_csv,
        index=False,
    )

    # Case B: Dataset has no ground-truth label.
    unlabelled_record = make_flow_record("FLOW_B")

    # Preserve one missing ML feature.
    missing_feature = feature_names[0]
    unlabelled_record[missing_feature] = np.nan

    unlabelled_csv = tmp_path / "unlabelled_flow.csv"
    pd.DataFrame([unlabelled_record]).to_csv(
        unlabelled_csv,
        index=False,
    )

    # Act: load both datasets using actual SHAP code.
    labelled = shap_explain.load_single_test_dataset(
        labelled_csv
    )

    unlabelled = shap_explain.load_single_test_dataset(
        unlabelled_csv
    )

    # Assert: available ground truth is preserved.
    assert len(labelled) == 1
    assert bool(labelled.iloc[0]["label_available"])
    assert (
        int(labelled.iloc[0][config.LABEL_COLUMN])
        == config.LABEL_ATTACK
    )

    assert labelled.iloc[0]["day"] == "Monday"

    # Assert: missing ground truth is supported.
    assert len(unlabelled) == 1
    assert not bool(
        unlabelled.iloc[0]["label_available"]
    )

    assert pd.isna(
        unlabelled.iloc[0][config.LABEL_COLUMN]
    )

    # Assert: NaN is preserved, not replaced with zero.
    assert pd.isna(
        unlabelled.iloc[0][missing_feature]
    )

    # Assert: all ML features use float32.
    for feature in feature_names:
        assert unlabelled[feature].dtype == np.float32

    # Assert: optional day metadata is normalised.
    assert "day" in unlabelled.columns
    assert pd.isna(unlabelled.iloc[0]["day"])

    # Verify dataset provenance.
    assert (
        labelled.iloc[0]["dataset_file"]
        == labelled_csv.name
    )

    assert (
        unlabelled.iloc[0]["dataset_file"]
        == unlabelled_csv.name
    )

    # Combine both datasets.
    combined = shap_explain.load_test_scope([
        labelled_csv,
        unlabelled_csv,
    ])

    assert len(combined) == 2
    assert combined[config.LABEL_COLUMN].notna().sum() == 1

    # Verify NaN values are accepted by validation.
    shap_explain.validate_features(combined)
    shap_explain.validate_local_metadata(combined)
