"""Train LendingClub decision trees to predict safe versus risky loans."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text


DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "lending-club-data.csv"
TRAIN_INDEX_PATH = DATA_DIR / "module-5-assignment-1-train-idx.json"
VALIDATION_INDEX_PATH = DATA_DIR / "module-5-assignment-1-validation-idx.json"

FEATURES = [
    "grade",
    "sub_grade",
    "short_emp",
    "emp_length_num",
    "home_ownership",
    "dti",
    "purpose",
    "term",
    "last_delinq_none",
    "last_major_derog_none",
    "revol_util",
    "total_rec_late_fee",
]
TARGET = "safe_loans"


def load_indices(path):
    """Load and validate a zero-based row-index JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Split-index file not found: {path}")
    indices = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError(f"Split indices must be a one-dimensional nonnegative list: {path}")
    return indices


def prepare_data():
    """Remap labels, one-hot encode categorical features, and apply supplied splits."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"LendingClub CSV not found: {DATA_PATH}")

    loans = pd.read_csv(DATA_PATH, low_memory=False)
    required_columns = set(FEATURES) | {"bad_loans", "id"}
    missing_columns = required_columns - set(loans.columns)
    if missing_columns:
        raise ValueError(f"LendingClub CSV is missing columns: {sorted(missing_columns)}")
    if not loans["bad_loans"].isin((0, 1)).all():
        raise ValueError("bad_loans must contain only 0 (safe) and 1 (risky).")

    loan_ids = loans["id"].to_numpy()
    labels = np.where(loans["bad_loans"].to_numpy() == 0, 1, -1)
    feature_data = loans[FEATURES].copy()
    categorical_features = [
        feature
        for feature in FEATURES
        if (
            pd.api.types.is_object_dtype(feature_data[feature])
            or pd.api.types.is_string_dtype(feature_data[feature])
            or isinstance(feature_data[feature].dtype, pd.CategoricalDtype)
        )
    ]
    one_hot_data = pd.get_dummies(
        feature_data,
        columns=categorical_features,
        dtype=np.uint8,
    )
    feature_names = one_hot_data.columns.tolist()
    feature_matrix = one_hot_data.to_numpy(dtype=np.float64)

    train_indices = load_indices(TRAIN_INDEX_PATH)
    validation_indices = load_indices(VALIDATION_INDEX_PATH)
    all_indices = np.concatenate((train_indices, validation_indices))
    if (
        np.any(all_indices >= len(loans))
        or len(np.unique(all_indices)) != len(all_indices)
    ):
        raise ValueError("Train and validation indices are out of range or overlap.")

    train_matrix = feature_matrix[train_indices]
    validation_matrix = feature_matrix[validation_indices]
    train_labels = labels[train_indices]
    validation_labels = labels[validation_indices]
    if not np.isfinite(train_matrix).all() or not np.isfinite(validation_matrix).all():
        raise ValueError("Selected loan features contain missing or non-finite values.")

    return (
        loans,
        loan_ids,
        feature_names,
        train_indices,
        validation_indices,
        train_matrix,
        train_labels,
        validation_matrix,
        validation_labels,
    )


def safe_probability(model, feature_matrix):
    """Return each row's probability of being classified as a safe loan (+1)."""
    safe_class_index = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(feature_matrix)[:, safe_class_index]


def print_sample_predictions(
    loans,
    loan_ids,
    validation_indices,
    validation_matrix,
    validation_labels,
    decision_tree_model,
    small_model,
):
    """Print model outputs for two safe and two risky validation examples."""
    safe_positions = np.flatnonzero(validation_labels == 1)
    risky_positions = np.flatnonzero(validation_labels == -1)
    if len(safe_positions) < 2 or len(risky_positions) < 2:
        raise ValueError("Validation data must include at least two loans per class.")
    sample_positions = np.concatenate((safe_positions[:2], risky_positions[:2]))
    sample_indices = validation_indices[sample_positions]
    sample_matrix = validation_matrix[sample_positions]
    sample_labels = validation_labels[sample_positions]

    tree_predictions = decision_tree_model.predict(sample_matrix)
    tree_probabilities = safe_probability(decision_tree_model, sample_matrix)
    small_predictions = small_model.predict(sample_matrix)
    small_probabilities = safe_probability(small_model, sample_matrix)
    sample_accuracy = float(np.mean(tree_predictions == sample_labels))

    print("\nSample validation predictions (two safe, then two risky):")
    for sample_number, row_index in enumerate(sample_indices):
        print(
            f"  sample {sample_number + 1}: loan_id={loan_ids[row_index]}, "
            f"actual={sample_labels[sample_number]:+d}, "
            f"depth-6 prediction={tree_predictions[sample_number]:+d}, "
            f"P(safe)={tree_probabilities[sample_number]:.6f}, "
            f"depth-2 P(safe)={small_probabilities[sample_number]:.6f}"
        )
    print(f"Depth-6 sample accuracy: {sample_accuracy:.2%}")
    highest_safe_sample = int(np.argmax(tree_probabilities)) + 1
    print(f"Highest depth-6 safe probability: sample {highest_safe_sample}")
    print(
        "Depth-2 prediction for sample 2: "
        f"{small_predictions[1]:+d}"
    )
    return sample_matrix, sample_labels


def main():
    (
        loans,
        loan_ids,
        feature_names,
        train_indices,
        validation_indices,
        train_matrix,
        train_labels,
        validation_matrix,
        validation_labels,
    ) = prepare_data()

    safe_percentage = float(np.mean(np.where(loans["bad_loans"].to_numpy() == 0, 1, -1) == 1))
    print(f"Raw loans: {len(loans):,}")
    print(
        f"Raw class distribution: safe={safe_percentage:.2%}, "
        f"risky={1 - safe_percentage:.2%}"
    )
    print(
        f"Balanced split rows: train={len(train_indices):,}, "
        f"validation={len(validation_indices):,}; "
        f"one-hot features={train_matrix.shape[1]}"
    )
    print(
        "Training class counts: "
        f"safe={np.count_nonzero(train_labels == 1):,}, "
        f"risky={np.count_nonzero(train_labels == -1):,}"
    )

    decision_tree_model = DecisionTreeClassifier(max_depth=6, random_state=1)
    decision_tree_model.fit(train_matrix, train_labels)
    small_model = DecisionTreeClassifier(max_depth=2, random_state=1)
    small_model.fit(train_matrix, train_labels)
    big_model = DecisionTreeClassifier(max_depth=10, random_state=1)
    big_model.fit(train_matrix, train_labels)

    print("\nTree accuracies")
    for name, model in (
        ("Small tree (depth 2)", small_model),
        ("Decision tree (depth 6)", decision_tree_model),
        ("Big tree (depth 10)", big_model),
    ):
        print(
            f"  {name}: train={model.score(train_matrix, train_labels):.6f}, "
            f"validation={model.score(validation_matrix, validation_labels):.6f}"
        )

    print("\nSmall tree structure:")
    print(export_text(small_model, feature_names=feature_names, max_depth=2))

    print_sample_predictions(
        loans,
        loan_ids,
        validation_indices,
        validation_matrix,
        validation_labels,
        decision_tree_model,
        small_model,
    )

    validation_predictions = decision_tree_model.predict(validation_matrix)
    false_positives = int(
        np.count_nonzero((validation_labels == -1) & (validation_predictions == 1))
    )
    false_negatives = int(
        np.count_nonzero((validation_labels == 1) & (validation_predictions == -1))
    )
    total_cost = false_positives * 20_000 + false_negatives * 10_000
    print("\nDepth-6 validation mistake costs")
    print(f"  False positives (risky predicted safe): {false_positives:,}")
    print(f"  False negatives (safe predicted risky): {false_negatives:,}")
    print(f"  Total cost: ${total_cost:,}")


if __name__ == "__main__":
    main()
