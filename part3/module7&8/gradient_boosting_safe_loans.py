"""Train boosted decision-tree classifiers for LendingClub safe-loan prediction."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier


DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "lending-club-data.csv"
TRAIN_INDEX_PATH = DATA_DIR / "module-8-assignment-1-train-idx.json"
VALIDATION_INDEX_PATH = DATA_DIR / "module-8-assignment-1-validation-idx.json"
PLOT_PATH = DATA_DIR / "boosting_errors.png"

TARGET = "safe_loans"
FEATURES = [
    "grade",
    "sub_grade_num",
    "short_emp",
    "emp_length_num",
    "home_ownership",
    "dti",
    "purpose",
    "payment_inc_ratio",
    "delinq_2yrs",
    "delinq_2yrs_zero",
    "inq_last_6mths",
    "last_delinq_none",
    "last_major_derog_none",
    "open_acc",
    "pub_rec",
    "pub_rec_zero",
    "revol_util",
    "total_rec_late_fee",
    "int_rate",
    "total_rec_int",
    "annual_inc",
    "funded_amnt",
    "funded_amnt_inv",
    "installment",
]
CATEGORICAL_FEATURES = ["grade", "home_ownership", "purpose"]
TREE_COUNTS = (10, 50, 100, 200, 500)


def load_indices(path):
    """Load and validate a zero-based row-index JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Split-index file not found: {path}")
    indices = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError(f"Split indices must be a one-dimensional nonnegative list: {path}")
    return indices


def prepare_data():
    """Drop missing rows, one-hot encode categories, and apply course splits."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"LendingClub CSV not found: {DATA_PATH}")

    loans = pd.read_csv(DATA_PATH, low_memory=False)
    missing_columns = (set(FEATURES) | {"bad_loans"}) - set(loans.columns)
    if missing_columns:
        raise ValueError(f"LendingClub CSV is missing columns: {sorted(missing_columns)}")
    if not loans["bad_loans"].isin((0, 1)).all():
        raise ValueError("bad_loans must contain only 0 (safe) and 1 (risky).")

    loans = loans[FEATURES + ["bad_loans"]].dropna().reset_index(drop=True)
    labels = np.where(loans["bad_loans"].to_numpy() == 0, 1, -1).astype(np.int8)

    encoded_features = pd.get_dummies(
        loans[FEATURES],
        columns=CATEGORICAL_FEATURES,
        dtype=np.uint8,
    )
    feature_names = encoded_features.columns.tolist()
    feature_matrix = encoded_features.to_numpy(dtype=np.float64)
    if not np.isfinite(feature_matrix).all():
        raise ValueError("Encoded features contain non-finite values.")

    train_indices = load_indices(TRAIN_INDEX_PATH)
    validation_indices = load_indices(VALIDATION_INDEX_PATH)
    all_indices = np.concatenate((train_indices, validation_indices))
    if (
        np.any(all_indices >= len(loans))
        or len(np.unique(all_indices)) != len(all_indices)
    ):
        raise ValueError("Train and validation indices are out of range or overlap.")

    return (
        loans,
        feature_names,
        feature_matrix[train_indices],
        labels[train_indices],
        feature_matrix[validation_indices],
        labels[validation_indices],
        validation_indices,
    )


def safe_probability(model, feature_matrix):
    """Return the predicted probability of the safe class (+1)."""
    safe_class_index = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(feature_matrix)[:, safe_class_index]


def sample_validation_predictions(
    model,
    validation_matrix,
    validation_labels,
):
    """Report predictions for the first two safe and first two risky loans."""
    safe_positions = np.flatnonzero(validation_labels == 1)
    risky_positions = np.flatnonzero(validation_labels == -1)
    if len(safe_positions) < 2 or len(risky_positions) < 2:
        raise ValueError("Validation data must contain at least two loans per class.")
    positions = np.concatenate((safe_positions[:2], risky_positions[:2]))
    sample_features = validation_matrix[positions]
    sample_labels = validation_labels[positions]
    sample_predictions = model.predict(sample_features)
    sample_probabilities = safe_probability(model, sample_features)

    print("\nFive-tree model predictions for sample (safe, safe, risky, risky):")
    for index, (actual, predicted, probability) in enumerate(
        zip(sample_labels, sample_predictions, sample_probabilities),
        start=1,
    ):
        print(
            f"  Sample {index}: actual={actual:+d}, predicted={predicted:+d}, "
            f"P(safe)={probability:.6f}"
        )
    print(
        f"Sample accuracy: {np.mean(sample_predictions == sample_labels):.2%}"
    )
    print(f"Highest sample safe probability: sample {int(np.argmax(sample_probabilities)) + 1}")
    if not np.array_equal(
        sample_predictions,
        np.where(sample_probabilities >= 0.5, 1, -1),
    ):
        raise AssertionError("Probability threshold and predicted labels disagree.")


def mistake_counts(labels, predictions):
    """Return false-positive and false-negative counts for safe-loan labels."""
    false_positives = int(np.count_nonzero((labels == -1) & (predictions == 1)))
    false_negatives = int(np.count_nonzero((labels == 1) & (predictions == -1)))
    return false_positives, false_negatives


def save_error_plot(models, train_matrix, train_labels, validation_matrix, validation_labels):
    """Plot training and validation classification error by tree count."""
    training_errors = [
        1.0 - model.score(train_matrix, train_labels)
        for model in models
    ]
    validation_errors = [
        1.0 - model.score(validation_matrix, validation_labels)
        for model in models
    ]

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(TREE_COUNTS, training_errors, marker="o", linewidth=2.5, label="Training error")
    axis.plot(
        TREE_COUNTS,
        validation_errors,
        marker="o",
        linewidth=2.5,
        label="Validation error",
    )
    axis.set_title("Classification error vs. number of boosting trees")
    axis.set_xlabel("Number of trees")
    axis.set_ylabel("Classification error")
    axis.set_xscale("log")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=150)
    plt.close(figure)
    return training_errors, validation_errors


def main():
    (
        loans,
        feature_names,
        train_matrix,
        train_labels,
        validation_matrix,
        validation_labels,
        validation_indices,
    ) = prepare_data()
    print(f"Rows after dropping missing features: {len(loans):,}")
    print(
        f"Training rows: {len(train_labels):,}; "
        f"validation rows: {len(validation_labels):,}; "
        f"one-hot feature count: {len(feature_names)}"
    )
    print(
        "Training class counts: "
        f"safe={np.count_nonzero(train_labels == 1):,}, "
        f"risky={np.count_nonzero(train_labels == -1):,}"
    )
    print(
        "Validation class counts: "
        f"safe={np.count_nonzero(validation_labels == 1):,}, "
        f"risky={np.count_nonzero(validation_labels == -1):,}"
    )

    models = {}
    for tree_count in (5, *TREE_COUNTS):
        print(f"\nTraining GradientBoostingClassifier with {tree_count} trees...")
        model = GradientBoostingClassifier(
            n_estimators=tree_count,
            max_depth=6,
            random_state=1,
        )
        model.fit(train_matrix, train_labels)
        models[tree_count] = model
        print(
            f"  train accuracy={model.score(train_matrix, train_labels):.6f}; "
            f"validation accuracy={model.score(validation_matrix, validation_labels):.6f}"
        )

    model_5 = models[5]
    sample_validation_predictions(
        model_5,
        validation_matrix,
        validation_labels,
    )

    validation_predictions = model_5.predict(validation_matrix)
    false_positives, false_negatives = mistake_counts(
        validation_labels,
        validation_predictions,
    )
    mistake_cost = false_positives * 20_000 + false_negatives * 10_000
    print("\nFive-tree validation results")
    print(f"  accuracy: {model_5.score(validation_matrix, validation_labels):.6f}")
    print(f"  false positives (risky predicted safe): {false_positives:,}")
    print(f"  false negatives (safe predicted risky): {false_negatives:,}")
    print(f"  total mistake cost: ${mistake_cost:,}")

    validation_probabilities = safe_probability(model_5, validation_matrix)
    validation_rows = loans.iloc[validation_indices].reset_index(drop=True)
    validation_rows["safe_probability"] = validation_probabilities
    print("\nFive highest safe-loan probabilities (grade, probability):")
    print(
        validation_rows.nlargest(5, "safe_probability")[
            ["grade", "safe_probability"]
        ].to_string(index=False)
    )
    print("\nFive lowest safe-loan probabilities (grade, probability):")
    print(
        validation_rows.nsmallest(5, "safe_probability")[
            ["grade", "safe_probability"]
        ].to_string(index=False)
    )

    comparison_models = [models[tree_count] for tree_count in TREE_COUNTS]
    training_errors, validation_errors = save_error_plot(
        comparison_models,
        train_matrix,
        train_labels,
        validation_matrix,
        validation_labels,
    )
    print("\nError by number of trees")
    for tree_count, training_error, validation_error in zip(
        TREE_COUNTS,
        training_errors,
        validation_errors,
    ):
        print(
            f"  {tree_count:>3} trees: "
            f"train_error={training_error:.6f}; "
            f"validation_error={validation_error:.6f}"
        )
    best_tree_count = TREE_COUNTS[int(np.argmin(validation_errors))]
    print(f"Best validation accuracy: {best_tree_count} trees")
    print(f"Error plot saved to: {PLOT_PATH}")


if __name__ == "__main__":
    main()
