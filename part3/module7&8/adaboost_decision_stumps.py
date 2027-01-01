"""Train and evaluate an AdaBoost ensemble of weighted decision stumps."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "lending-club-data.csv"
TRAIN_INDEX_PATH = DATA_DIR / "module-8-assignment-2-train-idx.json"
TEST_INDEX_PATH = DATA_DIR / "module-8-assignment-2-test-idx.json"
PLOT_PATH = DATA_DIR / "adaboost_stump_errors.png"

TARGET = "safe_loans"
SOURCE_TARGET = "bad_loans"
FEATURES = ["grade", "term", "home_ownership", "emp_length"]
NUM_STUMPS = 30


def load_indices(path):
    """Load and validate a zero-based row-index JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Split-index file not found: {path}")
    indices = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError(f"Split indices must be a one-dimensional nonnegative list: {path}")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"Split indices contain duplicates: {path}")
    return indices


def prepare_data():
    """One-hot encode the selected columns and apply the course-provided splits."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"LendingClub CSV not found: {DATA_PATH}")

    loans = pd.read_csv(
        DATA_PATH,
        usecols=FEATURES + [SOURCE_TARGET],
        low_memory=False,
    )
    if loans[SOURCE_TARGET].isna().any() or not loans[SOURCE_TARGET].isin((0, 1)).all():
        raise ValueError("bad_loans must contain only non-missing 0/1 labels.")
    if loans[FEATURES[:3]].isna().any().any():
        raise ValueError("grade, term, and home_ownership must not contain missing values.")

    # The assignment's 25th one-hot column represents missing emp_length values.
    encoded_columns = []
    for feature in FEATURES:
        values = loans[feature]
        categories = sorted(values.dropna().unique().tolist())
        if feature == "emp_length":
            categories.append(None)
        for category in categories:
            if category is None:
                column_name = f"{feature}.None"
                encoded = values.isna()
            else:
                column_name = f"{feature}.{category}"
                encoded = values.eq(category)
            encoded_columns.append(
                pd.Series(encoded.to_numpy(dtype=np.uint8), name=column_name)
            )

    feature_data = pd.concat(encoded_columns, axis=1)
    if feature_data.shape[1] != 25:
        raise ValueError(
            f"Expected 25 one-hot features, found {feature_data.shape[1]}."
        )
    feature_names = feature_data.columns.tolist()
    labels = np.where(loans[SOURCE_TARGET].to_numpy() == 0, 1, -1).astype(np.int8)
    full_data = feature_data.copy()
    full_data[TARGET] = labels

    train_indices = load_indices(TRAIN_INDEX_PATH)
    test_indices = load_indices(TEST_INDEX_PATH)
    all_indices = np.concatenate((train_indices, test_indices))
    if np.any(all_indices >= len(full_data)):
        raise ValueError("A train/test index is outside the LendingClub dataset.")
    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError("Train and test indices overlap.")

    return (
        full_data.iloc[train_indices].reset_index(drop=True),
        full_data.iloc[test_indices].reset_index(drop=True),
        feature_names,
    )


def intermediate_node_weighted_mistakes(labels_in_node, data_weights):
    """Return minimum weighted mistakes and its majority-class prediction."""
    labels = np.asarray(labels_in_node)
    weights = np.asarray(data_weights, dtype=np.float64)
    if labels.ndim != 1 or weights.ndim != 1 or len(labels) != len(weights):
        raise ValueError("Labels and data weights must be aligned one-dimensional arrays.")
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Data weights must be finite and nonnegative.")

    positive_weight = float(weights[labels == 1].sum())
    negative_weight = float(weights[labels == -1].sum())
    if positive_weight < negative_weight:
        return positive_weight, -1
    return negative_weight, 1


def best_splitting_feature(data, features, target, data_weights):
    """Choose the binary feature with the lowest weighted classification error."""
    weights = np.asarray(data_weights, dtype=np.float64)
    if len(data) != len(weights):
        raise ValueError("Data weights must have one entry per row.")
    total_weight = float(weights.sum())
    if total_weight <= 0:
        return None

    labels = data[target].to_numpy()
    best_feature = None
    best_error = float("inf")

    for feature in features:
        values = data[feature].to_numpy()
        left_mask = values == 0
        right_mask = values == 1
        if not left_mask.any() or not right_mask.any():
            continue

        left_mistakes, _ = intermediate_node_weighted_mistakes(
            labels[left_mask], weights[left_mask]
        )
        right_mistakes, _ = intermediate_node_weighted_mistakes(
            labels[right_mask], weights[right_mask]
        )
        error = (left_mistakes + right_mistakes) / total_weight
        if error < best_error:
            best_feature = feature
            best_error = error

    return best_feature


def create_leaf(target_values, data_weights):
    """Create a leaf that predicts the minimum-weight-mistake class."""
    _, prediction = intermediate_node_weighted_mistakes(target_values, data_weights)
    return {
        "splitting_feature": None,
        "is_leaf": True,
        "prediction": int(prediction),
    }


def weighted_decision_tree_create(
    data,
    features,
    target,
    data_weights,
    current_depth=1,
    max_depth=10,
):
    """Recursively train a weighted binary tree up to max_depth."""
    weights = np.asarray(data_weights, dtype=np.float64)
    if len(data) != len(weights):
        raise ValueError("Data weights must have one entry per row.")
    labels = data[target].to_numpy()
    node_mistakes, _ = intermediate_node_weighted_mistakes(labels, weights)
    if (
        node_mistakes <= 1e-15
        or not features
        or current_depth > max_depth
        or weights.sum() <= 0
    ):
        return create_leaf(labels, weights)

    splitting_feature = best_splitting_feature(data, features, target, weights)
    if splitting_feature is None:
        return create_leaf(labels, weights)

    values = data[splitting_feature].to_numpy()
    left_mask = values == 0
    right_mask = values == 1
    remaining_features = [feature for feature in features if feature != splitting_feature]
    left_tree = weighted_decision_tree_create(
        data.iloc[left_mask],
        remaining_features,
        target,
        weights[left_mask],
        current_depth + 1,
        max_depth,
    )
    right_tree = weighted_decision_tree_create(
        data.iloc[right_mask],
        remaining_features,
        target,
        weights[right_mask],
        current_depth + 1,
        max_depth,
    )
    return {
        "is_leaf": False,
        "prediction": None,
        "splitting_feature": splitting_feature,
        "left": left_tree,
        "right": right_tree,
    }


def count_nodes(tree):
    """Count all internal and leaf nodes in a decision tree."""
    if tree["is_leaf"]:
        return 1
    return 1 + count_nodes(tree["left"]) + count_nodes(tree["right"])


def classify(tree, row):
    """Classify one row by traversing the decision tree."""
    if tree["is_leaf"]:
        return tree["prediction"]
    if row[tree["splitting_feature"]] == 0:
        return classify(tree["left"], row)
    return classify(tree["right"], row)


def classify_many(tree, data):
    """Classify a DataFrame without applying Python row-by-row."""
    if tree["is_leaf"]:
        return np.full(len(data), tree["prediction"], dtype=np.int8)

    values = data[tree["splitting_feature"]].to_numpy()
    left_mask = values == 0
    predictions = np.empty(len(data), dtype=np.int8)
    predictions[left_mask] = classify_many(tree["left"], data.iloc[left_mask])
    predictions[~left_mask] = classify_many(tree["right"], data.iloc[~left_mask])
    return predictions


def evaluate_classification_error(tree, data, target=TARGET):
    """Return the unweighted fraction of rows classified incorrectly."""
    predictions = classify_many(tree, data)
    return float(np.mean(predictions != data[target].to_numpy()))


def adaboost_with_tree_stumps(data, features, target, num_tree_stumps):
    """Train decision stumps and update/normalize data-point weights each round."""
    if num_tree_stumps < 1:
        raise ValueError("num_tree_stumps must be at least 1.")

    labels = data[target].to_numpy()
    data_weights = np.ones(len(data), dtype=np.float64)
    stump_weights = []
    tree_stumps = []

    for iteration in range(num_tree_stumps):
        stump = weighted_decision_tree_create(
            data,
            features,
            target,
            data_weights,
            max_depth=1,
        )
        predictions = classify_many(stump, data)
        is_correct = predictions == labels
        weighted_error = float(data_weights[~is_correct].sum() / data_weights.sum())

        if weighted_error >= 0.5:
            if iteration == 0:
                raise ValueError(
                    "The best decision stump has weighted error >= 0.5; "
                    "AdaBoost cannot make progress."
                )
            print(
                f"Stopping at iteration {iteration + 1}: "
                f"weighted error is {weighted_error:.6f}."
            )
            break
        if weighted_error <= 0:
            stump_weights.append(float("inf"))
            tree_stumps.append(stump)
            print(f"Stopping at iteration {iteration + 1}: perfect stump found.")
            break

        stump_weight = 0.5 * np.log((1.0 - weighted_error) / weighted_error)
        stump_weights.append(float(stump_weight))
        tree_stumps.append(stump)

        data_weights *= np.where(is_correct, np.exp(-stump_weight), np.exp(stump_weight))
        normalizer = float(data_weights.sum())
        if not np.isfinite(normalizer) or normalizer <= 0:
            raise FloatingPointError("AdaBoost data weights became invalid.")
        data_weights /= normalizer

        print(
            f"Iteration {iteration + 1:02d}: "
            f"weighted error={weighted_error:.6f}, "
            f"stump weight={stump_weight:.6f}, "
            f"split={stump['splitting_feature']}"
        )

    return stump_weights, tree_stumps


def predict_adaboost(stump_weights, tree_stumps, data):
    """Return ensemble labels from the sign of weighted stump predictions."""
    if len(stump_weights) != len(tree_stumps):
        raise ValueError("Each tree stump must have a corresponding stump weight.")
    scores = np.zeros(len(data), dtype=np.float64)
    for stump_weight, tree_stump in zip(stump_weights, tree_stumps):
        scores += stump_weight * classify_many(tree_stump, data)
    return np.where(scores > 0, 1, -1).astype(np.int8)


def print_stump(tree, stump_weight, number):
    """Print a compact readable description of a stump."""
    print(
        f"Stump {number}: split={tree['splitting_feature']}, "
        f"left={tree['left']['prediction']}, "
        f"right={tree['right']['prediction']}, "
        f"weight={stump_weight:.6f}"
    )


def save_error_plot(training_errors, test_errors):
    """Save training and test classification error over boosting iterations."""
    iterations = np.arange(1, len(training_errors) + 1)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(iterations, training_errors, linewidth=2.5, label="Training error")
    axis.plot(iterations, test_errors, linewidth=2.5, label="Test error")
    axis.set_title("Performance of AdaBoost ensemble")
    axis.set_xlabel("Number of decision stumps")
    axis.set_ylabel("Classification error")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=150)
    plt.close(figure)


def main():
    train_data, test_data, features = prepare_data()
    print(
        f"Training rows: {len(train_data):,}; test rows: {len(test_data):,}; "
        f"one-hot features: {len(features)}"
    )
    print(
        "Training labels: "
        f"safe={np.count_nonzero(train_data[TARGET] == 1):,}, "
        f"risky={np.count_nonzero(train_data[TARGET] == -1):,}"
    )
    print(
        "Test labels: "
        f"safe={np.count_nonzero(test_data[TARGET] == 1):,}, "
        f"risky={np.count_nonzero(test_data[TARGET] == -1):,}"
    )

    example_mistakes, example_prediction = intermediate_node_weighted_mistakes(
        np.array([-1, -1, 1, 1, 1]),
        np.array([1.0, 2.0, 0.5, 1.0, 1.0]),
    )
    if (example_mistakes, example_prediction) != (2.5, -1):
        raise AssertionError("Weighted-mistake check failed.")

    uniform_weights = np.ones(len(train_data), dtype=np.float64)
    best_feature = best_splitting_feature(
        train_data,
        features,
        TARGET,
        uniform_weights,
    )
    print(f"Best one-split feature with equal weights: {best_feature}")

    # Demonstrate that zero-weight rows do not determine a tree's split criterion.
    if len(train_data) < 20:
        raise ValueError("The training set must contain at least 20 loans.")
    subset_weights = np.zeros(len(train_data), dtype=np.float64)
    subset_weights[:10] = 1.0
    subset_weights[-10:] = 1.0
    weighted_subset_tree = weighted_decision_tree_create(
        train_data,
        features,
        TARGET,
        subset_weights,
        max_depth=2,
    )
    selected_rows = np.r_[0:10, len(train_data) - 10 : len(train_data)]
    subset_data = train_data.iloc[selected_rows]
    ordinary_subset_tree = weighted_decision_tree_create(
        subset_data,
        features,
        TARGET,
        np.ones(len(subset_data), dtype=np.float64),
        max_depth=2,
    )
    print(
        "Weighted subset-20 error: "
        f"{evaluate_classification_error(weighted_subset_tree, subset_data):.6f}; "
        f"full training error: {evaluate_classification_error(weighted_subset_tree, train_data):.6f}"
    )
    print(
        "Subset-20 tree identical to training on only those 20 rows: "
        f"{weighted_subset_tree == ordinary_subset_tree}"
    )

    stump_weights, tree_stumps = adaboost_with_tree_stumps(
        train_data,
        features,
        TARGET,
        num_tree_stumps=NUM_STUMPS,
    )
    if len(tree_stumps) < 10:
        raise ValueError("AdaBoost stopped before training the requested 10-stump model.")

    print("\nFirst two learned stumps:")
    for index in range(min(2, len(tree_stumps))):
        print_stump(tree_stumps[index], stump_weights[index], index + 1)

    ten_predictions = predict_adaboost(
        stump_weights[:10],
        tree_stumps[:10],
        test_data,
    )
    ten_accuracy = float(np.mean(ten_predictions == test_data[TARGET].to_numpy()))
    print(f"\n10-stump test accuracy: {ten_accuracy:.6f}")
    differences = np.diff(stump_weights[:10])
    if np.all(differences >= -1e-12):
        weight_trend = "monotonically increasing"
    elif np.all(differences <= 1e-12):
        weight_trend = "monotonically decreasing"
    else:
        weight_trend = "neither"
    print(f"First 10 stump weights are {weight_trend}.")

    training_errors = []
    test_errors = []
    for count in range(1, len(tree_stumps) + 1):
        train_predictions = predict_adaboost(
            stump_weights[:count],
            tree_stumps[:count],
            train_data,
        )
        test_predictions = predict_adaboost(
            stump_weights[:count],
            tree_stumps[:count],
            test_data,
        )
        training_error = float(
            np.mean(train_predictions != train_data[TARGET].to_numpy())
        )
        test_error = float(
            np.mean(test_predictions != test_data[TARGET].to_numpy())
        )
        training_errors.append(training_error)
        test_errors.append(test_error)
        print(
            f"Iteration {count:02d}: training error={training_error:.6f}, "
            f"test error={test_error:.6f}"
        )

    save_error_plot(training_errors, test_errors)
    if len(training_errors) > 1:
        changes = np.diff(training_errors)
        if np.all(changes <= 1e-12):
            training_trend = "monotonically decreasing"
        elif training_errors[-1] < training_errors[0]:
            training_trend = "decreasing overall, with some ups and downs"
        elif training_errors[-1] > training_errors[0]:
            training_trend = "increasing overall, with some ups and downs"
        else:
            training_trend = "not monotonic"
    else:
        training_trend = "not enough iterations to determine a trend"
    print(f"\nTraining error trend: {training_trend}.")
    print(
        "Training/test error gap at 30 stumps: "
        f"{training_errors[-1] - test_errors[-1]:+.6f}"
    )
    print(f"Error plot saved to: {PLOT_PATH}")


if __name__ == "__main__":
    main()
