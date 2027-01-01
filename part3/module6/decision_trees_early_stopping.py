"""Train binary safe-loan decision trees with early stopping criteria."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "lending-club-data.csv"
TRAIN_INDEX_PATH = DATA_DIR / "module-6-assignment-train-idx.json"
VALIDATION_INDEX_PATH = DATA_DIR / "module-6-assignment-validation-idx.json"
RAW_FEATURES = ["grade", "term", "home_ownership", "emp_length"]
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
    """Balance the data using the provided indices and one-hot encode categories."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"LendingClub CSV not found: {DATA_PATH}")

    loans = pd.read_csv(DATA_PATH, low_memory=False)
    required_columns = set(RAW_FEATURES) | {"bad_loans"}
    missing_columns = required_columns - set(loans.columns)
    if missing_columns:
        raise ValueError(f"LendingClub CSV is missing columns: {sorted(missing_columns)}")
    if not loans["bad_loans"].isin((0, 1)).all():
        raise ValueError("bad_loans must contain only 0 (safe) and 1 (risky).")

    train_indices = load_indices(TRAIN_INDEX_PATH)
    validation_indices = load_indices(VALIDATION_INDEX_PATH)
    selected_indices = np.concatenate((train_indices, validation_indices))
    if (
        np.any(selected_indices >= len(loans))
        or len(np.unique(selected_indices)) != len(selected_indices)
    ):
        raise ValueError("Train and validation indices are out of range or overlap.")

    selected = loans.iloc[selected_indices]
    labels = np.where(selected["bad_loans"].to_numpy() == 0, 1, -1).astype(np.int8)
    features = []
    encoded_columns = []
    for feature in RAW_FEATURES:
        values = selected[feature].astype("object").where(selected[feature].notna(), None)
        categories = sorted(values.unique().tolist(), key=lambda value: str(value))
        for category in categories:
            features.append(f"{feature}.{category}")
            mask = values.isna() if category is None else values == category
            encoded_columns.append(mask.to_numpy(dtype=np.uint8))

    feature_matrix = np.column_stack(encoded_columns)
    if feature_matrix.shape[1] != 25:
        raise ValueError(
            f"Expected 25 one-hot features, got {feature_matrix.shape[1]}."
        )
    for feature in RAW_FEATURES:
        feature_indices = [
            index for index, name in enumerate(features)
            if name.startswith(f"{feature}.")
        ]
        if not np.all(feature_matrix[:, feature_indices].sum(axis=1) == 1):
            raise ValueError(f"Feature {feature} was not encoded as one-hot.")
    grade_a_index = features.index("grade.A")
    if int(feature_matrix[:, grade_a_index].sum()) != 6422:
        raise ValueError("Balanced data failed the assignment's grade.A checkpoint.")

    train_size = len(train_indices)
    return (
        features,
        feature_matrix[:train_size],
        labels[:train_size],
        feature_matrix[train_size:],
        labels[train_size:],
    )


def intermediate_node_num_mistakes(labels_in_node):
    """Count errors made by predicting the majority label."""
    labels = np.asarray(labels_in_node)
    if labels.size == 0:
        return 0
    safe_count = int(np.count_nonzero(labels == 1))
    risky_count = int(np.count_nonzero(labels == -1))
    return min(safe_count, risky_count)


def reached_minimum_node_size(data_or_size, min_node_size):
    """Return whether a node has no more than the allowed minimum size."""
    size = data_or_size if np.isscalar(data_or_size) else len(data_or_size)
    return size <= min_node_size


def error_reduction(error_before_split, error_after_split):
    """Return the reduction in classification error from a split."""
    return error_before_split - error_after_split


def best_splitting_feature(feature_matrix, labels, feature_indices):
    """Return the feature with the lowest weighted classification error."""
    if len(labels) == 0:
        return None

    best_feature = None
    best_error = float("inf")
    for feature_index in feature_indices:
        left_labels = labels[feature_matrix[:, feature_index] == 0]
        right_labels = labels[feature_matrix[:, feature_index] == 1]
        error = (
            intermediate_node_num_mistakes(left_labels)
            + intermediate_node_num_mistakes(right_labels)
        ) / float(len(labels))
        if error < best_error:
            best_feature = feature_index
            best_error = error
    return best_feature


def create_leaf(target_values):
    """Create a leaf predicting the majority label; ties predict -1."""
    labels = np.asarray(target_values)
    safe_count = int(np.count_nonzero(labels == 1))
    risky_count = int(np.count_nonzero(labels == -1))
    return {
        "is_leaf": True,
        "prediction": 1 if safe_count > risky_count else -1,
        "left": None,
        "right": None,
        "splitting_feature": None,
    }


def decision_tree_create(
    feature_matrix,
    labels,
    feature_names,
    current_depth=0,
    max_depth=10,
    min_node_size=1,
    min_error_reduction=0.0,
):
    """Recursively fit a tree using depth, node-size, and error-gain stops."""
    available_features = list(range(feature_matrix.shape[1]))

    def build(node_features, node_labels, remaining, depth):
        if intermediate_node_num_mistakes(node_labels) == 0:
            return create_leaf(node_labels)
        if not remaining or depth >= max_depth:
            return create_leaf(node_labels)
        if reached_minimum_node_size(len(node_labels), min_node_size):
            return create_leaf(node_labels)

        split_index = best_splitting_feature(node_features, node_labels, remaining)
        if split_index is None:
            return create_leaf(node_labels)

        values = node_features[:, split_index]
        left_mask = values == 0
        right_mask = values == 1
        left_labels = node_labels[left_mask]
        right_labels = node_labels[right_mask]
        error_before = intermediate_node_num_mistakes(node_labels) / float(len(node_labels))
        error_after = (
            intermediate_node_num_mistakes(left_labels)
            + intermediate_node_num_mistakes(right_labels)
        ) / float(len(node_labels))
        if error_reduction(error_before, error_after) <= min_error_reduction:
            return create_leaf(node_labels)

        remaining_features = [index for index in remaining if index != split_index]
        left_tree = build(
            node_features[left_mask],
            left_labels,
            remaining_features,
            depth + 1,
        )
        right_tree = build(
            node_features[right_mask],
            right_labels,
            remaining_features,
            depth + 1,
        )
        return {
            "is_leaf": False,
            "prediction": None,
            "left": left_tree,
            "right": right_tree,
            "splitting_feature": feature_names[split_index],
        }

    if feature_matrix.ndim != 2 or labels.ndim != 1:
        raise ValueError("Features must be 2D and labels must be 1D.")
    if feature_matrix.shape[0] != labels.shape[0]:
        raise ValueError("Feature rows and labels must have equal lengths.")
    if max_depth < 0 or min_node_size < 0:
        raise ValueError("max_depth and min_node_size must be nonnegative.")
    return build(feature_matrix, labels, available_features, current_depth)


def classify(tree, point, feature_names, annotate=False):
    """Classify one feature vector and optionally print its decision path."""
    if tree["is_leaf"]:
        if annotate:
            print(f"At leaf, predicting {tree['prediction']:+d}")
        return tree["prediction"]

    feature_index = feature_names.index(tree["splitting_feature"])
    value = int(point[feature_index])
    if annotate:
        print(f"Split on {tree['splitting_feature']} = {value}")
    branch = tree["left"] if value == 0 else tree["right"]
    return classify(branch, point, feature_names, annotate)


def predict_all(tree, feature_matrix, feature_names):
    """Predict labels for a matrix without row-by-row traversal."""
    predictions = np.empty(feature_matrix.shape[0], dtype=np.int8)

    def assign(node, row_indices):
        if row_indices.size == 0:
            return
        if node["is_leaf"]:
            predictions[row_indices] = node["prediction"]
            return
        column = feature_names.index(node["splitting_feature"])
        left_mask = feature_matrix[row_indices, column] == 0
        assign(node["left"], row_indices[left_mask])
        assign(node["right"], row_indices[~left_mask])

    assign(tree, np.arange(feature_matrix.shape[0]))
    return predictions


def evaluate_classification_error(tree, feature_matrix, labels, feature_names):
    """Return the fraction of examples misclassified by a tree."""
    if labels.size == 0:
        raise ValueError("Cannot evaluate classification error on an empty dataset.")
    return float(
        np.mean(predict_all(tree, feature_matrix, feature_names) != labels)
    )


def count_leaves(tree):
    """Count leaves, the assignment's measure of tree complexity."""
    if tree["is_leaf"]:
        return 1
    return count_leaves(tree["left"]) + count_leaves(tree["right"])


def path_length(tree, point, feature_names):
    """Count the number of splits encountered for one point."""
    if tree["is_leaf"]:
        return 0
    feature_index = feature_names.index(tree["splitting_feature"])
    branch = tree["left"] if point[feature_index] == 0 else tree["right"]
    return 1 + path_length(branch, point, feature_names)


def train_model(feature_matrix, labels, feature_names, **parameters):
    """Train one model and return it with train/validation errors and leaves."""
    return decision_tree_create(
        feature_matrix,
        labels,
        feature_names,
        **parameters,
    )


def print_model_summary(name, model, train_x, train_y, valid_x, valid_y, features):
    """Print split errors and leaf-count complexity for a trained model."""
    train_error = evaluate_classification_error(model, train_x, train_y, features)
    validation_error = evaluate_classification_error(model, valid_x, valid_y, features)
    leaves = count_leaves(model)
    print(
        f"{name}: train_error={train_error:.6f}, "
        f"validation_error={validation_error:.6f}, leaves={leaves}"
    )
    return train_error, validation_error, leaves


def main():
    features, train_x, train_y, validation_x, validation_y = prepare_data()
    print(
        f"Training rows: {len(train_y):,}; validation rows: {len(validation_y):,}; "
        f"binary features: {len(features)}"
    )
    print(
        "Training labels: "
        f"safe={np.count_nonzero(train_y == 1):,}, "
        f"risky={np.count_nonzero(train_y == -1):,}"
    )

    stopping_test_tree = train_model(
        train_x,
        train_y,
        features,
        max_depth=2,
        min_node_size=10,
        min_error_reduction=0.0,
    )
    stopping_test_leaves = count_leaves(stopping_test_tree)
    print(f"Early-stopping depth-2 checkpoint leaves: {stopping_test_leaves} (expected 4)")
    if stopping_test_leaves != 4:
        raise AssertionError("The early-stopping depth-2 leaf checkpoint failed.")

    new_tree = train_model(
        train_x,
        train_y,
        features,
        max_depth=6,
        min_node_size=100,
        min_error_reduction=0.0,
    )
    old_tree = train_model(
        train_x,
        train_y,
        features,
        max_depth=6,
        min_node_size=0,
        min_error_reduction=-1,
    )
    first_validation_path_new = path_length(new_tree, validation_x[0], features)
    first_validation_path_old = path_length(old_tree, validation_x[0], features)
    print("\nEarly-stopping comparison:")
    print(
        f"  validation[0] path lengths: new={first_validation_path_new}, "
        f"old={first_validation_path_old}"
    )
    print("  New-tree validation[0] path:")
    classify(new_tree, validation_x[0], features, annotate=True)
    print("  Old-tree validation[0] path:")
    classify(old_tree, validation_x[0], features, annotate=True)
    print(
        f"  validation errors: new="
        f"{evaluate_classification_error(new_tree, validation_x, validation_y, features):.6f}, "
        f"old="
        f"{evaluate_classification_error(old_tree, validation_x, validation_y, features):.6f}"
    )
    print(
        "  maximum splits at max_depth=6: "
        f"{max(path_length(new_tree, row, features) for row in validation_x)}"
    )

    depth_models = {
        "model_1 (depth 2)": train_model(
            train_x, train_y, features, max_depth=2, min_node_size=0, min_error_reduction=-1
        ),
        "model_2 (depth 6)": old_tree,
        "model_3 (depth 14)": train_model(
            train_x, train_y, features, max_depth=14, min_node_size=0, min_error_reduction=-1
        ),
    }
    print("\nMaximum-depth experiments:")
    depth_results = {
        name: print_model_summary(
            name, model, train_x, train_y, validation_x, validation_y, features
        )
        for name, model in depth_models.items()
    }
    print(
        "  Lowest validation error: "
        f"{min(depth_results, key=lambda name: depth_results[name][1])}"
    )
    print(
        "  Largest tree by leaves: "
        f"{max(depth_results, key=lambda name: depth_results[name][2])}"
    )

    error_models = {
        "model_4 (gain -1)": train_model(
            train_x, train_y, features, max_depth=6, min_node_size=0, min_error_reduction=-1
        ),
        "model_5 (gain 0)": train_model(
            train_x, train_y, features, max_depth=6, min_node_size=0, min_error_reduction=0
        ),
        "model_6 (gain 5)": train_model(
            train_x, train_y, features, max_depth=6, min_node_size=0, min_error_reduction=5
        ),
    }
    print("\nMinimum-error-reduction experiments:")
    error_results = {
        name: print_model_summary(
            name, model, train_x, train_y, validation_x, validation_y, features
        )
        for name, model in error_models.items()
    }

    size_models = {
        "model_7 (min size 0)": old_tree,
        "model_8 (min size 2000)": train_model(
            train_x, train_y, features, max_depth=6, min_node_size=2000, min_error_reduction=-1
        ),
        "model_9 (min size 50000)": train_model(
            train_x, train_y, features, max_depth=6, min_node_size=50000, min_error_reduction=-1
        ),
    }
    print("\nMinimum-node-size experiments:")
    size_results = {
        name: print_model_summary(
            name, model, train_x, train_y, validation_x, validation_y, features
        )
        for name, model in size_models.items()
    }
    print(
        "  Lowest validation error: "
        f"{min(size_results, key=lambda name: size_results[name][1])}"
    )


if __name__ == "__main__":
    main()
