"""Build and evaluate a binary decision tree for safe-loan classification."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "lending-club-data.csv"
TRAIN_INDEX_PATH = DATA_DIR / "module-5-assignment-1-train-idx.json"
TEST_INDEX_PATH = DATA_DIR / "module-5-assignment-1-validation-idx.json"
RAW_FEATURES = ["grade", "term", "home_ownership", "emp_length"]
TARGET = "safe_loans"
MAX_DEPTH = 6


def load_indices(path):
    """Load and validate a zero-based row-index JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Split-index file not found: {path}")
    indices = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError(f"Split indices must be a one-dimensional nonnegative list: {path}")
    return indices


def prepare_data():
    """Create the balanced one-hot data and use the supplied split indices."""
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
    test_indices = load_indices(TEST_INDEX_PATH)
    selected_indices = np.concatenate((train_indices, test_indices))
    if (
        np.any(selected_indices >= len(loans))
        or len(np.unique(selected_indices)) != len(selected_indices)
    ):
        raise ValueError("Train and test indices are out of range or overlap.")

    data = loans.iloc[selected_indices][RAW_FEATURES].copy()
    data[TARGET] = np.where(loans.iloc[selected_indices]["bad_loans"].to_numpy() == 0, 1, -1)

    # Include missing employment length as its own category, as in SFrame unpack().
    feature_names = []
    encoded_columns = {}
    for feature in RAW_FEATURES:
        values = data[feature].astype("object").where(data[feature].notna(), None)
        categories = sorted(values.unique().tolist(), key=lambda value: str(value))
        for category in categories:
            column_name = f"{feature}.{category}"
            category_mask = values.isna() if category is None else values == category
            encoded_columns[column_name] = category_mask.astype(np.uint8)
            feature_names.append(column_name)

    encoded_data = pd.DataFrame(encoded_columns, index=data.index)
    encoded_data[TARGET] = data[TARGET].to_numpy()
    if len(feature_names) != 25:
        raise ValueError(
            f"Expected 25 one-hot features, but generated {len(feature_names)}."
        )
    for feature in RAW_FEATURES:
        category_columns = [
            name for name in feature_names if name.startswith(f"{feature}.")
        ]
        if not encoded_data[category_columns].sum(axis=1).eq(1).all():
            raise ValueError(f"Feature {feature} was not encoded as one-hot.")
    if int(encoded_data["grade.A"].sum()) != 6422:
        raise ValueError("The balanced data failed the assignment's grade.A checkpoint.")

    train_size = len(train_indices)
    train_data = encoded_data.iloc[:train_size].reset_index(drop=True)
    test_data = encoded_data.iloc[train_size:].reset_index(drop=True)
    return feature_names, train_data, test_data


def intermediate_node_num_mistakes(labels_in_node):
    """Count errors made by the majority-class prediction at a node."""
    labels = np.asarray(labels_in_node)
    if labels.size == 0:
        return 0
    safe_count = int(np.count_nonzero(labels == 1))
    risky_count = int(np.count_nonzero(labels == -1))
    return min(safe_count, risky_count)


def best_splitting_feature(data, features, target):
    """Choose the binary feature with the lowest weighted classification error."""
    if len(data) == 0:
        return None

    labels = data[target].to_numpy()
    best_feature = None
    best_error = float("inf")
    num_data_points = float(len(data))
    for feature in features:
        values = data[feature].to_numpy()
        left_labels = labels[values == 0]
        right_labels = labels[values == 1]
        error = (
            intermediate_node_num_mistakes(left_labels)
            + intermediate_node_num_mistakes(right_labels)
        ) / num_data_points
        if error < best_error:
            best_feature = feature
            best_error = error
    return best_feature


def create_leaf(target_values):
    """Create a leaf predicting the majority label (ties go to -1)."""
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


def decision_tree_create(data, features, target, current_depth=0, max_depth=10):
    """Recursively build a binary decision tree using classification error."""
    labels = data[target].to_numpy()
    if intermediate_node_num_mistakes(labels) == 0:
        return create_leaf(labels)
    if not features or current_depth >= max_depth or len(data) == 0:
        return create_leaf(labels)

    splitting_feature = best_splitting_feature(data, features, target)
    if splitting_feature is None:
        return create_leaf(labels)

    left_split = data.loc[data[splitting_feature] == 0]
    right_split = data.loc[data[splitting_feature] == 1]
    if left_split.empty or right_split.empty:
        return create_leaf(labels)

    remaining_features = [feature for feature in features if feature != splitting_feature]
    left_tree = decision_tree_create(
        left_split,
        remaining_features,
        target,
        current_depth + 1,
        max_depth,
    )
    right_tree = decision_tree_create(
        right_split,
        remaining_features,
        target,
        current_depth + 1,
        max_depth,
    )
    return {
        "is_leaf": False,
        "prediction": None,
        "left": left_tree,
        "right": right_tree,
        "splitting_feature": splitting_feature,
    }


def classify(tree, point, annotate=False):
    """Classify one feature row, optionally printing the path to its leaf."""
    if tree["is_leaf"]:
        if annotate:
            print(f"At leaf, predicting {tree['prediction']:+d}")
        return tree["prediction"]

    feature = tree["splitting_feature"]
    value = int(point[feature])
    if annotate:
        print(f"Split on {feature} = {value}")
    branch = "left" if value == 0 else "right"
    return classify(tree[branch], point, annotate)


def evaluate_classification_error(tree, data, target):
    """Return the fraction of examples misclassified by the tree."""
    if len(data) == 0:
        raise ValueError("Cannot evaluate classification error on an empty dataset.")
    predictions = np.fromiter(
        (classify(tree, row) for _, row in data.iterrows()),
        dtype=np.int8,
        count=len(data),
    )
    return float(np.mean(predictions != data[target].to_numpy()))


def count_nodes(tree):
    """Count all decision and leaf nodes in a tree."""
    if tree["is_leaf"]:
        return 1
    return 1 + count_nodes(tree["left"]) + count_nodes(tree["right"])


def print_stump(tree, name="root"):
    """Print the root split and its immediate child predictions."""
    if tree["is_leaf"]:
        print(f"{name}: leaf, label {tree['prediction']:+d}")
        return
    print(f"{name}: split on {tree['splitting_feature']}")
    for branch in ("left", "right"):
        child = tree[branch]
        label = f"leaf, label {child['prediction']:+d}" if child["is_leaf"] else "subtree"
        print(f"  {branch} (feature = {0 if branch == 'left' else 1}): {label}")


def branch_feature_path(tree, branch):
    """Return split-feature names along an all-left or all-right tree path."""
    path = []
    current = tree
    while not current["is_leaf"]:
        path.append(current["splitting_feature"])
        current = current[branch]
    return path


def main():
    features, train_data, test_data = prepare_data()
    safe_fraction = float(np.mean(train_data[TARGET].to_numpy() == 1))
    print(f"Balanced rows: {len(train_data) + len(test_data):,}")
    print(f"One-hot binary features: {len(features)}")
    print(f"Training rows: {len(train_data):,}; test rows: {len(test_data):,}")
    print(f"Training safe-loan fraction: {safe_fraction:.4f}")
    mistake_test_labels = [
        [-1, -1, 1, 1, 1],
        [-1, -1, 1, 1, 1, 1, 1],
        [-1, -1, -1, -1, -1, 1, 1],
    ]
    mistake_test_results = [
        intermediate_node_num_mistakes(labels)
        for labels in mistake_test_labels
    ]
    print(f"Intermediate-node tests: {mistake_test_results}")

    sample_tree = decision_tree_create(
        train_data,
        features,
        TARGET,
        max_depth=3,
    )
    sample_node_count = count_nodes(sample_tree)
    print(f"Depth-3 checkpoint node count: {sample_node_count} (expected 13)")
    if sample_node_count != 13:
        raise AssertionError("The depth-3 tree does not match the notebook checkpoint.")

    my_decision_tree = decision_tree_create(
        train_data,
        features,
        TARGET,
        max_depth=MAX_DEPTH,
    )
    first_test_point = test_data.iloc[0]
    print(f"\nDepth-{MAX_DEPTH} tree nodes: {count_nodes(my_decision_tree)}")
    print(f"Test row 0 prediction: {classify(my_decision_tree, first_test_point):+d}")
    print("Test row 0 prediction path:")
    classify(my_decision_tree, first_test_point, annotate=True)
    print(
        "Test classification error: "
        f"{evaluate_classification_error(my_decision_tree, test_data, TARGET):.2f}"
    )

    print("\nRoot decision stump:")
    print_stump(my_decision_tree)
    print(
        "First three left-most splits: "
        f"{branch_feature_path(my_decision_tree, 'left')[:3]}"
    )
    print(
        "First three right-most splits: "
        f"{branch_feature_path(my_decision_tree, 'right')[:3]}"
    )


if __name__ == "__main__":
    main()
