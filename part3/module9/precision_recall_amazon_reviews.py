"""Explore logistic-regression precision and recall on Amazon baby reviews."""

import json
import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score


DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "amazon_baby.csv"
TRAIN_INDEX_PATH = DATA_DIR / "module-9-assignment-train-idx.json"
TEST_INDEX_PATH = DATA_DIR / "module-9-assignment-test-idx.json"
ALL_PLOT_PATH = DATA_DIR / "precision_recall_all.png"
BABY_PLOT_PATH = DATA_DIR / "precision_recall_baby.png"

TARGET = "sentiment"
THRESHOLD_VALUES = np.linspace(0.5, 1.0, num=100)
PRECISION_TARGET = 0.965


def remove_punctuation(text):
    """Remove ASCII punctuation, preserving letters, digits, and whitespace."""
    if pd.isna(text):
        return ""
    translator = str.maketrans("", "", string.punctuation)
    return str(text).translate(translator)


def load_indices(path):
    """Load and validate a zero-based train/test index JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Split-index file not found: {path}")
    indices = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError(f"Split indices must be a one-dimensional nonnegative list: {path}")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"Split indices contain duplicates: {path}")
    return indices


def prepare_data():
    """Clean text, assign labels, and apply the course-provided data splits."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Amazon review CSV not found: {DATA_PATH}")

    products = pd.read_csv(DATA_PATH, low_memory=False)
    required_columns = {"name", "review", "rating"}
    missing_columns = required_columns - set(products.columns)
    if missing_columns:
        raise ValueError(f"Amazon review CSV is missing columns: {sorted(missing_columns)}")
    if products["rating"].isna().any() or not products["rating"].between(1, 5).all():
        raise ValueError("Ratings must be non-missing values from 1 through 5.")

    products["review_clean"] = products["review"].map(remove_punctuation)
    products = products.loc[products["rating"] != 3].reset_index(drop=True)
    products[TARGET] = np.where(products["rating"].to_numpy() > 3, 1, -1).astype(np.int8)

    train_indices = load_indices(TRAIN_INDEX_PATH)
    test_indices = load_indices(TEST_INDEX_PATH)
    all_indices = np.concatenate((train_indices, test_indices))
    if np.any(all_indices >= len(products)):
        raise ValueError("A train/test index is outside the non-neutral review dataset.")
    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError("Train and test indices overlap.")

    return (
        products.iloc[train_indices].reset_index(drop=True),
        products.iloc[test_indices].reset_index(drop=True),
    )


def apply_threshold(probabilities, threshold):
    """Predict +1 when its probability is at least threshold, otherwise -1."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 1 or not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be a finite one-dimensional array.")
    return np.where(probabilities >= threshold, 1, -1).astype(np.int8)


def precision_recall_at_threshold(labels, probabilities, threshold):
    """Calculate positive-class precision and recall at one probability threshold."""
    predictions = apply_threshold(probabilities, threshold)
    return (
        precision_score(labels, predictions, pos_label=1, zero_division=0),
        recall_score(labels, predictions, pos_label=1, zero_division=0),
    )


def precision_recall_curve_values(labels, probabilities):
    """Return precision and recall for each configured threshold."""
    precision_values = []
    recall_values = []
    for threshold in THRESHOLD_VALUES:
        precision, recall = precision_recall_at_threshold(
            labels,
            probabilities,
            float(threshold),
        )
        precision_values.append(float(precision))
        recall_values.append(float(recall))
    return precision_values, recall_values


def minimum_threshold_for_precision(precision_values):
    """Find the first configured threshold that reaches the target precision."""
    eligible = np.flatnonzero(np.asarray(precision_values) >= PRECISION_TARGET)
    if not len(eligible):
        return None
    return float(THRESHOLD_VALUES[int(eligible[0])])


def save_precision_recall_plot(precision_values, recall_values, title, path):
    """Save a connected precision-versus-recall plot."""
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(
        precision_values,
        recall_values,
        "-",
        linewidth=3,
        color="#B0017F",
    )
    axis.set_title(title)
    axis.set_xlabel("Precision")
    axis.set_ylabel("Recall")
    axis.locator_params(axis="x", nbins=5)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    train_data, test_data = prepare_data()
    print(
        f"Training rows: {len(train_data):,}; test rows: {len(test_data):,}; "
        f"training reviews with empty text: "
        f"{int((train_data['review_clean'] == '').sum()):,}"
    )
    print(
        "Test labels: "
        f"positive={int((test_data[TARGET] == 1).sum()):,}, "
        f"negative={int((test_data[TARGET] == -1).sum()):,}"
    )

    vectorizer = CountVectorizer(token_pattern=r"\b\w+\b")
    train_matrix = vectorizer.fit_transform(train_data["review_clean"])
    test_matrix = vectorizer.transform(test_data["review_clean"])
    print(
        f"Vocabulary size: {len(vectorizer.vocabulary_):,}; "
        f"training matrix: {train_matrix.shape}"
    )

    model = LogisticRegression()
    model.fit(train_matrix, train_data[TARGET].to_numpy())
    test_labels = test_data[TARGET].to_numpy()
    test_predictions = model.predict(test_matrix)
    baseline = float(np.mean(test_labels == 1))
    accuracy = float(accuracy_score(test_labels, test_predictions))
    confusion = confusion_matrix(test_labels, test_predictions, labels=[-1, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in confusion.ravel()
    )
    mistake_cost = false_positive * 100 + false_negative

    print("\nDefault-threshold test results")
    print(f"  accuracy: {accuracy:.6f}")
    print(f"  majority-class baseline: {baseline:.6f}")
    print(f"  better than baseline: {accuracy > baseline}")
    print("  confusion matrix (rows=true [-1,+1], columns=predicted [-1,+1]):")
    print(confusion)
    print(f"  false positives: {false_positive:,}")
    print(f"  false negatives: {false_negative:,}")
    print(f"  mistake cost: ${mistake_cost:,}")

    positive_class_index = int(np.flatnonzero(model.classes_ == 1)[0])
    test_probabilities = model.predict_proba(test_matrix)[:, positive_class_index]
    false_positive_fraction = false_positive / max(
        1,
        false_positive + true_positive,
    )
    default_precision, default_recall = precision_recall_at_threshold(
        test_labels,
        test_probabilities,
        0.5,
    )
    high_precision, high_recall = precision_recall_at_threshold(
        test_labels,
        test_probabilities,
        0.9,
    )
    positive_at_default = int(np.count_nonzero(apply_threshold(test_probabilities, 0.5) == 1))
    positive_at_high = int(np.count_nonzero(apply_threshold(test_probabilities, 0.9) == 1))

    print("\nPrecision and recall")
    print(f"  false-positive fraction among predicted positives: {false_positive_fraction:.2f}")
    print(f"  precision at 0.5: {default_precision:.6f}")
    print(f"  recall at 0.5: {default_recall:.6f}")
    print(f"  precision at 0.9: {high_precision:.6f}")
    print(f"  recall at 0.9: {high_recall:.6f}")
    print(f"  positive predictions at threshold 0.5: {positive_at_default:,}")
    print(f"  positive predictions at threshold 0.9: {positive_at_high:,}")
    print(f"  recall when predicting +1 for every review: 1.000000")

    precision_values, recall_values = precision_recall_curve_values(
        test_labels,
        test_probabilities,
    )
    all_threshold = minimum_threshold_for_precision(precision_values)
    print("\nThreshold sweep on all test reviews")
    if all_threshold is None:
        print("  no tested threshold reached 96.5% precision")
    else:
        print(f"  smallest threshold reaching 96.5% precision: {all_threshold:.3f}")
    predictions_at_098 = apply_threshold(test_probabilities, 0.98)
    false_negatives_at_098 = int(
        np.count_nonzero((test_labels == 1) & (predictions_at_098 == -1))
    )
    print(f"  false negatives at threshold 0.98: {false_negatives_at_098:,}")
    save_precision_recall_plot(
        precision_values,
        recall_values,
        "Precision-recall curve (all reviews)",
        ALL_PLOT_PATH,
    )

    baby_mask = test_data["name"].fillna("").str.contains(
        "baby",
        case=False,
        regex=False,
    )
    baby_reviews = test_data.loc[baby_mask].reset_index(drop=True)
    if baby_reviews.empty:
        raise ValueError("No test reviews with 'baby' in the product name were found.")
    baby_matrix = vectorizer.transform(baby_reviews["review_clean"])
    baby_probabilities = model.predict_proba(baby_matrix)[:, positive_class_index]
    baby_labels = baby_reviews[TARGET].to_numpy()
    baby_precision, baby_recall = precision_recall_curve_values(
        baby_labels,
        baby_probabilities,
    )
    baby_threshold = minimum_threshold_for_precision(baby_precision)
    print("\nThreshold sweep for product names containing 'baby'")
    print(f"  baby reviews: {len(baby_reviews):,}")
    if baby_threshold is None:
        print("  no tested threshold reached 96.5% precision")
    else:
        print(f"  smallest threshold reaching 96.5% precision: {baby_threshold:.3f}")
        if all_threshold is not None:
            relation = "smaller" if baby_threshold < all_threshold else "larger"
            if baby_threshold == all_threshold:
                relation = "the same as"
            print(f"  compared with all reviews, this threshold is {relation}")
    save_precision_recall_plot(
        baby_precision,
        baby_recall,
        "Precision-recall curve (baby products)",
        BABY_PLOT_PATH,
    )
    print(f"\nSaved plots:\n  {ALL_PLOT_PATH}\n  {BABY_PLOT_PATH}")


if __name__ == "__main__":
    main()
