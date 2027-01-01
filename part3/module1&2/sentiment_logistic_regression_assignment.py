"""Product-review sentiment assignment using pandas and scikit-learn."""

import json
import string
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression


DATA_DIR = Path(__file__).parent
DATA_PATH = DATA_DIR / "amazon_baby.csv"
TRAIN_INDEX_PATH = DATA_DIR / "module-2-assignment-train-idx.json"
TEST_INDEX_PATH = DATA_DIR / "module-2-assignment-test-idx.json"

SIGNIFICANT_WORDS = [
    "love",
    "great",
    "easy",
    "old",
    "little",
    "perfect",
    "loves",
    "well",
    "able",
    "car",
    "broke",
    "less",
    "even",
    "waste",
    "disappointed",
    "work",
    "product",
    "money",
    "would",
    "return",
]


def remove_punctuation(text):
    """Strip ASCII punctuation, returning an empty string for missing text."""
    if pd.isna(text):
        return ""
    return str(text).translate(str.maketrans("", "", string.punctuation))


def load_index_file(path):
    """Load and validate a provided zero-based split-index JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Required split file not found: {path}")
    indices = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError(f"Split indices must be a one-dimensional nonnegative list: {path}")
    return indices


def positive_probability(model, matrix):
    """Calculate positive-class probabilities from logistic decision scores."""
    scores = model.decision_function(matrix)
    probabilities = np.empty_like(scores, dtype=np.float64)
    nonnegative = scores >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-scores[nonnegative]))
    exp_scores = np.exp(scores[~nonnegative])
    probabilities[~nonnegative] = exp_scores / (1.0 + exp_scores)
    return scores, probabilities


def classification_accuracy(model, matrix, labels):
    """Return the fraction of examples classified correctly."""
    actual = np.asarray(labels)
    predicted = model.predict(matrix)
    return float(np.mean(predicted == actual))


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Amazon reviews CSV not found: {DATA_PATH}")

    products = pd.read_csv(DATA_PATH)
    required_columns = {"name", "review", "rating"}
    missing = required_columns - set(products.columns)
    if missing:
        raise ValueError(f"Amazon CSV is missing columns: {sorted(missing)}")

    # Clean review text, remove neutral reviews, and assign the +/-1 labels.
    products["review"] = products["review"].fillna("")
    products["review_clean"] = products["review"].map(remove_punctuation)
    products = products.loc[products["rating"] != 3].copy()
    products["sentiment"] = np.where(products["rating"] > 3, 1, -1)
    products.reset_index(drop=True, inplace=True)

    train_indices = load_index_file(TRAIN_INDEX_PATH)
    test_indices = load_index_file(TEST_INDEX_PATH)
    combined_indices = np.concatenate([train_indices, test_indices])
    if (
        len(combined_indices) != len(products)
        or not np.array_equal(np.sort(combined_indices), np.arange(len(products)))
    ):
        raise ValueError(
            "Provided train/test indices do not partition the neutral-filtered dataset."
        )

    train_data = products.iloc[train_indices].reset_index(drop=True)
    test_data = products.iloc[test_indices].reset_index(drop=True)
    print(f"Non-neutral reviews: {len(products):,}")
    print(f"Training reviews: {len(train_data):,}")
    print(f"Test reviews: {len(test_data):,}")

    # Learn the full vocabulary from training reviews only, retaining single letters.
    vectorizer = CountVectorizer(token_pattern=r"\b\w+\b")
    train_matrix = vectorizer.fit_transform(train_data["review_clean"])
    test_matrix = vectorizer.transform(test_data["review_clean"])
    # Increase the iteration cap because the full sparse vocabulary did not
    # converge within scikit-learn's default 100 iterations on this dataset.
    sentiment_model = LogisticRegression(max_iter=1000)
    sentiment_model.fit(train_matrix, train_data["sentiment"])

    nonnegative_weight_count = int(np.count_nonzero(sentiment_model.coef_[0] >= 0))
    print(f"\nFull vocabulary size: {train_matrix.shape[1]:,}")
    print(f"Full-model coefficients >= 0: {nonnegative_weight_count:,}")

    # Inspect score, class, and probability predictions for test rows 11-13.
    sample_test_data = test_data.iloc[10:13]
    sample_test_matrix = vectorizer.transform(sample_test_data["review_clean"])
    sample_scores, sample_probabilities = positive_probability(
        sentiment_model,
        sample_test_matrix,
    )
    score_predictions = np.where(sample_scores > 0, 1, -1)
    model_predictions = sentiment_model.predict(sample_test_matrix)
    if not np.array_equal(score_predictions, model_predictions):
        raise AssertionError("Decision-score predictions differ from model predictions.")
    model_probabilities = sentiment_model.predict_proba(sample_test_matrix)[
        :, np.flatnonzero(sentiment_model.classes_ == 1)[0]
    ]
    if not np.allclose(sample_probabilities, model_probabilities, atol=1e-12):
        raise AssertionError("Calculated probabilities differ from model probabilities.")

    print("\nSample test rows 11-13")
    print(f"Decision scores: {sample_scores.tolist()}")
    print(f"Predicted labels: {score_predictions.tolist()}")
    print(f"Positive probabilities: {sample_probabilities.tolist()}")
    print(
        "Lowest positive probability is sample: "
        f"{int(np.argmin(sample_probabilities)) + 1}"
    )

    # List product names represented among the top and bottom 20 test reviews.
    _, test_probabilities = positive_probability(sentiment_model, test_matrix)
    test_data = test_data.copy()
    test_data["positive_probability"] = test_probabilities
    top_positive = test_data.nlargest(20, "positive_probability")
    top_negative = test_data.nsmallest(20, "positive_probability")
    print("\nProduct names among the 20 most positive reviews:")
    print(top_positive["name"].fillna("(unknown)").tolist())
    print("\nProduct names among the 20 most negative reviews:")
    print(top_negative["name"].fillna("(unknown)").tolist())

    # Evaluate the full-vocabulary classifier.
    full_train_accuracy = classification_accuracy(
        sentiment_model,
        train_matrix,
        train_data["sentiment"],
    )
    full_test_accuracy = classification_accuracy(
        sentiment_model,
        test_matrix,
        test_data["sentiment"],
    )
    print("\nFull-vocabulary model accuracy")
    print(f"Training: {full_train_accuracy:.6f}")
    print(f"Test:     {full_test_accuracy:.6f}")

    # Train and evaluate the model restricted to the assignment's 20 words.
    subset_vectorizer = CountVectorizer(vocabulary=SIGNIFICANT_WORDS)
    subset_train_matrix = subset_vectorizer.fit_transform(
        train_data["review_clean"]
    )
    subset_test_matrix = subset_vectorizer.transform(test_data["review_clean"])
    simple_model = LogisticRegression(max_iter=1000)
    simple_model.fit(subset_train_matrix, train_data["sentiment"])

    simple_coefficients = simple_model.coef_[0]
    coefficient_table = sorted(
        zip(SIGNIFICANT_WORDS, simple_coefficients),
        key=lambda item: item[1],
        reverse=True,
    )
    positive_simple_words = [
        word for word, coefficient in coefficient_table if coefficient > 0
    ]
    simple_train_accuracy = classification_accuracy(
        simple_model,
        subset_train_matrix,
        train_data["sentiment"],
    )
    simple_test_accuracy = classification_accuracy(
        simple_model,
        subset_test_matrix,
        test_data["sentiment"],
    )

    print("\nSignificant-word coefficients (descending)")
    for word, coefficient in coefficient_table:
        print(f"  {word:>14}: {coefficient: .8f}")
    print(f"Positive significant-word coefficients: {len(positive_simple_words)}")
    print(f"Positive words: {positive_simple_words}")
    print("\nModel accuracy comparison")
    print(
        f"Training: full={full_train_accuracy:.6f}, "
        f"20-word={simple_train_accuracy:.6f}"
    )
    print(
        f"Test:     full={full_test_accuracy:.6f}, "
        f"20-word={simple_test_accuracy:.6f}"
    )

    majority_class = int(train_data["sentiment"].mode().iloc[0])
    majority_test_accuracy = float(
        np.mean(test_data["sentiment"].to_numpy() == majority_class)
    )
    print(f"\nMajority-class test accuracy: {majority_test_accuracy:.6f}")


if __name__ == "__main__":
    main()
