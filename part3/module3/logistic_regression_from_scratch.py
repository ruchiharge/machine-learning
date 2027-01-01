"""Train a product-review sentiment classifier with NumPy gradient ascent."""

import json
import string
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "amazon_baby_subset.csv"
WORDS_PATH = DATA_DIR / "important_words.json"
STEP_SIZE = 1e-7
MAX_ITERATIONS = 301


def remove_punctuation(text):
    """Remove punctuation, treating missing review text as empty."""
    if pd.isna(text):
        return ""
    return str(text).translate(str.maketrans("", "", string.punctuation))


def load_important_words(path):
    """Load and validate the assignment's vocabulary."""
    if not path.is_file():
        raise FileNotFoundError(f"Important-words file not found: {path}")
    words = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(words, list)
        or not words
        or any(not isinstance(word, str) or not word for word in words)
        or len(words) != len(set(words))
    ):
        raise ValueError("The important-words file must contain unique nonempty strings.")
    return words


def get_numpy_data(dataframe, features, label):
    """Return a feature matrix with an intercept and a one-dimensional label array."""
    if "constant" in dataframe.columns:
        raise ValueError("Input data already contains a 'constant' feature column.")
    if label not in dataframe.columns:
        raise ValueError(f"Label column not found: {label}")
    missing_features = set(features) - set(dataframe.columns)
    if missing_features:
        raise ValueError(f"Feature columns not found: {sorted(missing_features)}")

    dataframe.insert(0, "constant", 1.0)
    feature_names = ["constant", *features]
    feature_matrix = dataframe[feature_names].to_numpy(dtype=np.float64)
    label_array = dataframe[label].to_numpy()
    return feature_matrix, label_array


def prepare_data(data_path, important_words):
    """Clean reviews, count assignment words, and construct NumPy arrays."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Amazon review CSV not found: {data_path}")

    products = pd.read_csv(data_path)
    required_columns = {"review", "sentiment"}
    missing_columns = required_columns - set(products.columns)
    if missing_columns:
        raise ValueError(f"Amazon review CSV is missing columns: {sorted(missing_columns)}")

    products["review_clean"] = products["review"].map(remove_punctuation)
    vectorizer = CountVectorizer(
        vocabulary={word: index for index, word in enumerate(important_words)},
        token_pattern=r"(?u)\b\w+\b",
        lowercase=False,
        dtype=np.float64,
    )
    word_counts = vectorizer.fit_transform(products["review_clean"]).toarray()

    feature_data = pd.DataFrame(word_counts, columns=important_words)
    feature_data["sentiment"] = products["sentiment"].to_numpy()
    feature_matrix, sentiment = get_numpy_data(
        feature_data,
        important_words,
        "sentiment",
    )
    if not np.isin(sentiment, (-1, 1)).all():
        raise ValueError("Sentiment labels must be either -1 or +1.")
    return products, feature_matrix, sentiment


def predict_probability(feature_matrix, coefficients):
    """Estimate P(sentiment = +1) for each row using the logistic link."""
    scores = feature_matrix @ coefficients
    probabilities = np.empty_like(scores, dtype=np.float64)
    nonnegative = scores >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-scores[nonnegative]))
    exp_scores = np.exp(scores[~nonnegative])
    probabilities[~nonnegative] = exp_scores / (1.0 + exp_scores)
    return probabilities


def feature_derivative(errors, feature):
    """Compute the log-likelihood derivative for one feature coefficient."""
    return float(np.dot(errors, feature))


def compute_log_likelihood(feature_matrix, sentiment, coefficients):
    """Compute the logistic-regression log likelihood stably."""
    scores = feature_matrix @ coefficients
    indicator = sentiment == 1
    return float(
        np.sum((indicator - 1) * scores - np.logaddexp(0.0, -scores))
    )


def logistic_regression(
    feature_matrix,
    sentiment,
    initial_coefficients,
    step_size,
    max_iter,
):
    """Fit coefficients by gradient ascent on the log likelihood."""
    coefficients = np.asarray(initial_coefficients, dtype=np.float64).copy()
    if feature_matrix.ndim != 2 or sentiment.ndim != 1:
        raise ValueError("Features must be 2D and sentiment labels must be 1D.")
    if feature_matrix.shape[0] != sentiment.shape[0]:
        raise ValueError("Feature rows and sentiment labels must have equal lengths.")
    if feature_matrix.shape[1] != coefficients.size:
        raise ValueError("The coefficient count must match the number of features.")
    if step_size <= 0 or max_iter < 1:
        raise ValueError("step_size must be positive and max_iter must be at least 1.")

    log_interval = max(1, max_iter // 6)
    previous_log_likelihood = compute_log_likelihood(
        feature_matrix,
        sentiment,
        coefficients,
    )
    print(f"Iteration 0 log likelihood: {previous_log_likelihood:.6f}")

    for iteration in range(max_iter):
        predictions = predict_probability(feature_matrix, coefficients)
        errors = (sentiment == 1) - predictions
        for feature_index in range(coefficients.size):
            derivative = feature_derivative(
                errors,
                feature_matrix[:, feature_index],
            )
            coefficients[feature_index] += step_size * derivative

        if (
            (iteration + 1) % log_interval == 0
            or iteration + 1 == max_iter
        ):
            log_likelihood = compute_log_likelihood(
                feature_matrix,
                sentiment,
                coefficients,
            )
            if log_likelihood < previous_log_likelihood - 1e-8:
                raise ArithmeticError(
                    "Log likelihood decreased during gradient ascent."
                )
            print(
                f"Iteration {iteration + 1} log likelihood: "
                f"{log_likelihood:.6f}"
            )
            previous_log_likelihood = log_likelihood

    return coefficients


def predict_sentiment(feature_matrix, coefficients):
    """Classify rows as +1 when their score is positive, otherwise -1."""
    scores = feature_matrix @ coefficients
    return np.where(scores > 0, 1, -1)


def main():
    important_words = load_important_words(WORDS_PATH)
    products, feature_matrix, sentiment = prepare_data(DATA_PATH, important_words)
    feature_matrix = np.asfortranarray(feature_matrix)

    perfect_index = important_words.index("perfect")
    perfect_count = int(np.count_nonzero(feature_matrix[:, perfect_index + 1] > 0))
    print(f"Reviews: {len(products):,}")
    print(
        "Sentiment counts: "
        f"positive={np.count_nonzero(sentiment == 1):,}, "
        f"negative={np.count_nonzero(sentiment == -1):,}"
    )
    print(f"Reviews containing 'perfect': {perfect_count:,}")
    print(f"Feature matrix shape (including intercept): {feature_matrix.shape}")

    coefficients = logistic_regression(
        feature_matrix,
        sentiment,
        initial_coefficients=np.zeros(feature_matrix.shape[1]),
        step_size=STEP_SIZE,
        max_iter=MAX_ITERATIONS,
    )

    predictions = predict_sentiment(feature_matrix, coefficients)
    accuracy = float(np.mean(predictions == sentiment))
    positive_count = int(np.count_nonzero(predictions == 1))
    print(f"\nPredicted positive reviews: {positive_count:,}")
    print(f"Training-set accuracy: {accuracy:.2f} ({accuracy:.6f})")

    word_coefficients = sorted(
        zip(important_words, coefficients[1:]),
        key=lambda item: item[1],
        reverse=True,
    )
    print("\n10 most positive words:")
    for word, coefficient in word_coefficients[:10]:
        print(f"  {word:>14}: {coefficient:.8f}")
    print("\n10 most negative words:")
    for word, coefficient in word_coefficients[-10:]:
        print(f"  {word:>14}: {coefficient:.8f}")


if __name__ == "__main__":
    main()
