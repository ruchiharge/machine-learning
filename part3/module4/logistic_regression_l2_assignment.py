"""Fit L2-regularized logistic regression to Amazon review sentiment data."""

import json
import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


DATA_DIR = Path(__file__).resolve().parent
DATA_PATH = DATA_DIR / "amazon_baby_subset.csv"
WORDS_PATH = DATA_DIR / "important_words.json"
TRAIN_INDEX_PATH = DATA_DIR / "module-4-assignment-train-idx.json"
VALIDATION_INDEX_PATH = DATA_DIR / "module-4-assignment-validation-idx.json"
PLOT_PATH = DATA_DIR / "l2_coefficient_paths.png"
L2_PENALTIES = (0, 4, 10, 100, 1_000, 100_000)
STEP_SIZE = 5e-6
MAX_ITERATIONS = 501


def remove_punctuation(text):
    """Remove punctuation, treating missing review text as empty."""
    if pd.isna(text):
        return ""
    return str(text).translate(str.maketrans("", "", string.punctuation))


def load_important_words(path):
    """Load and validate the assignment vocabulary."""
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


def load_indices(path):
    """Load a zero-based assignment split-index file."""
    if not path.is_file():
        raise FileNotFoundError(f"Split-index file not found: {path}")
    indices = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError(f"Split indices must be a 1D nonnegative list: {path}")
    return indices


def get_numpy_data(dataframe, features, label):
    """Add the intercept column and extract feature and label NumPy arrays."""
    if "constant" in dataframe.columns:
        raise ValueError("Input data already contains a 'constant' feature column.")
    if label not in dataframe.columns:
        raise ValueError(f"Label column not found: {label}")
    missing_features = set(features) - set(dataframe.columns)
    if missing_features:
        raise ValueError(f"Feature columns not found: {sorted(missing_features)}")

    dataframe.insert(0, "constant", 1.0)
    feature_matrix = dataframe[["constant", *features]].to_numpy(dtype=np.float64)
    sentiment = dataframe[label].to_numpy()
    return feature_matrix, sentiment


def prepare_data():
    """Clean reviews, count important words, and apply the fixed data split."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Amazon review CSV not found: {DATA_PATH}")

    important_words = load_important_words(WORDS_PATH)
    products = pd.read_csv(DATA_PATH)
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

    train_indices = load_indices(TRAIN_INDEX_PATH)
    validation_indices = load_indices(VALIDATION_INDEX_PATH)
    combined_indices = np.concatenate((train_indices, validation_indices))
    if (
        len(combined_indices) != len(products)
        or not np.array_equal(np.sort(combined_indices), np.arange(len(products)))
    ):
        raise ValueError("Train and validation indices do not partition the dataset.")

    return (
        important_words,
        np.asfortranarray(feature_matrix[train_indices]),
        sentiment[train_indices],
        np.asfortranarray(feature_matrix[validation_indices]),
        sentiment[validation_indices],
    )


def predict_probability(feature_matrix, coefficients):
    """Estimate P(sentiment = +1) for each review using the logistic link."""
    scores = feature_matrix @ coefficients
    probabilities = np.empty_like(scores, dtype=np.float64)
    nonnegative = scores >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-scores[nonnegative]))
    exp_scores = np.exp(scores[~nonnegative])
    probabilities[~nonnegative] = exp_scores / (1.0 + exp_scores)
    return probabilities


def feature_derivative_with_L2(
    errors,
    feature,
    coefficient,
    l2_penalty,
    feature_is_constant,
):
    """Compute one log-likelihood derivative, excluding the intercept penalty."""
    derivative = float(np.dot(errors, feature))
    if not feature_is_constant:
        derivative -= 2.0 * l2_penalty * coefficient
    return derivative


def compute_log_likelihood_with_L2(
    feature_matrix,
    sentiment,
    coefficients,
    l2_penalty,
):
    """Compute the regularized log likelihood without overflow."""
    scores = feature_matrix @ coefficients
    indicator = sentiment == 1
    log_likelihood = np.sum(
        (indicator - 1) * scores - np.logaddexp(0.0, -scores)
    )
    return float(log_likelihood - l2_penalty * np.sum(coefficients[1:] ** 2))


def logistic_regression_with_L2(
    feature_matrix,
    sentiment,
    initial_coefficients,
    step_size,
    l2_penalty,
    max_iter,
):
    """Fit logistic-regression coefficients by L2-regularized gradient ascent."""
    coefficients = np.asarray(initial_coefficients, dtype=np.float64).copy()
    if feature_matrix.ndim != 2 or sentiment.ndim != 1:
        raise ValueError("Features must be 2D and sentiment labels must be 1D.")
    if feature_matrix.shape[0] != sentiment.shape[0]:
        raise ValueError("Feature rows and sentiment labels must have equal lengths.")
    if feature_matrix.shape[1] != coefficients.size:
        raise ValueError("The coefficient count must match the number of features.")
    if step_size <= 0 or l2_penalty < 0 or max_iter < 1:
        raise ValueError("Use positive step_size, nonnegative penalty, and max_iter >= 1.")

    previous_log_likelihood = compute_log_likelihood_with_L2(
        feature_matrix,
        sentiment,
        coefficients,
        l2_penalty,
    )
    print(f"  Iteration 0 log likelihood: {previous_log_likelihood:.6f}")

    for iteration in range(max_iter):
        predictions = predict_probability(feature_matrix, coefficients)
        errors = (sentiment == 1) - predictions
        derivatives = np.empty_like(coefficients)
        for feature_index in range(coefficients.size):
            derivatives[feature_index] = feature_derivative_with_L2(
                errors,
                feature_matrix[:, feature_index],
                coefficients[feature_index],
                l2_penalty,
                feature_index == 0,
            )
        coefficients += step_size * derivatives

        if (iteration + 1) % 100 == 0 or iteration + 1 == max_iter:
            log_likelihood = compute_log_likelihood_with_L2(
                feature_matrix,
                sentiment,
                coefficients,
                l2_penalty,
            )
            if log_likelihood < previous_log_likelihood - 1e-8:
                raise ArithmeticError(
                    f"Log likelihood decreased at iteration {iteration + 1}."
                )
            print(
                f"  Iteration {iteration + 1} log likelihood: "
                f"{log_likelihood:.6f}"
            )
            previous_log_likelihood = log_likelihood

    return coefficients


def classification_accuracy(feature_matrix, sentiment, coefficients):
    """Return the fraction of reviews classified correctly."""
    scores = feature_matrix @ coefficients
    predictions = np.where(scores > 0, 1, -1)
    return float(np.mean(predictions == sentiment))


def make_coefficient_plot(coefficient_table, positive_words, negative_words):
    """Plot the ten selected coefficients over the regularization strengths."""
    figure, axis = plt.subplots(figsize=(10, 6))
    positive_colors = plt.get_cmap("Reds")
    negative_colors = plt.get_cmap("Blues")

    for index, word in enumerate(positive_words):
        axis.plot(
            L2_PENALTIES,
            coefficient_table.loc[word].to_numpy(),
            marker="o",
            color=positive_colors(0.45 + 0.5 * (index + 1) / len(positive_words)),
            label=word,
        )
    for index, word in enumerate(negative_words):
        axis.plot(
            L2_PENALTIES,
            coefficient_table.loc[word].to_numpy(),
            marker="o",
            color=negative_colors(0.45 + 0.5 * (index + 1) / len(negative_words)),
            label=word,
        )

    axis.axhline(0.0, color="black", linestyle="--", linewidth=1)
    axis.set_xscale("symlog", linthresh=1)
    axis.set_xlabel("L2 penalty")
    axis.set_ylabel("Coefficient")
    axis.set_title("Word coefficient paths under L2 regularization")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=150)
    plt.close(figure)


def main():
    (
        important_words,
        feature_matrix_train,
        sentiment_train,
        feature_matrix_valid,
        sentiment_valid,
    ) = prepare_data()
    print(
        f"Training rows: {len(sentiment_train):,}; "
        f"validation rows: {len(sentiment_valid):,}; "
        f"features including intercept: {feature_matrix_train.shape[1]}"
    )

    coefficients_by_penalty = {}
    training_accuracy = {}
    validation_accuracy = {}
    initial_coefficients = np.zeros(feature_matrix_train.shape[1])
    for penalty in L2_PENALTIES:
        print(f"\nTraining with L2 penalty = {penalty:g}")
        coefficients = logistic_regression_with_L2(
            feature_matrix_train,
            sentiment_train,
            initial_coefficients,
            STEP_SIZE,
            penalty,
            MAX_ITERATIONS,
        )
        coefficients_by_penalty[penalty] = coefficients
        training_accuracy[penalty] = classification_accuracy(
            feature_matrix_train,
            sentiment_train,
            coefficients,
        )
        validation_accuracy[penalty] = classification_accuracy(
            feature_matrix_valid,
            sentiment_valid,
            coefficients,
        )

    coefficient_table = pd.DataFrame(
        {
            penalty: coefficients
            for penalty, coefficients in coefficients_by_penalty.items()
        },
        index=["(intercept)", *important_words],
    )
    unregularized_word_coefficients = coefficients_by_penalty[0][1:]
    word_order = np.argsort(unregularized_word_coefficients)
    negative_words = [important_words[index] for index in word_order[:5]]
    positive_words = [important_words[index] for index in word_order[-5:][::-1]]

    print("\nFive most positive words at L2=0:", positive_words)
    print("Five most negative words at L2=0:", negative_words)
    print("\nAccuracy by penalty")
    for penalty in L2_PENALTIES:
        print(
            f"  L2={penalty:>6g}: "
            f"train={training_accuracy[penalty]:.6f}, "
            f"validation={validation_accuracy[penalty]:.6f}"
        )

    make_coefficient_plot(coefficient_table, positive_words, negative_words)
    print(f"\nCoefficient plot saved to: {PLOT_PATH}")
    print(
        "Highest training accuracy penalty: "
        f"{max(training_accuracy, key=training_accuracy.get):g}"
    )
    print(
        "Highest validation accuracy penalty: "
        f"{max(validation_accuracy, key=validation_accuracy.get):g}"
    )


if __name__ == "__main__":
    main()
