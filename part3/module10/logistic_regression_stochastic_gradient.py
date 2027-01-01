"""Train logistic regression with stochastic and batch gradient ascent."""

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
TRAIN_INDEX_PATH = DATA_DIR / "module-10-assignment-train-idx.json"
VALIDATION_INDEX_PATH = DATA_DIR / "module-10-assignment-validation-idx.json"
NUMPY_CHECKPOINT_PATH = DATA_DIR / "module-10-assignment-numpy-arrays.npz"

PLOT_10_PASSES_PATH = DATA_DIR / "sgd_log_likelihood_10_passes.png"
PLOT_CONVERGENCE_PATH = DATA_DIR / "sgd_vs_batch_convergence.png"
PLOT_STEP_SIZES_PATH = DATA_DIR / "sgd_step_size_comparison.png"
PLOT_STEP_SIZES_STABLE_PATH = DATA_DIR / "sgd_step_size_comparison_stable.png"

TARGET = "sentiment"
EXPECTED_WORD_COUNT = 193
STEP_SIZES = (1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2)


def load_important_words(path):
    """Load and validate the assignment's fixed word vocabulary."""
    if not path.is_file():
        raise FileNotFoundError(f"Important-words file not found: {path}")
    words = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(words, list)
        or len(words) != EXPECTED_WORD_COUNT
        or any(not isinstance(word, str) or not word for word in words)
        or len(set(words)) != len(words)
    ):
        raise ValueError(
            f"The vocabulary must contain {EXPECTED_WORD_COUNT} unique nonempty words."
        )
    return words


def remove_punctuation(text):
    """Remove ASCII punctuation, treating missing reviews as empty strings."""
    if pd.isna(text):
        return ""
    return str(text).translate(str.maketrans("", "", string.punctuation))


def load_indices(path):
    """Load and validate a zero-based train/validation index JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Split-index file not found: {path}")
    indices = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0):
        raise ValueError(f"Indices must be a one-dimensional nonnegative list: {path}")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"Indices contain duplicates: {path}")
    return indices


def get_numpy_data(word_counts, sentiment):
    """Add the intercept feature and return a dense matrix with its labels."""
    if word_counts.ndim != 2 or sentiment.ndim != 1:
        raise ValueError("Word counts must be 2D and sentiment labels must be 1D.")
    if word_counts.shape[0] != sentiment.shape[0]:
        raise ValueError("Word-count rows and sentiment labels must have equal lengths.")
    feature_matrix = np.empty(
        (word_counts.shape[0], word_counts.shape[1] + 1),
        dtype=np.float64,
    )
    feature_matrix[:, 0] = 1.0
    feature_matrix[:, 1:] = word_counts
    return feature_matrix, sentiment.astype(np.float64, copy=False)


def prepare_data():
    """Clean reviews, count important words, and construct train/validation arrays."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Amazon review CSV not found: {DATA_PATH}")

    important_words = load_important_words(WORDS_PATH)
    products = pd.read_csv(DATA_PATH)
    required_columns = {"review", TARGET}
    missing_columns = required_columns - set(products.columns)
    if missing_columns:
        raise ValueError(f"Review CSV is missing columns: {sorted(missing_columns)}")
    if not products[TARGET].isin((-1, 1)).all():
        raise ValueError("Sentiment labels must be either -1 or +1.")

    review_clean = products["review"].map(remove_punctuation)
    vectorizer = CountVectorizer(
        vocabulary={word: index for index, word in enumerate(important_words)},
        token_pattern=r"(?u)\b\w+\b",
        lowercase=False,
        dtype=np.int64,
    )
    word_counts = vectorizer.transform(review_clean)

    train_indices = load_indices(TRAIN_INDEX_PATH)
    validation_indices = load_indices(VALIDATION_INDEX_PATH)
    all_indices = np.concatenate((train_indices, validation_indices))
    if np.any(all_indices >= len(products)):
        raise ValueError("A train/validation index is outside the review dataset.")
    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError("Train and validation indices overlap.")

    train_counts = word_counts[train_indices].toarray()
    validation_counts = word_counts[validation_indices].toarray()
    train_matrix, sentiment_train = get_numpy_data(
        train_counts,
        products[TARGET].to_numpy()[train_indices],
    )
    validation_matrix, sentiment_valid = get_numpy_data(
        validation_counts,
        products[TARGET].to_numpy()[validation_indices],
    )
    return (
        train_matrix,
        sentiment_train,
        validation_matrix,
        sentiment_valid,
        important_words,
    )


def predict_probability(feature_matrix, coefficients):
    """Estimate P(sentiment = +1) using the numerically stable logistic link."""
    scores = feature_matrix @ coefficients
    probabilities = np.empty_like(scores, dtype=np.float64)
    nonnegative = scores >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-scores[nonnegative]))
    exp_scores = np.exp(scores[~nonnegative])
    probabilities[~nonnegative] = exp_scores / (1.0 + exp_scores)
    return probabilities


def feature_derivative(errors, feature):
    """Compute the derivative for one coefficient as a scalar dot product."""
    return float(np.dot(np.asarray(errors).reshape(-1), np.asarray(feature).reshape(-1)))


def compute_avg_log_likelihood(feature_matrix, sentiment, coefficients):
    """Compute average logistic log likelihood with a stable softplus."""
    scores = feature_matrix @ coefficients
    indicator = sentiment == 1
    contributions = (indicator.astype(np.float64) - 1.0) * scores
    return float(np.mean(contributions - np.logaddexp(0.0, -scores)))


def logistic_regression_SG(
    feature_matrix,
    sentiment,
    initial_coefficients,
    step_size,
    batch_size,
    max_iter,
    verbose=False,
):
    """Fit coefficients by shuffled, mini-batch stochastic gradient ascent.

    The assignment's detailed notebook specifies no L2 penalty. Each update
    uses the average gradient over the current batch.
    """
    feature_matrix = np.asarray(feature_matrix, dtype=np.float64)
    sentiment = np.asarray(sentiment)
    coefficients = np.asarray(initial_coefficients, dtype=np.float64).copy()
    if feature_matrix.ndim != 2 or sentiment.ndim != 1:
        raise ValueError("Features must be 2D and sentiment labels must be 1D.")
    if feature_matrix.shape[0] != sentiment.size:
        raise ValueError("Feature rows and sentiment labels must have equal lengths.")
    if feature_matrix.shape[1] != coefficients.size:
        raise ValueError("Coefficient count must match the number of features.")
    if not np.isin(sentiment, (-1, 1)).all():
        raise ValueError("Sentiment labels must be either -1 or +1.")
    if not np.isfinite(feature_matrix).all() or not np.isfinite(coefficients).all():
        raise ValueError("Features and initial coefficients must be finite.")
    if step_size <= 0 or batch_size < 1 or max_iter < 1:
        raise ValueError("step_size, batch_size, and max_iter must be positive.")
    if len(feature_matrix) == 0:
        raise ValueError("Training data must contain at least one row.")

    log_likelihood_all = []
    random_state = np.random.RandomState(seed=1)
    permutation = random_state.permutation(len(feature_matrix))
    current_index = 0

    for iteration in range(max_iter):
        batch_indices = permutation[current_index : current_index + batch_size]
        batch_features = feature_matrix[batch_indices]
        batch_sentiment = sentiment[batch_indices]
        probabilities = predict_probability(batch_features, coefficients)
        errors = (batch_sentiment == 1) - probabilities
        gradient = batch_features.T @ errors
        coefficients += (step_size / batch_size) * gradient

        average_log_likelihood = compute_avg_log_likelihood(
            batch_features,
            batch_sentiment,
            coefficients,
        )
        if not np.isfinite(average_log_likelihood) or not np.isfinite(coefficients).all():
            raise FloatingPointError(
                f"Non-finite values encountered at iteration {iteration + 1}."
            )
        log_likelihood_all.append(average_log_likelihood)

        if verbose and (
            iteration <= 15
            or (iteration <= 1000 and iteration % 100 == 0)
            or (iteration <= 10000 and iteration % 1000 == 0)
            or iteration % 10000 == 0
            or iteration == max_iter - 1
        ):
            print(
                f"Iteration {iteration}: batch average log likelihood "
                f"= {average_log_likelihood:.8f}"
            )

        current_index += batch_size
        if current_index + batch_size > len(feature_matrix):
            permutation = permutation[random_state.permutation(len(feature_matrix))]
            current_index = 0

    return coefficients, log_likelihood_all


def make_plot(
    log_likelihood_all,
    len_data,
    batch_size,
    smoothing_window=1,
    label="",
    axis=None,
):
    """Plot smoothed average log likelihood against fractional data passes."""
    if len_data <= 0 or batch_size <= 0:
        raise ValueError("len_data and batch_size must be positive.")
    if smoothing_window < 1 or smoothing_window > len(log_likelihood_all):
        raise ValueError("smoothing_window must fit within the log-likelihood series.")
    values = np.asarray(log_likelihood_all, dtype=np.float64)
    moving_average = np.convolve(
        values,
        np.ones(smoothing_window, dtype=np.float64) / smoothing_window,
        mode="valid",
    )
    iterations = np.arange(smoothing_window - 1, len(values))
    passes = iterations * float(batch_size) / len_data
    if axis is None:
        _, axis = plt.subplots(figsize=(9, 5))
    axis.plot(passes, moving_average, linewidth=2.5, label=label)
    axis.set_xlabel("# of passes over data")
    axis.set_ylabel("Average log likelihood per data point")
    axis.legend(loc="lower right")
    return axis


def save_single_curve(log_likelihood, matrix_size, batch_size, smoothing, title, path):
    """Create and save one log-likelihood curve."""
    figure, axis = plt.subplots(figsize=(9, 5))
    make_plot(
        log_likelihood,
        len_data=matrix_size,
        batch_size=batch_size,
        smoothing_window=smoothing,
        label=title,
        axis=axis,
    )
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def check_toy_checkpoint():
    """Verify the notebook's two-row SGD checkpoint."""
    sample_features = np.array([[1.0, 2.0, -1.0], [1.0, 0.0, 1.0]])
    sample_sentiment = np.array([1, -1])
    coefficients, log_likelihood = logistic_regression_SG(
        sample_features,
        sample_sentiment,
        np.zeros(3),
        step_size=1.0,
        batch_size=2,
        max_iter=2,
    )
    expected_coefficients = np.array([-0.09755757, 0.68242552, -0.77998310])
    expected_log_likelihood = np.array(
        [-0.33774513108142956, -0.2345530939410341]
    )
    if not np.allclose(coefficients, expected_coefficients, atol=1e-3):
        raise AssertionError("The SGD coefficient checkpoint did not match.")
    if not np.allclose(log_likelihood, expected_log_likelihood, atol=1e-3):
        raise AssertionError("The SGD log-likelihood checkpoint did not match.")
    print("Toy SGD checkpoint: passed.")


def print_step_size_results(results):
    """Report final average log likelihood for each tested learning rate."""
    final_values = {
        step_size: values[-1]
        for step_size, values in results.items()
    }
    print("\nFinal batch log likelihood by step size (10 passes):")
    for step_size, value in final_values.items():
        print(f"  {step_size:.0e}: {value:.8f}")
    best_step_size = max(final_values, key=final_values.get)
    worst_step_size = min(final_values, key=final_values.get)
    print(f"Best tested step size: {best_step_size:.0e}")
    print(f"Worst tested step size: {worst_step_size:.0e}")


def main():
    check_toy_checkpoint()
    (
        feature_matrix_train,
        sentiment_train,
        feature_matrix_valid,
        sentiment_valid,
        important_words,
    ) = prepare_data()
    print(
        f"Training matrix: {feature_matrix_train.shape}; "
        f"validation matrix: {feature_matrix_valid.shape}; "
        f"important words: {len(important_words)}"
    )

    if NUMPY_CHECKPOINT_PATH.is_file():
        with np.load(NUMPY_CHECKPOINT_PATH) as checkpoint:
            if not np.array_equal(
                feature_matrix_train,
                checkpoint["feature_matrix_train"],
            ):
                raise AssertionError("Training features differ from the supplied checkpoint.")
            if not np.array_equal(
                feature_matrix_valid,
                checkpoint["feature_matrix_valid"],
            ):
                raise AssertionError("Validation features differ from the supplied checkpoint.")
            if not np.array_equal(
                sentiment_train,
                checkpoint["sentiment_train"],
            ):
                raise AssertionError("Training labels differ from the supplied checkpoint.")
            if not np.array_equal(
                sentiment_valid,
                checkpoint["sentiment_valid"],
            ):
                raise AssertionError("Validation labels differ from the supplied checkpoint.")
        print("Provided NumPy-array checkpoint: passed.")

    num_features = feature_matrix_train.shape[1]
    print(f"Number of features including intercept: {num_features}")
    print(
        "Average log likelihood at zero coefficients: "
        f"{compute_avg_log_likelihood(feature_matrix_train, sentiment_train, np.zeros(num_features)):.8f}"
    )

    j, i = 1, 10
    zero_coefficients = np.zeros(num_features)
    single_probabilities = predict_probability(
        feature_matrix_train[i : i + 1],
        zero_coefficients,
    )
    single_errors = (sentiment_train[i : i + 1] == 1) - single_probabilities
    single_derivative = feature_derivative(
        single_errors,
        feature_matrix_train[i : i + 1, j],
    )
    batch_size = 10
    batch_probabilities = predict_probability(
        feature_matrix_train[i : i + batch_size],
        zero_coefficients,
    )
    batch_errors = (
        sentiment_train[i : i + batch_size] == 1
    ) - batch_probabilities
    batch_derivative = feature_derivative(
        batch_errors,
        feature_matrix_train[i : i + batch_size, j],
    )
    print(f"Single-example derivative for j=1, i=10: {single_derivative:.1f}")
    print(f"10-row mini-batch derivative for j=1, i=10: {batch_derivative:.1f}")

    coefficients_sgd_10, log_likelihood_sgd_200 = logistic_regression_SG(
        feature_matrix_train,
        sentiment_train,
        initial_coefficients=np.zeros(num_features),
        step_size=1e-1,
        batch_size=100,
        max_iter=200 * int(len(feature_matrix_train) / 100),
    )
    iterations_per_pass = int(len(feature_matrix_train) / 100)
    log_likelihood_sgd_10 = log_likelihood_sgd_200[: 10 * iterations_per_pass]
    save_single_curve(
        log_likelihood_sgd_10,
        len(feature_matrix_train),
        100,
        1,
        "Stochastic gradient ascent: 10 passes",
        PLOT_10_PASSES_PATH,
    )

    _, stochastic_log_likelihood = logistic_regression_SG(
        feature_matrix_train,
        sentiment_train,
        initial_coefficients=np.zeros(num_features),
        step_size=5e-1,
        batch_size=1,
        max_iter=10,
    )
    stochastic_changes = np.diff(stochastic_log_likelihood)
    if np.any(stochastic_changes < -1e-10) and np.any(stochastic_changes > 1e-10):
        stochastic_trend = "fluctuates"
    elif np.all(stochastic_changes >= -1e-10):
        stochastic_trend = "increases"
    else:
        stochastic_trend = "decreases"
    print(f"\nBatch-size-1 average log likelihood: {stochastic_trend}.")

    _, batch_log_likelihood = logistic_regression_SG(
        feature_matrix_train,
        sentiment_train,
        initial_coefficients=np.zeros(num_features),
        step_size=5e-1,
        batch_size=len(feature_matrix_train),
        max_iter=200,
    )
    batch_increases = np.all(np.diff(batch_log_likelihood) >= -1e-10)
    print(
        "Full-batch average log likelihood: "
        f"{'increases' if batch_increases else 'does not increase monotonically'}."
    )

    stochastic_smoothed = np.convolve(
        np.asarray(log_likelihood_sgd_200),
        np.ones(30, dtype=np.float64) / 30,
        mode="valid",
    )
    target_log_likelihood = float(np.mean(stochastic_smoothed[-100:]))
    reached = np.flatnonzero(np.asarray(batch_log_likelihood) >= target_log_likelihood)
    batch_passes_to_target = int(reached[0] + 1) if len(reached) else None
    print(
        "Average stochastic log likelihood near 200 passes: "
        f"{target_log_likelihood:.8f}"
    )
    if batch_passes_to_target is None:
        print("Batch gradient ascent did not reach that value within 200 passes.")
    else:
        print(f"Batch passes to reach that value: {batch_passes_to_target}")

    figure, axis = plt.subplots(figsize=(9, 5))
    make_plot(
        log_likelihood_sgd_200,
        len(feature_matrix_train),
        100,
        smoothing_window=30,
        label="Stochastic, step size=0.1",
        axis=axis,
    )
    make_plot(
        batch_log_likelihood,
        len(feature_matrix_train),
        len(feature_matrix_train),
        smoothing_window=1,
        label="Batch, step size=0.5",
        axis=axis,
    )
    axis.set_title("Stochastic vs. batch gradient ascent")
    figure.tight_layout()
    figure.savefig(PLOT_CONVERGENCE_PATH, dpi=150)
    plt.close(figure)

    step_size_results = {}
    for step_size in STEP_SIZES:
        _, log_likelihood = logistic_regression_SG(
            feature_matrix_train,
            sentiment_train,
            initial_coefficients=np.zeros(num_features),
            step_size=step_size,
            batch_size=100,
            max_iter=10 * iterations_per_pass,
        )
        step_size_results[step_size] = log_likelihood
    print_step_size_results(step_size_results)

    figure, axis = plt.subplots(figsize=(9, 5))
    for step_size in STEP_SIZES:
        make_plot(
            step_size_results[step_size],
            len(feature_matrix_train),
            100,
            smoothing_window=30,
            label=f"Step size={step_size:.0e}",
            axis=axis,
        )
    axis.set_title("SGD step-size comparison")
    figure.tight_layout()
    figure.savefig(PLOT_STEP_SIZES_PATH, dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    for step_size in STEP_SIZES[:-1]:
        make_plot(
            step_size_results[step_size],
            len(feature_matrix_train),
            100,
            smoothing_window=30,
            label=f"Step size={step_size:.0e}",
            axis=axis,
        )
    axis.set_title("SGD step-size comparison (excluding 1e2)")
    figure.tight_layout()
    figure.savefig(PLOT_STEP_SIZES_STABLE_PATH, dpi=150)
    plt.close(figure)

    print("\nSaved plots:")
    for path in (
        PLOT_10_PASSES_PATH,
        PLOT_CONVERGENCE_PATH,
        PLOT_STEP_SIZES_PATH,
        PLOT_STEP_SIZES_STABLE_PATH,
    ):
        print(f"  {path}")


if __name__ == "__main__":
    main()
