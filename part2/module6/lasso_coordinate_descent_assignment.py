"""Week 5 LASSO assignment implemented with cyclical coordinate descent."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).parent
COURSE_DATA_DIR = DATA_DIR.parent / "module1&2"
FULL_DATA_PATH = DATA_DIR.parent / "module4" / "kc_house_data.csv"
TRAIN_DATA_PATH = COURSE_DATA_DIR / "kc_house_train_data.csv"
TEST_DATA_PATH = COURSE_DATA_DIR / "kc_house_test_data.csv"

CSV_DTYPES = {
    "id": str,
    "date": str,
    "price": float,
    "bedrooms": float,
    "bathrooms": float,
    "sqft_living": float,
    "sqft_lot": int,
    "floors": float,
    "waterfront": int,
    "view": int,
    "condition": int,
    "grade": int,
    "sqft_above": int,
    "sqft_basement": int,
    "yr_built": int,
    "yr_renovated": int,
    "zipcode": str,
    "lat": float,
    "long": float,
    "sqft_living15": float,
    "sqft_lot15": float,
}

MODEL_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
]


def read_house_data(path):
    """Read a course CSV with explicit column types."""
    if not path.is_file():
        raise FileNotFoundError(f"Required course data file not found: {path}")
    return pd.read_csv(path, dtype=CSV_DTYPES)


def get_numpy_data(data, features, output):
    """Return a feature matrix with an intercept and the requested output."""
    missing = set(features + [output]) - set(data.columns)
    if missing:
        raise ValueError(f"Data is missing required columns: {sorted(missing)}")

    columns = [np.ones(len(data), dtype=np.float64)]
    columns.extend(
        data[feature].to_numpy(dtype=np.float64) for feature in features
    )
    return np.column_stack(columns), data[output].to_numpy(dtype=np.float64)


def predict_output(feature_matrix, weights):
    """Predict outputs from a feature matrix and weight vector."""
    features = np.asarray(feature_matrix, dtype=np.float64)
    weight_values = np.asarray(weights, dtype=np.float64)
    if features.ndim != 2 or weight_values.ndim != 1:
        raise ValueError("Features must be 2D and weights must be 1D.")
    if features.shape[1] != weight_values.size:
        raise ValueError("Feature columns and weight count must match.")
    return features @ weight_values


def normalize_features(feature_matrix):
    """Normalize each column to unit 2-norm and return the original norms."""
    features = np.asarray(feature_matrix, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional.")

    norms = np.linalg.norm(features, axis=0)
    if np.any(norms == 0.0):
        raise ValueError("Cannot normalize a feature column with zero norm.")
    return features / norms, norms


def lasso_coordinate_descent_step(
    feature_index,
    feature_matrix,
    output,
    weights,
    l1_penalty,
):
    """Minimize the LASSO objective over one normalized feature coordinate."""
    features = np.asarray(feature_matrix, dtype=np.float64)
    target = np.asarray(output, dtype=np.float64)
    current_weights = np.asarray(weights, dtype=np.float64)
    if not 0 <= feature_index < current_weights.size:
        raise IndexError("Feature index is outside the weight vector.")

    predictions = predict_output(features, current_weights)
    feature = features[:, feature_index]
    ro_i = np.dot(feature, target - predictions + current_weights[feature_index] * feature)

    if feature_index == 0:
        return float(ro_i)
    if ro_i < -l1_penalty / 2.0:
        return float(ro_i + l1_penalty / 2.0)
    if ro_i > l1_penalty / 2.0:
        return float(ro_i - l1_penalty / 2.0)
    return 0.0


def lasso_cyclical_coordinate_descent(
    feature_matrix,
    output,
    initial_weights,
    l1_penalty,
    tolerance,
    max_iterations=1_000_000,
):
    """Cycle through coordinates until the largest weight change is small."""
    features = np.asarray(feature_matrix, dtype=np.float64)
    target = np.asarray(output, dtype=np.float64)
    weights = np.asarray(initial_weights, dtype=np.float64).copy()

    if features.ndim != 2 or target.ndim != 1 or weights.ndim != 1:
        raise ValueError("Expected 2D features and 1D output and weights.")
    if features.shape[0] != target.size:
        raise ValueError("Feature and output row counts must match.")
    if features.shape[1] != weights.size:
        raise ValueError("Feature columns and weight count must match.")
    if l1_penalty < 0 or tolerance < 0 or max_iterations < 1:
        raise ValueError(
            "Penalty and tolerance cannot be negative; max_iterations must be positive."
        )

    for iteration in range(1, max_iterations + 1):
        largest_change = 0.0
        for feature_index in range(weights.size):
            old_weight = weights[feature_index]
            weights[feature_index] = lasso_coordinate_descent_step(
                feature_index,
                features,
                target,
                weights,
                l1_penalty,
            )
            largest_change = max(
                largest_change,
                abs(weights[feature_index] - old_weight),
            )

        if largest_change < tolerance:
            return weights, iteration

    raise RuntimeError(
        f"Coordinate descent did not converge within {max_iterations} cycles."
    )


def residual_sum_of_squares(feature_matrix, output, weights):
    """Compute the residual sum of squares for model weights."""
    residuals = predict_output(feature_matrix, weights) - np.asarray(
        output, dtype=np.float64
    )
    return float(residuals @ residuals)


def report_feature_weights(weights, feature_names, label):
    """Print nonzero weights and the features that were zeroed out."""
    nonzero = [
        (name, float(weight))
        for name, weight in zip(feature_names, weights)
        if weight != 0.0
    ]
    zero = [
        name
        for name, weight in zip(feature_names, weights)
        if weight == 0.0
    ]
    print(f"\n{label}")
    print(f"  Nonzero weights: {nonzero}")
    print(f"  Zero-weight features: {zero}")


def main():
    sales = read_house_data(FULL_DATA_PATH)
    train_data = read_house_data(TRAIN_DATA_PATH)
    test_data = read_house_data(TEST_DATA_PATH)
    print(f"Full sales records: {len(sales):,}")
    print(f"Training houses: {len(train_data):,}")
    print(f"Test houses: {len(test_data):,}")

    # Verify the coordinate update against the notebook's known example.
    example_features = np.array(
        [
            [3.0 / np.sqrt(13.0), 1.0 / np.sqrt(10.0)],
            [2.0 / np.sqrt(13.0), 3.0 / np.sqrt(10.0)],
        ]
    )
    example_weight = lasso_coordinate_descent_step(
        1,
        example_features,
        np.array([1.0, 1.0]),
        np.array([1.0, 4.0]),
        0.1,
    )
    print(f"Single-coordinate check (expected about 0.425558846691): {example_weight:.12f}")
    if not np.isclose(example_weight, 0.425558846691, atol=1e-12):
        raise AssertionError("The single-coordinate LASSO check failed.")

    # Inspect rho values for the two-feature example with the given initial weights.
    simple_features = ["sqft_living", "bedrooms"]
    simple_matrix, simple_output = get_numpy_data(
        sales,
        simple_features,
        "price",
    )
    normalized_simple, simple_norms = normalize_features(simple_matrix)
    initial_simple_weights = np.array([1.0, 4.0, 1.0])
    simple_predictions = predict_output(
        normalized_simple,
        initial_simple_weights,
    )
    simple_rho = []
    for feature_index in range(normalized_simple.shape[1]):
        feature = normalized_simple[:, feature_index]
        rho = np.dot(
            feature,
            simple_output
            - simple_predictions
            + initial_simple_weights[feature_index] * feature,
        )
        simple_rho.append(float(rho))
    print("\nInitial two-feature rho values")
    for name, rho in zip(["intercept", *simple_features], simple_rho):
        print(f"  {name}: {rho:.10g}")
    if abs(simple_rho[1]) > abs(simple_rho[2]):
        print(
            "Penalty interval zeroing bedrooms but retaining sqft_living: "
            f"{2.0 * abs(simple_rho[2]):.10g} <= l1_penalty "
            f"< {2.0 * abs(simple_rho[1]):.10g}"
        )
    print(
        "Penalty threshold that zeros both non-intercept weights: "
        f"l1_penalty >= {2.0 * max(abs(simple_rho[1]), abs(simple_rho[2])):.10g}"
    )

    # Learn the simple model on the full dataset with the specified L1 penalty.
    zero_simple_weights = np.zeros(normalized_simple.shape[1], dtype=np.float64)
    simple_l1e7, simple_iterations = lasso_cyclical_coordinate_descent(
        normalized_simple,
        simple_output,
        zero_simple_weights,
        l1_penalty=1e7,
        tolerance=1.0,
    )
    print(f"\nSimple full-data model converged in {simple_iterations} cycles")
    print(f"RSS on normalized full data: "
          f"{residual_sum_of_squares(normalized_simple, simple_output, simple_l1e7):.10g}")
    report_feature_weights(
        simple_l1e7,
        ["intercept", *simple_features],
        "Simple full-data model, alpha=1e7",
    )

    # Fit three LASSO models on the supplied 80/20 training/test split.
    train_matrix, train_output = get_numpy_data(
        train_data,
        MODEL_FEATURES,
        "price",
    )
    test_matrix, test_output = get_numpy_data(
        test_data,
        MODEL_FEATURES,
        "price",
    )
    normalized_train, norms = normalize_features(train_matrix)
    model_results = {}
    for penalty, tolerance in (
        (1e7, 1.0),
        (1e8, 1.0),
        (1e4, 5e5),
    ):
        weights, iterations = lasso_cyclical_coordinate_descent(
            normalized_train,
            train_output,
            np.zeros(normalized_train.shape[1], dtype=np.float64),
            l1_penalty=penalty,
            tolerance=tolerance,
        )
        normalized_weights = weights / norms
        model_results[penalty] = (weights, normalized_weights, iterations)
        print(
            f"\nTraining model alpha={penalty:.0e}: "
            f"converged in {iterations} cycles"
        )
        report_feature_weights(
            weights,
            ["intercept", *MODEL_FEATURES],
            f"Normalized training weights, alpha={penalty:.0e}",
        )
        print(
            f"  Original-scale sqft_living weight: "
            f"{normalized_weights[3]:.12f}"
        )
        print(
            f"  Test RSS: "
            f"{residual_sum_of_squares(test_matrix, test_output, normalized_weights):.10g}"
        )

    test_rss = {
        penalty: residual_sum_of_squares(
            test_matrix,
            test_output,
            result[1],
        )
        for penalty, result in model_results.items()
    }
    best_test_penalty = min(test_rss, key=test_rss.get)
    print(f"\nLowest test RSS: alpha={best_test_penalty:.0e}")


if __name__ == "__main__":
    main()
