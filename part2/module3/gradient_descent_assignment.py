"""Complete the Week 2 gradient-descent regression assignment."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).parent
TRAIN_DATA_PATH = DATA_DIR / "kc_house_train_data.csv"
TEST_DATA_PATH = DATA_DIR / "kc_house_test_data.csv"
MAX_ITERATIONS = 1_000_000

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


def read_house_data(path):
    """Read one of the provided course CSV files with explicit column types."""
    if not path.is_file():
        raise FileNotFoundError(f"Required course data file not found: {path}")
    return pd.read_csv(path, dtype=CSV_DTYPES)


def get_numpy_data(data, features, output):
    """Return a matrix with an intercept column and the requested output."""
    if not features:
        raise ValueError("At least one input feature is required.")
    missing = [column for column in [*features, output] if column not in data]
    if missing:
        raise KeyError(f"Required columns are missing: {missing}")

    feature_values = data[features].to_numpy(dtype=np.float64)
    feature_matrix = np.column_stack(
        (np.ones(len(data), dtype=np.float64), feature_values)
    )
    output_array = data[output].to_numpy(dtype=np.float64)
    return feature_matrix, output_array


def predict_output(feature_matrix, weights):
    """Predict outputs by multiplying the feature matrix by the weights."""
    return feature_matrix @ weights


def feature_derivative(errors, feature):
    """Compute the RSS derivative with respect to one feature's weight."""
    return float(2.0 * np.dot(errors, feature))


def regression_gradient_descent(
    feature_matrix,
    output,
    initial_weights,
    step_size,
    tolerance,
    max_iterations=MAX_ITERATIONS,
):
    """Estimate regression weights by gradient descent on the RSS objective."""
    matrix = np.asarray(feature_matrix, dtype=np.float64)
    target = np.asarray(output, dtype=np.float64)
    weights = np.asarray(initial_weights, dtype=np.float64).copy()

    if matrix.ndim != 2 or target.ndim != 1 or weights.ndim != 1:
        raise ValueError("Expected a 2D feature matrix and 1D output/weights.")
    if matrix.shape[0] != target.size:
        raise ValueError("Feature matrix and output must have equal row counts.")
    if matrix.shape[1] != weights.size:
        raise ValueError("There must be one initial weight per feature column.")
    if matrix.shape[0] == 0:
        raise ValueError("Cannot fit a model with no observations.")
    if step_size <= 0 or tolerance <= 0 or max_iterations <= 0:
        raise ValueError("Step size, tolerance, and iteration limit must be positive.")

    for _ in range(max_iterations):
        predictions = predict_output(matrix, weights)
        errors = predictions - target
        gradients = np.array(
            [
                feature_derivative(errors, matrix[:, column])
                for column in range(matrix.shape[1])
            ],
            dtype=np.float64,
        )
        gradient_magnitude = float(np.linalg.norm(gradients))
        weights -= step_size * gradients

        if gradient_magnitude < tolerance:
            return weights

    raise RuntimeError(
        f"Gradient descent did not converge within {max_iterations:,} iterations."
    )


def residual_sum_of_squares(feature_matrix, output, weights):
    """Return the residual sum of squares for predictions from given weights."""
    residuals = predict_output(feature_matrix, weights) - output
    return float(np.square(residuals).sum())


def main():
    train_data = read_house_data(TRAIN_DATA_PATH)
    test_data = read_house_data(TEST_DATA_PATH)
    output_name = "price"

    print(f"Training houses: {len(train_data):,}")
    print(f"Test houses: {len(test_data):,}")

    # Model 1: intercept plus sqft_living.
    simple_features = ["sqft_living"]
    train_simple_matrix, train_output = get_numpy_data(
        train_data, simple_features, output_name
    )
    simple_weights = regression_gradient_descent(
        train_simple_matrix,
        train_output,
        initial_weights=np.array([-47000.0, 1.0]),
        step_size=7e-12,
        tolerance=2.5e7,
    )
    test_simple_matrix, test_output = get_numpy_data(
        test_data, simple_features, output_name
    )
    simple_predictions = predict_output(test_simple_matrix, simple_weights)
    simple_rss = residual_sum_of_squares(
        test_simple_matrix, test_output, simple_weights
    )

    print("\nModel 1: sqft_living")
    print(f"Intercept: {simple_weights[0]:.10f}")
    print(f"sqft_living weight: {simple_weights[1]:.10f}")
    print(f"First test prediction: ${simple_predictions[0]:,.0f}")
    print(f"First test actual price: ${test_output[0]:,.2f}")
    print(f"Test RSS: {simple_rss:.10f}")

    # Model 2: intercept, sqft_living, and sqft_living15.
    multiple_features = ["sqft_living", "sqft_living15"]
    train_multiple_matrix, train_output = get_numpy_data(
        train_data, multiple_features, output_name
    )
    multiple_weights = regression_gradient_descent(
        train_multiple_matrix,
        train_output,
        initial_weights=np.array([-100000.0, 1.0, 1.0]),
        step_size=4e-12,
        tolerance=1e9,
    )
    test_multiple_matrix, test_output = get_numpy_data(
        test_data, multiple_features, output_name
    )
    multiple_predictions = predict_output(test_multiple_matrix, multiple_weights)
    multiple_rss = residual_sum_of_squares(
        test_multiple_matrix, test_output, multiple_weights
    )

    print("\nModel 2: sqft_living + sqft_living15")
    print(f"Intercept: {multiple_weights[0]:.10f}")
    print(f"sqft_living weight: {multiple_weights[1]:.10f}")
    print(f"sqft_living15 weight: {multiple_weights[2]:.10f}")
    print(f"First test prediction: ${multiple_predictions[0]:,.0f}")
    print(f"First test actual price: ${test_output[0]:,.2f}")
    print(f"Test RSS: {multiple_rss:.10f}")

    simple_first_error = abs(simple_predictions[0] - test_output[0])
    multiple_first_error = abs(multiple_predictions[0] - test_output[0])
    print(
        "\nCloser first-test prediction: "
        + ("Model 1" if simple_first_error < multiple_first_error else "Model 2")
    )
    print(
        "Lower test RSS: "
        + ("Model 1" if simple_rss < multiple_rss else "Model 2")
    )


if __name__ == "__main__":
    main()
