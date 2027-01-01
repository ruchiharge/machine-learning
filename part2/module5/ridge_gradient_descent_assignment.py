"""Week 4 ridge-regression assignment implemented with NumPy."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).parent
COURSE_DATA_DIR = DATA_DIR.parent / "module1&2"
PLOT_DIR = DATA_DIR / "gradient_descent_plots"
FULL_DATA_PATH = COURSE_DATA_DIR / "kc_house_data.csv"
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


def read_house_data(path):
    """Read a course CSV using explicit column types."""
    if not path.is_file():
        raise FileNotFoundError(f"Required course data file not found: {path}")
    return pd.read_csv(path, dtype=CSV_DTYPES)


def get_numpy_data(data, features, output):
    """Return a feature matrix with an intercept column and the output array."""
    missing = set(features + [output]) - set(data.columns)
    if missing:
        raise ValueError(f"Data is missing required columns: {sorted(missing)}")

    feature_columns = [np.ones(len(data), dtype=np.float64)]
    feature_columns.extend(
        data[feature].to_numpy(dtype=np.float64) for feature in features
    )
    feature_matrix = np.column_stack(feature_columns)
    output_array = data[output].to_numpy(dtype=np.float64)
    return feature_matrix, output_array


def predict_output(feature_matrix, weights):
    """Return predictions from a feature matrix and corresponding weights."""
    matrix = np.asarray(feature_matrix, dtype=np.float64)
    weight_values = np.asarray(weights, dtype=np.float64)
    if matrix.ndim != 2 or weight_values.ndim != 1:
        raise ValueError("Features must be 2D and weights must be 1D.")
    if matrix.shape[1] != weight_values.size:
        raise ValueError("Feature columns and weight count must match.")
    return matrix @ weight_values


def feature_derivative_ridge(
    errors,
    feature,
    weight,
    l2_penalty,
    feature_is_constant,
):
    """Compute one derivative of RSS plus the non-intercept L2 penalty."""
    derivative = 2.0 * np.dot(errors, feature)
    if not feature_is_constant:
        derivative += 2.0 * l2_penalty * weight
    return float(derivative)


def ridge_regression_gradient_descent(
    feature_matrix,
    output,
    initial_weights,
    step_size,
    l2_penalty,
    max_iterations=100,
):
    """Minimize RSS plus L2 penalty with batch gradient descent."""
    matrix = np.asarray(feature_matrix, dtype=np.float64)
    output_values = np.asarray(output, dtype=np.float64)
    weights = np.asarray(initial_weights, dtype=np.float64).copy()

    if matrix.ndim != 2 or output_values.ndim != 1 or weights.ndim != 1:
        raise ValueError("Expected 2D features and 1D output and weights.")
    if matrix.shape[0] != output_values.size:
        raise ValueError("Feature and output row counts must match.")
    if matrix.shape[1] != weights.size:
        raise ValueError("Feature columns and weight count must match.")
    if step_size <= 0 or l2_penalty < 0 or max_iterations < 0:
        raise ValueError(
            "Step size must be positive; penalty and iterations cannot be negative."
        )

    for _ in range(max_iterations):
        errors = predict_output(matrix, weights) - output_values
        for feature_index in range(weights.size):
            derivative = feature_derivative_ridge(
                errors,
                matrix[:, feature_index],
                weights[feature_index],
                l2_penalty,
                feature_index == 0,
            )
            weights[feature_index] -= step_size * derivative

        if not np.isfinite(weights).all():
            raise FloatingPointError("Gradient descent produced non-finite weights.")

    return weights


def residual_sum_of_squares(feature_matrix, output, weights):
    """Compute test RSS for a supplied set of model weights."""
    errors = predict_output(feature_matrix, weights) - np.asarray(
        output, dtype=np.float64
    )
    return float(errors @ errors)


def ridge_cost(feature_matrix, output, weights, l2_penalty):
    """Compute RSS plus L2 penalty, excluding the intercept from regularization."""
    values = np.asarray(weights, dtype=np.float64)
    rss = residual_sum_of_squares(feature_matrix, output, values)
    return rss + l2_penalty * float(values[1:] @ values[1:])


def save_simple_model_plot(feature_matrix, output, weights_without_penalty,
                           weights_with_penalty):
    """Save training points and simple-model fits for both penalties."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    order = np.argsort(feature_matrix[:, 1])
    sorted_features = feature_matrix[order]
    sorted_output = np.asarray(output, dtype=np.float64)[order]

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.scatter(
        sorted_features[:, 1],
        sorted_output,
        s=8,
        alpha=0.2,
        label="Training houses",
    )
    axis.plot(
        sorted_features[:, 1],
        predict_output(sorted_features, weights_without_penalty),
        color="blue",
        label="No regularization",
    )
    axis.plot(
        sorted_features[:, 1],
        predict_output(sorted_features, weights_with_penalty),
        color="red",
        label="L2 penalty = 1e11",
    )
    axis.set_xlabel("Living area (sqft)")
    axis.set_ylabel("Sale price ($)")
    axis.set_title("Ridge regression via gradient descent")
    axis.legend()
    figure.tight_layout()
    output_path = PLOT_DIR / "simple_model_ridge_gradient_descent.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def train_and_report_model(
    name,
    train_matrix,
    train_output,
    test_matrix,
    test_output,
):
    """Train both penalty variants and report weights and test RSS."""
    initial_weights = np.zeros(train_matrix.shape[1], dtype=np.float64)
    weights_without_penalty = ridge_regression_gradient_descent(
        train_matrix,
        train_output,
        initial_weights,
        step_size=1e-12,
        l2_penalty=0.0,
        max_iterations=1000,
    )
    weights_with_penalty = ridge_regression_gradient_descent(
        train_matrix,
        train_output,
        initial_weights,
        step_size=1e-12,
        l2_penalty=1e11,
        max_iterations=1000,
    )

    print(f"\n{name}")
    print(f"Initial weights: {initial_weights}")
    print(f"No-penalty weights: {weights_without_penalty}")
    print(f"High-penalty weights: {weights_with_penalty}")
    print(
        "Test RSS (initial weights): "
        f"{residual_sum_of_squares(test_matrix, test_output, initial_weights):.10g}"
    )
    print(
        "Test RSS (no penalty): "
        f"{residual_sum_of_squares(test_matrix, test_output, weights_without_penalty):.10g}"
    )
    print(
        "Test RSS (high penalty): "
        f"{residual_sum_of_squares(test_matrix, test_output, weights_with_penalty):.10g}"
    )
    return weights_without_penalty, weights_with_penalty


def main():
    sales = read_house_data(FULL_DATA_PATH)
    train_data = read_house_data(TRAIN_DATA_PATH)
    test_data = read_house_data(TEST_DATA_PATH)

    print(f"Full sales records: {len(sales):,}")
    print(f"Training houses: {len(train_data):,}")
    print(f"Test houses: {len(test_data):,}")

    # Check the derivative against the equivalent expression in the assignment.
    example_matrix, example_output = get_numpy_data(
        sales,
        ["sqft_living"],
        "price",
    )
    example_weights = np.array([1.0, 10.0])
    example_errors = predict_output(example_matrix, example_weights) - example_output
    derivative = feature_derivative_ridge(
        example_errors,
        example_matrix[:, 1],
        example_weights[1],
        1.0,
        False,
    )
    expected_derivative = (
        2.0 * np.dot(example_errors, example_matrix[:, 1]) + 20.0
    )
    if not np.isclose(derivative, expected_derivative):
        raise AssertionError("The ridge feature derivative check failed.")

    simple_train, simple_output = get_numpy_data(
        train_data,
        ["sqft_living"],
        "price",
    )
    simple_test, simple_test_output = get_numpy_data(
        test_data,
        ["sqft_living"],
        "price",
    )
    simple_weights_0_penalty, simple_weights_high_penalty = (
        train_and_report_model(
            "Simple model: sqft_living",
            simple_train,
            simple_output,
            simple_test,
            simple_test_output,
        )
    )
    plot_path = save_simple_model_plot(
        simple_train,
        simple_output,
        simple_weights_0_penalty,
        simple_weights_high_penalty,
    )
    print(f"Simple-model plot: {plot_path}")

    multiple_train, multiple_output = get_numpy_data(
        train_data,
        ["sqft_living", "sqft_living15"],
        "price",
    )
    multiple_test, multiple_test_output = get_numpy_data(
        test_data,
        ["sqft_living", "sqft_living15"],
        "price",
    )
    multiple_weights_0_penalty, multiple_weights_high_penalty = (
        train_and_report_model(
            "Multiple model: sqft_living + sqft_living15",
            multiple_train,
            multiple_output,
            multiple_test,
            multiple_test_output,
        )
    )

    first_actual_price = float(test_data["price"].iloc[0])
    print("\nFirst test-house predictions")
    for label, weights in (
        ("No penalty", simple_weights_0_penalty),
        ("High penalty", simple_weights_high_penalty),
    ):
        prediction = float(predict_output(simple_test[:1], weights)[0])
        error = prediction - first_actual_price
        print(
            f"{label}: predicted=${prediction:,.2f}, "
            f"actual=${first_actual_price:,.2f}, "
            f"error=${error:,.2f}, absolute error=${abs(error):,.2f}"
        )

    print("\nMultiple-model sqft_living coefficient")
    print(f"No penalty: {multiple_weights_0_penalty[1]:.10f}")
    print(f"High penalty: {multiple_weights_high_penalty[1]:.10f}")


if __name__ == "__main__":
    main()
