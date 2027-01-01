"""Complete the Simple Linear Regression assignment for King County homes."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).parent
FULL_DATA_PATH = DATA_DIR / "kc_house_data.csv"
TRAIN_DATA_PATH = DATA_DIR / "kc_house_train_data.csv"
TEST_DATA_PATH = DATA_DIR / "kc_house_test_data.csv"

# Match the course CSV schema so identifiers and categorical values are not
# accidentally interpreted as numeric quantities.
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


def simple_linear_regression(input_feature, output):
    """Return (intercept, slope) using the closed-form least-squares solution."""
    x = np.asarray(input_feature, dtype=np.float64)
    y = np.asarray(output, dtype=np.float64)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Input feature and output must be one-dimensional.")
    if x.size != y.size:
        raise ValueError("Input feature and output must have equal lengths.")
    if x.size == 0:
        raise ValueError("Cannot fit a regression model with no observations.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Input feature and output must contain finite values.")

    x_mean = x.mean()
    y_mean = y.mean()
    variance_sum = np.square(x - x_mean).sum()
    if variance_sum == 0:
        raise ValueError("Cannot fit a slope when the input feature is constant.")

    slope = np.sum((x - x_mean) * (y - y_mean)) / variance_sum
    intercept = y_mean - slope * x_mean
    return float(intercept), float(slope)


def get_regression_predictions(input_feature, intercept, slope):
    """Predict output values from a feature and fitted line parameters."""
    predictions = intercept + slope * np.asarray(input_feature, dtype=np.float64)
    if predictions.ndim == 0:
        return float(predictions)
    return predictions


def get_residual_sum_of_squares(input_feature, output, intercept, slope):
    """Return the residual sum of squares for a feature/output dataset."""
    actual = np.asarray(output, dtype=np.float64)
    predicted = get_regression_predictions(input_feature, intercept, slope)
    residuals = actual - predicted
    return float(np.square(residuals).sum())


def inverse_regression_predictions(output, intercept, slope):
    """Estimate the feature value from an output using the fitted line."""
    if slope == 0:
        raise ValueError("Cannot invert a regression line with zero slope.")
    estimated_feature = (
        np.asarray(output, dtype=np.float64) - intercept
    ) / slope
    if estimated_feature.ndim == 0:
        return float(estimated_feature)
    return estimated_feature


def main():
    # The provided train/test CSVs already contain the assignment's
    # reproducible split; fit only on train data and evaluate on test data.
    all_sales = read_house_data(FULL_DATA_PATH)
    train_data = read_house_data(TRAIN_DATA_PATH)
    test_data = read_house_data(TEST_DATA_PATH)

    print("King County house data")
    print(f"Total houses: {len(all_sales):,}")
    print(
        "Average sale price: "
        f"${all_sales['price'].sum() / len(all_sales):,.2f}"
    )
    print(f"Training houses: {len(train_data):,}")
    print(f"Test houses: {len(test_data):,}")

    # Check the closed-form function on values that lie exactly on y = 1 + x.
    check_intercept, check_slope = simple_linear_regression(
        np.arange(5), 1 + np.arange(5)
    )
    if not (
        np.isclose(check_intercept, 1.0) and np.isclose(check_slope, 1.0)
    ):
        raise AssertionError("The regression helper failed its known-line check.")

    # Fit the square-footage model on the training data.
    sqft_intercept, sqft_slope = simple_linear_regression(
        train_data["sqft_living"], train_data["price"]
    )
    print("\nSquare-footage model")
    print(f"Intercept: {sqft_intercept:.10f}")
    print(f"Slope: {sqft_slope:.10f}")

    # Quiz: estimate the price of a 2,650-square-foot house.
    price_for_2650_sqft = get_regression_predictions(
        2650, sqft_intercept, sqft_slope
    )
    print(f"Predicted price for 2,650 sqft: ${price_for_2650_sqft:,.2f}")

    # Quiz: training RSS for the square-footage model.
    sqft_train_rss = get_residual_sum_of_squares(
        train_data["sqft_living"],
        train_data["price"],
        sqft_intercept,
        sqft_slope,
    )
    print(f"Training RSS (sqft_living): {sqft_train_rss:.10f}")

    # Quiz: invert the square-footage regression line for an $800,000 house.
    sqft_for_800000 = inverse_regression_predictions(
        800000, sqft_intercept, sqft_slope
    )
    print(f"Estimated sqft for an $800,000 house: {sqft_for_800000:,.2f}")

    # Fit the bedrooms model on the same training observations.
    bedroom_intercept, bedroom_slope = simple_linear_regression(
        train_data["bedrooms"], train_data["price"]
    )
    print("\nBedroom model")
    print(f"Intercept: {bedroom_intercept:.10f}")
    print(f"Slope: {bedroom_slope:.10f}")

    # Compare both models on the held-out test data.
    bedroom_test_rss = get_residual_sum_of_squares(
        test_data["bedrooms"],
        test_data["price"],
        bedroom_intercept,
        bedroom_slope,
    )
    sqft_test_rss = get_residual_sum_of_squares(
        test_data["sqft_living"],
        test_data["price"],
        sqft_intercept,
        sqft_slope,
    )
    print("\nTest RSS comparison")
    print(f"Bedrooms model RSS: {bedroom_test_rss:.10f}")
    print(f"Sqft model RSS: {sqft_test_rss:.10f}")
    print(
        "Lower test RSS: "
        + ("sqft_living model" if sqft_test_rss < bedroom_test_rss else "bedrooms model")
    )


if __name__ == "__main__":
    main()
