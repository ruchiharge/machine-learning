"""Week 4 ridge-regression assignment using pandas and scikit-learn."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


DATA_DIR = Path(__file__).parent
PLOT_DIR = DATA_DIR / "ridge_plots"
FULL_DATA_PATH = DATA_DIR / "kc_house_data.csv"
TRAIN_DATA_PATH = DATA_DIR / "wk3_kc_house_train_data.csv"
VALID_DATA_PATH = DATA_DIR / "wk3_kc_house_valid_data.csv"
TEST_DATA_PATH = DATA_DIR / "wk3_kc_house_test_data.csv"
SHUFFLED_DATA_PATH = DATA_DIR / "wk3_kc_house_train_valid_shuffled.csv"
SUBSET_PATHS = {
    f"set_{number}": DATA_DIR / f"wk3_kc_house_set_{number}_data.csv"
    for number in range(1, 5)
}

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


def read_sales_data(path):
    """Read a course CSV and verify the columns needed by this assignment."""
    if not path.is_file():
        raise FileNotFoundError(f"Required course data file not found: {path}")
    data = pd.read_csv(path, dtype=CSV_DTYPES)
    missing = {"sqft_living", "price"} - set(data.columns)
    if missing:
        raise ValueError(f"Course data file is missing columns: {sorted(missing)}")
    return data


def polynomial_sframe(feature, degree):
    """Return polynomial powers 1 through degree as a pandas DataFrame."""
    if degree < 1:
        raise ValueError("Polynomial degree must be at least 1.")

    values = np.asarray(feature, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("The feature input must be one-dimensional.")

    return pd.DataFrame(
        {
            f"power_{power}": values**power
            for power in range(1, degree + 1)
        }
    )


def fit_normalized_ridge(features, target, l2_penalty):
    """Fit Ridge with the legacy sklearn normalize=True feature scaling.

    Recent scikit-learn releases removed Ridge(normalize=True). The legacy
    option centered each feature and divided it by its centered L2 norm.
    Coefficients are converted back to the original feature scale here.
    """
    feature_values = np.asarray(features, dtype=np.float64)
    target_values = np.asarray(target, dtype=np.float64)
    feature_means = feature_values.mean(axis=0)
    centered_features = feature_values - feature_means
    feature_scales = np.linalg.norm(centered_features, axis=0)
    feature_scales[feature_scales == 0.0] = 1.0
    normalized_features = centered_features / feature_scales

    estimator = Ridge(alpha=l2_penalty)
    estimator.fit(normalized_features, target_values)

    coefficients = estimator.coef_ / feature_scales
    intercept = estimator.intercept_ - coefficients @ feature_means
    return float(intercept), coefficients


def predict_ridge(model, features):
    """Predict from a (raw-scale intercept, raw-scale coefficients) pair."""
    intercept, coefficients = model
    return intercept + np.asarray(features, dtype=np.float64) @ coefficients


def residual_sum_of_squares(actual, predicted):
    """Return the residual sum of squares for two one-dimensional arrays."""
    residuals = np.asarray(actual, dtype=np.float64) - np.asarray(
        predicted, dtype=np.float64
    )
    return float(residuals @ residuals)


def print_coefficients(model, label):
    """Print the fitted intercept and all polynomial feature coefficients."""
    intercept, coefficients = model
    print(f"\n{label} coefficients:")
    print(f"  intercept: {intercept:.8g}")
    for power, coefficient in enumerate(coefficients, start=1):
        print(f"  power_{power}: {coefficient:.8g}")


def save_full_data_plot(sales, model):
    """Save the full-data degree-15 ridge fit."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    ordered = sales.sort_values(["sqft_living", "price"])
    x_values = ordered["sqft_living"].to_numpy(dtype=np.float64)
    y_values = ordered["price"].to_numpy(dtype=np.float64)
    x_grid = np.linspace(x_values.min(), x_values.max(), 1000)
    features = polynomial_sframe(x_grid, 15)

    figure, axis = plt.subplots(figsize=(12, 7))
    axis.scatter(x_values, y_values, s=8, alpha=0.15, label="House sales")
    axis.plot(
        x_grid,
        predict_ridge(model, features),
        color="red",
        linewidth=2,
        label="Degree 15 ridge fit",
    )
    axis.set_xlabel("Living area (sqft)")
    axis.set_ylabel("Sale price ($)")
    axis.set_title("Degree-15 polynomial ridge regression")
    axis.legend()
    figure.tight_layout()
    output_path = PLOT_DIR / "full_data_degree15.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def save_subset_plot(subsets, models, filename, title):
    """Save the four fitted subset curves, each with its own plot scale."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    for axis, (name, data) in zip(axes.flat, subsets.items()):
        ordered = data.sort_values(["sqft_living", "price"])
        x_values = ordered["sqft_living"].to_numpy(dtype=np.float64)
        y_values = ordered["price"].to_numpy(dtype=np.float64)
        x_grid = np.linspace(x_values.min(), x_values.max(), 800)
        features = polynomial_sframe(x_grid, 15)

        axis.scatter(x_values, y_values, s=8, alpha=0.15)
        axis.plot(
            x_grid,
            predict_ridge(models[name], features),
            color="red",
            linewidth=2,
        )
        axis.set_title(name)
        axis.set_xlabel("Living area (sqft)")
        axis.set_ylabel("Sale price ($)")

    figure.suptitle(title)
    figure.tight_layout()
    output_path = PLOT_DIR / filename
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def k_fold_cross_validation(k, l2_penalty, features, output):
    """Return average validation RSS over k contiguous shuffled-data folds."""
    if k < 2:
        raise ValueError("k must be at least 2.")
    if len(features) != len(output):
        raise ValueError("Feature and output row counts must match.")

    output_values = np.asarray(output, dtype=np.float64)
    row_count = len(features)
    fold_rss = []

    for fold in range(k):
        start = (row_count * fold) // k
        end = (row_count * (fold + 1)) // k
        validation_features = features[start:end]
        validation_output = output_values[start:end]
        training_features = pd.concat(
            [features.iloc[:start], features.iloc[end:]],
            ignore_index=True,
        )
        training_output = np.concatenate(
            [output_values[:start], output_values[end:]]
        )

        model = fit_normalized_ridge(
            training_features,
            training_output,
            l2_penalty,
        )
        predictions = predict_ridge(model, validation_features)
        fold_rss.append(
            residual_sum_of_squares(validation_output, predictions)
        )

    return float(np.mean(fold_rss))


def main():
    degree = 15

    # Fit the full-data degree-15 model with the small penalty from the quiz.
    sales = read_sales_data(FULL_DATA_PATH).sort_values(
        ["sqft_living", "price"]
    )
    full_features = polynomial_sframe(sales["sqft_living"], degree)
    full_model = fit_normalized_ridge(
        full_features,
        sales["price"],
        1.5e-5,
    )
    print(f"Full sales records: {len(sales):,}")
    print_coefficients(full_model, "Full data, alpha=1.5e-5")
    full_plot = save_full_data_plot(sales, full_model)
    print(f"Full-data plot: {full_plot}")

    # Compare degree-15 fits on the four supplied subsets with a tiny penalty.
    subsets = {
        name: read_sales_data(path)
        for name, path in SUBSET_PATHS.items()
    }
    small_penalty_models = {}
    small_penalty_power_1 = []
    for name, data in subsets.items():
        features = polynomial_sframe(data["sqft_living"], degree)
        model = fit_normalized_ridge(features, data["price"], 1e-9)
        small_penalty_models[name] = model
        small_penalty_power_1.append(float(model[1][0]))
        print_coefficients(model, f"{name}, alpha=1e-9")

    print(
        "\nSmall-penalty power_1 range: "
        f"{min(small_penalty_power_1):.8g} to "
        f"{max(small_penalty_power_1):.8g}"
    )
    small_plot = save_subset_plot(
        subsets,
        small_penalty_models,
        "subsets_alpha_1e-9.png",
        "Degree-15 fits on four subsets (alpha=1e-9)",
    )
    print(f"Small-penalty subset plot: {small_plot}")

    # Refit the same subsets with the larger penalty and compare power_1.
    large_penalty_models = {}
    large_penalty_power_1 = []
    for name, data in subsets.items():
        features = polynomial_sframe(data["sqft_living"], degree)
        model = fit_normalized_ridge(features, data["price"], 1.23e2)
        large_penalty_models[name] = model
        large_penalty_power_1.append(float(model[1][0]))
        print_coefficients(model, f"{name}, alpha=1.23e2")

    print(
        "\nLarge-penalty power_1 range: "
        f"{min(large_penalty_power_1):.8g} to "
        f"{max(large_penalty_power_1):.8g}"
    )
    large_plot = save_subset_plot(
        subsets,
        large_penalty_models,
        "subsets_alpha_1.23e2.png",
        "Degree-15 fits on four subsets (alpha=1.23e2)",
    )
    print(f"Large-penalty subset plot: {large_plot}")

    # Select alpha using 10-fold CV on the supplied shuffled train/validation set.
    shuffled = read_sales_data(SHUFFLED_DATA_PATH)
    shuffled_features = polynomial_sframe(shuffled["sqft_living"], degree)
    penalties = np.logspace(3, 9, num=13)
    validation_errors = {}

    print(f"\nShuffled train/validation records: {len(shuffled):,}")
    print("10-fold cross-validation RSS by L2 penalty")
    for penalty in penalties:
        average_rss = k_fold_cross_validation(
            10,
            float(penalty),
            shuffled_features,
            shuffled["price"],
        )
        validation_errors[float(penalty)] = average_rss
        print(f"  alpha={penalty:.8g}: average RSS={average_rss:.10g}")

    best_penalty = min(validation_errors, key=validation_errors.get)
    print(f"Best L2 penalty: {best_penalty:.8g}")

    # Fit the final model on all shuffled training/validation rows and test it.
    final_model = fit_normalized_ridge(
        shuffled_features,
        shuffled["price"],
        best_penalty,
    )
    test_data = read_sales_data(TEST_DATA_PATH)
    test_features = polynomial_sframe(test_data["sqft_living"], degree)
    test_predictions = predict_ridge(final_model, test_features)
    test_rss = residual_sum_of_squares(test_data["price"], test_predictions)
    print(f"Test records: {len(test_data):,}")
    print(f"Test RSS at alpha={best_penalty:.8g}: {test_rss:.10g}")


if __name__ == "__main__":
    main()
