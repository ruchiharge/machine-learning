"""Complete the Week 3 polynomial regression assignment."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial


DATA_DIR = Path(__file__).parent
PLOT_DIR = DATA_DIR / "polynomial_plots"
FULL_DATA_PATH = DATA_DIR / "kc_house_data.csv"
TRAIN_DATA_PATH = DATA_DIR / "wk3_kc_house_train_data.csv"
VALID_DATA_PATH = DATA_DIR / "wk3_kc_house_valid_data.csv"
TEST_DATA_PATH = DATA_DIR / "wk3_kc_house_test_data.csv"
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
    """Read a supplied course CSV and validate its required columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Required course data file not found: {path}")
    data = pd.read_csv(path, dtype=CSV_DTYPES)
    missing = {"sqft_living", "price"} - set(data.columns)
    if missing:
        raise ValueError(f"Course data file is missing columns: {sorted(missing)}")
    return data


def polynomial_sframe(feature, degree):
    """Return a DataFrame with feature powers from 1 through degree."""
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


def fit_polynomial(data, degree):
    """Fit a polynomial using a scaled domain for stable high-degree fitting."""
    return Polynomial.fit(
        data["sqft_living"].to_numpy(dtype=np.float64),
        data["price"].to_numpy(dtype=np.float64),
        degree,
    )


def polynomial_rss(model, data):
    """Compute the residual sum of squares for one fitted polynomial."""
    predictions = model(data["sqft_living"].to_numpy(dtype=np.float64))
    residuals = data["price"].to_numpy(dtype=np.float64) - predictions
    return float(np.square(residuals).sum())


def print_coefficients(model, title):
    """Print coefficients converted to the original sqft power basis."""
    coefficients = model.convert().coef
    print(f"\n{title} coefficients (power_0 is the intercept):")
    for power, coefficient in enumerate(coefficients):
        print(f"  power_{power}: {coefficient:.8g}")


def save_degree_comparison_plot(sales, models):
    """Save scatter data and fitted degree 1, 2, 3, and 15 curves."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    ordered = sales.sort_values(["sqft_living", "price"])
    x_values = ordered["sqft_living"].to_numpy(dtype=np.float64)
    y_values = ordered["price"].to_numpy(dtype=np.float64)
    x_grid = np.linspace(x_values.min(), x_values.max(), 1000)

    figure, axis = plt.subplots(figsize=(12, 7))
    axis.scatter(x_values, y_values, s=8, alpha=0.15, label="House sales")
    for degree, model in models.items():
        axis.plot(
            x_grid,
            model(x_grid),
            linewidth=2,
            label=f"Degree {degree}",
        )
    axis.set_xlabel("Living area (sqft)")
    axis.set_ylabel("Sale price ($)")
    axis.set_title("Polynomial regression by degree")
    axis.legend()
    figure.tight_layout()
    output_path = PLOT_DIR / "polynomial_degree_comparison.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def save_subset_comparison_plot(subsets, subset_models):
    """Save separate degree-15 fits for the four provided data subsets."""
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    for axis, (name, data) in zip(axes.flat, subsets.items()):
        ordered = data.sort_values(["sqft_living", "price"])
        x_values = ordered["sqft_living"].to_numpy(dtype=np.float64)
        y_values = ordered["price"].to_numpy(dtype=np.float64)
        x_grid = np.linspace(x_values.min(), x_values.max(), 800)

        axis.scatter(x_values, y_values, s=8, alpha=0.15)
        axis.plot(x_grid, subset_models[name](x_grid), color="red", linewidth=2)
        axis.set_title(name)
        axis.set_xlabel("Living area (sqft)")
        axis.set_ylabel("Sale price ($)")

    figure.suptitle("Degree-15 polynomial fits across four subsets")
    figure.tight_layout()
    output_path = PLOT_DIR / "degree15_subset_comparison.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def main():
    # Fit degrees 1, 2, 3, and 15 on all sales and save their comparison plot.
    sales = read_sales_data(FULL_DATA_PATH).sort_values(
        ["sqft_living", "price"]
    )
    full_models = {
        degree: fit_polynomial(sales, degree)
        for degree in [1, 2, 3, 15]
    }

    print(f"Full sales records: {len(sales):,}")
    print("\n1. Full-data polynomial models")
    for degree, model in full_models.items():
        print_coefficients(model, f"Degree {degree}")
    degree_plot = save_degree_comparison_plot(sales, full_models)
    print(f"Degree comparison plot: {degree_plot}")

    # Fit degree 15 independently on each supplied subset and compare the
    # highest-order coefficient signs and plots.
    subsets = {
        name: read_sales_data(path)
        for name, path in SUBSET_PATHS.items()
    }
    subset_models = {
        name: fit_polynomial(data, 15)
        for name, data in subsets.items()
    }

    print("\n2. Degree-15 subset coefficients")
    power_15_signs = []
    for name, model in subset_models.items():
        coefficients = model.convert().coef
        power_15 = float(coefficients[15])
        sign = "positive" if power_15 > 0 else "negative"
        power_15_signs.append(sign)
        print(f"{name}: power_15={power_15:.8g} ({sign})")
        print_coefficients(model, name)
    signs_same = len(set(power_15_signs)) == 1
    print(f"Power_15 has the same sign in all subsets: {signs_same}")
    subset_plot = save_subset_comparison_plot(subsets, subset_models)
    print(f"Subset comparison plot: {subset_plot}")

    # Select polynomial degree using validation RSS only, then evaluate that
    # selected degree once on the held-out test data.
    train_data = read_sales_data(TRAIN_DATA_PATH)
    valid_data = read_sales_data(VALID_DATA_PATH)
    test_data = read_sales_data(TEST_DATA_PATH)
    validation_rss = {}

    print("\n3. Validation RSS by polynomial degree")
    for degree in range(1, 16):
        model = fit_polynomial(train_data, degree)
        validation_rss[degree] = polynomial_rss(model, valid_data)
        print(f"Degree {degree:2d}: {validation_rss[degree]:.10g}")

    best_degree = min(validation_rss, key=validation_rss.get)
    best_model = fit_polynomial(train_data, best_degree)
    test_rss = polynomial_rss(best_model, test_data)
    print(f"\nLowest validation RSS: degree {best_degree}")
    print(f"Test RSS for degree {best_degree}: {test_rss:.10g}")


if __name__ == "__main__":
    main()
