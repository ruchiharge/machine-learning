"""Complete the Week 2 multiple linear regression assignment."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


DATA_DIR = Path(__file__).parent
TRAIN_DATA_PATH = DATA_DIR / "kc_house_train_data.csv"
TEST_DATA_PATH = DATA_DIR / "kc_house_test_data.csv"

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

MODEL_1_FEATURES = ["sqft_living", "bedrooms", "bathrooms", "lat", "long"]
MODEL_2_FEATURES = MODEL_1_FEATURES + ["bed_bath_rooms"]
MODEL_3_FEATURES = MODEL_2_FEATURES + [
    "bedrooms_squared",
    "log_sqft_living",
    "lat_plus_long",
]


def read_house_data(path):
    """Read a supplied course CSV using explicit types for its columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Required course data file not found: {path}")
    return pd.read_csv(path, dtype=CSV_DTYPES)


def add_engineered_features(data):
    """Return a copy of the data with the four assignment features added."""
    featured_data = data.copy()
    featured_data["bedrooms_squared"] = featured_data["bedrooms"] ** 2
    featured_data["bed_bath_rooms"] = (
        featured_data["bedrooms"] * featured_data["bathrooms"]
    )
    featured_data["log_sqft_living"] = np.log(featured_data["sqft_living"])
    featured_data["lat_plus_long"] = featured_data["lat"] + featured_data["long"]
    return featured_data


def residual_sum_of_squares(model, data, features):
    """Compute RSS for a fitted model on the specified data."""
    predictions = model.predict(data[features])
    residuals = data["price"].to_numpy() - predictions
    return float(np.square(residuals).sum())


def main():
    train_data = add_engineered_features(read_house_data(TRAIN_DATA_PATH))
    test_data = add_engineered_features(read_house_data(TEST_DATA_PATH))

    # Quiz: report means of engineered features using the test set only.
    engineered_features = [
        "bedrooms_squared",
        "bed_bath_rooms",
        "log_sqft_living",
        "lat_plus_long",
    ]
    print(f"Training houses: {len(train_data):,}")
    print(f"Test houses: {len(test_data):,}")
    print("\n1. Test-set engineered-feature means")
    for feature in engineered_features:
        print(f"{feature}: {test_data[feature].mean():.2f}")

    # Fit each nested model on the same training rows.
    feature_sets = {
        "Model 1": MODEL_1_FEATURES,
        "Model 2": MODEL_2_FEATURES,
        "Model 3": MODEL_3_FEATURES,
    }
    models = {}
    print("\n2. Fitted coefficients")
    for model_name, features in feature_sets.items():
        model = LinearRegression(fit_intercept=True)
        model.fit(train_data[features], train_data["price"])
        models[model_name] = model

        coefficients = dict(zip(features, model.coef_))
        print(f"\n{model_name}")
        print(f"intercept: {model.intercept_:.10f}")
        for feature in features:
            print(f"{feature}: {coefficients[feature]:.10f}")
        bathroom_coefficient = coefficients["bathrooms"]
        sign = "positive" if bathroom_coefficient > 0 else "negative"
        print(f"bathrooms coefficient sign: {sign}")

    # Compare training and test RSS for all models.
    train_rss = {}
    test_rss = {}
    print("\n3. RSS by model")
    for model_name, features in feature_sets.items():
        train_rss[model_name] = residual_sum_of_squares(
            models[model_name], train_data, features
        )
        test_rss[model_name] = residual_sum_of_squares(
            models[model_name], test_data, features
        )
        print(
            f"{model_name}: train RSS={train_rss[model_name]:.10f}, "
            f"test RSS={test_rss[model_name]:.10f}"
        )

    print(
        "\nLowest training RSS: "
        + min(train_rss, key=train_rss.get)
    )
    print(
        "Lowest test RSS: "
        + min(test_rss, key=test_rss.get)
    )


if __name__ == "__main__":
    main()
