"""Week 5 LASSO feature-selection assignment using pandas and scikit-learn."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso


DATA_DIR = Path(__file__).parent
FULL_DATA_PATH = DATA_DIR.parent / "module4" / "kc_house_data.csv"
TRAIN_DATA_PATH = DATA_DIR / "wk3_kc_house_train_data.csv"
VALID_DATA_PATH = DATA_DIR / "wk3_kc_house_valid_data.csv"
TEST_DATA_PATH = DATA_DIR / "wk3_kc_house_test_data.csv"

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

ALL_FEATURES = [
    "bedrooms",
    "bedrooms_square",
    "bathrooms",
    "sqft_living",
    "sqft_living_sqrt",
    "sqft_lot",
    "sqft_lot_sqrt",
    "floors",
    "floors_square",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
]


@dataclass
class NormalizedLassoModel:
    estimator: Lasso
    feature_means: np.ndarray
    feature_scales: np.ndarray
    feature_names: list

    @property
    def coefficients(self):
        """Return coefficients in the original, unnormalized feature units."""
        return self.estimator.coef_ / self.feature_scales

    @property
    def intercept(self):
        """Return the intercept corresponding to original feature values."""
        return float(
            self.estimator.intercept_
            - self.feature_means @ self.coefficients
        )

    def predict(self, features):
        values = np.asarray(features, dtype=np.float64)
        normalized = (values - self.feature_means) / self.feature_scales
        return self.estimator.predict(normalized)


def read_sales_data(path):
    """Read a course CSV using explicit column types."""
    if not path.is_file():
        raise FileNotFoundError(f"Required course data file not found: {path}")
    data = pd.read_csv(path, dtype=CSV_DTYPES)
    if "price" not in data:
        raise ValueError(f"Course data file is missing the price column: {path}")
    return add_engineered_features(data)


def add_engineered_features(data):
    """Add the polynomial and square-root features used in the assignment."""
    result = data.copy()
    result["bedrooms_square"] = result["bedrooms"] ** 2
    result["sqft_living_sqrt"] = np.sqrt(result["sqft_living"])
    result["sqft_lot_sqrt"] = np.sqrt(result["sqft_lot"])
    result["floors"] = result["floors"].astype(np.float64)
    result["floors_square"] = result["floors"] ** 2
    return result


def fit_lasso(features, target, l1_penalty):
    """Fit Lasso after legacy normalize=True L2-norm feature scaling.

    scikit-learn removed the normalize parameter. The old behavior centered
    each input column and divided it by its centered L2 norm before fitting.
    """
    feature_values = np.asarray(features, dtype=np.float64)
    target_values = np.asarray(target, dtype=np.float64)
    feature_means = feature_values.mean(axis=0)
    centered_features = feature_values - feature_means
    feature_scales = np.linalg.norm(centered_features, axis=0)
    feature_scales[feature_scales == 0.0] = 1.0
    normalized_features = centered_features / feature_scales

    estimator = Lasso(alpha=l1_penalty, max_iter=100_000, tol=1e-6)
    estimator.fit(normalized_features, target_values)
    return NormalizedLassoModel(
        estimator=estimator,
        feature_means=feature_means,
        feature_scales=feature_scales,
        feature_names=list(features.columns),
    )


def get_nonzero_features(model):
    """Return nonzero feature names and the total count including intercept."""
    nonzero_indices = np.flatnonzero(model.coefficients)
    names = [model.feature_names[index] for index in nonzero_indices]
    if model.intercept != 0.0:
        names.append("intercept")
    return names, len(names)


def residual_sum_of_squares(model, features, target):
    """Compute RSS for a fitted LASSO model on a dataset."""
    errors = model.predict(features) - np.asarray(target, dtype=np.float64)
    return float(errors @ errors)


def print_nonzero_weights(model, label):
    """Print the nonzero intercept and feature coefficients."""
    names, _ = get_nonzero_features(model)
    print(f"\n{label}")
    print(f"  intercept: {model.intercept:.10g}")
    for name in names:
        if name != "intercept":
            coefficient = model.coefficients[model.feature_names.index(name)]
            print(f"  {name}: {coefficient:.10g}")


def main():
    full_data = read_sales_data(FULL_DATA_PATH)
    full_model = fit_lasso(
        full_data[ALL_FEATURES],
        full_data["price"],
        l1_penalty=5e2,
    )
    full_nonzero_features, full_nonzero_count = get_nonzero_features(full_model)
    print(f"Full sales records: {len(full_data):,}")
    print_nonzero_weights(full_model, "Full-data LASSO (alpha=5e2)")
    print(f"Selected features: {full_nonzero_features}")
    print(f"Nonzero weights including intercept: {full_nonzero_count}")

    train_data = read_sales_data(TRAIN_DATA_PATH)
    valid_data = read_sales_data(VALID_DATA_PATH)
    test_data = read_sales_data(TEST_DATA_PATH)
    train_features = train_data[ALL_FEATURES]
    valid_features = valid_data[ALL_FEATURES]
    test_features = test_data[ALL_FEATURES]

    # Select the L1 penalty with the lowest validation RSS.
    validation_results = {}
    print("\nValidation RSS across L1 penalties")
    for penalty in np.logspace(1, 7, num=13):
        model = fit_lasso(
            train_features,
            train_data["price"],
            float(penalty),
        )
        validation_rss = residual_sum_of_squares(
            model,
            valid_features,
            valid_data["price"],
        )
        validation_results[float(penalty)] = (validation_rss, model)
        print(f"  alpha={penalty:.8g}: validation RSS={validation_rss:.10g}")

    best_penalty = min(
        validation_results,
        key=lambda penalty: validation_results[penalty][0],
    )
    best_validation_rss, best_model = validation_results[best_penalty]
    best_test_rss = residual_sum_of_squares(
        best_model,
        test_features,
        test_data["price"],
    )
    _, best_nonzero_count = get_nonzero_features(best_model)
    print(f"\nBest validation penalty: {best_penalty:.10g}")
    print(f"Best validation RSS: {best_validation_rss:.10g}")
    print(f"Test RSS at best penalty: {best_test_rss:.10g}")
    print(f"Nonzero weights at best penalty: {best_nonzero_count}")

    # Find a coarse penalty interval around models with exactly seven weights.
    max_nonzeros = 7
    coarse_penalties = np.logspace(1, 4, num=20)
    coarse_counts = []
    print("\nCoarse sparsity search")
    for penalty in coarse_penalties:
        model = fit_lasso(
            train_features,
            train_data["price"],
            float(penalty),
        )
        _, nonzero_count = get_nonzero_features(model)
        coarse_counts.append(nonzero_count)
        print(f"  alpha={penalty:.8g}: nonzero weights={nonzero_count}")

    penalties_with_too_many = [
        float(penalty)
        for penalty, count in zip(coarse_penalties, coarse_counts)
        if count > max_nonzeros
    ]
    penalties_with_too_few = [
        float(penalty)
        for penalty, count in zip(coarse_penalties, coarse_counts)
        if count < max_nonzeros
    ]
    if not penalties_with_too_many or not penalties_with_too_few:
        raise ValueError(
            "The coarse penalty grid did not bracket a seven-weight model."
        )

    l1_penalty_min = max(penalties_with_too_many)
    l1_penalty_max = min(penalties_with_too_few)
    if l1_penalty_min >= l1_penalty_max:
        raise ValueError(
            "The coarse penalty grid did not produce an ordered sparsity interval."
        )
    print(f"\nl1_penalty_min (last with too many weights): {l1_penalty_min:.10g}")
    print(f"l1_penalty_max (first with too few weights): {l1_penalty_max:.10g}")

    # Search the interval for a seven-weight model with the lowest validation RSS.
    sparse_candidates = []
    print("\nNarrow seven-weight penalty search")
    for penalty in np.linspace(l1_penalty_min, l1_penalty_max, num=20):
        model = fit_lasso(
            train_features,
            train_data["price"],
            float(penalty),
        )
        _, nonzero_count = get_nonzero_features(model)
        if nonzero_count == max_nonzeros:
            validation_rss = residual_sum_of_squares(
                model,
                valid_features,
                valid_data["price"],
            )
            sparse_candidates.append(
                (validation_rss, float(penalty), model)
            )
            print(
                f"  alpha={penalty:.10g}: validation RSS={validation_rss:.10g}, "
                f"nonzero weights={nonzero_count}"
            )
        else:
            print(
                f"  alpha={penalty:.10g}: nonzero weights={nonzero_count}"
            )

    if not sparse_candidates:
        raise ValueError(
            "The narrow penalty grid contained no model with exactly seven weights."
        )

    sparse_validation_rss, sparse_penalty, sparse_model = min(
        sparse_candidates,
        key=lambda candidate: candidate[0],
    )
    sparse_features, sparse_nonzero_count = get_nonzero_features(sparse_model)
    print(f"\nBest seven-weight penalty: {sparse_penalty:.10g}")
    print(f"Validation RSS for sparse model: {sparse_validation_rss:.10g}")
    print(f"Nonzero weights: {sparse_nonzero_count}")
    print(f"Selected features: {sparse_features}")
    print_nonzero_weights(sparse_model, "Best seven-weight model")


if __name__ == "__main__":
    main()
