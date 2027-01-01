"""Week 6 k-nearest-neighbors regression assignment."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).parent
TRAIN_DATA_PATH = DATA_DIR / "kc_house_data_small_train.csv"
TEST_DATA_PATH = DATA_DIR / "kc_house_data_small_test.csv"
VALID_DATA_PATH = DATA_DIR / "kc_house_data_validation.csv"

FEATURE_LIST = [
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
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
]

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
    """Read one of the supplied small-data CSV splits."""
    if not path.is_file():
        raise FileNotFoundError(f"Required course data file not found: {path}")
    data = pd.read_csv(path, dtype=CSV_DTYPES)
    missing = {"price", *FEATURE_LIST} - set(data.columns)
    if missing:
        raise ValueError(f"Course data file is missing columns: {sorted(missing)}")
    return data


def get_numpy_data(data, features, output):
    """Return an intercept-augmented feature matrix and output array."""
    missing = set(features + [output]) - set(data.columns)
    if missing:
        raise ValueError(f"Data is missing required columns: {sorted(missing)}")

    columns = [np.ones(len(data), dtype=np.float64)]
    columns.extend(
        data[feature].to_numpy(dtype=np.float64) for feature in features
    )
    return np.column_stack(columns), data[output].to_numpy(dtype=np.float64)


def normalize_features(feature_matrix):
    """Normalize each feature column and return its original 2-norm."""
    features = np.asarray(feature_matrix, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional.")

    norms = np.linalg.norm(features, axis=0)
    if np.any(norms == 0.0):
        raise ValueError("Cannot normalize a feature column with zero norm.")
    return features / norms, norms


def compute_distances(features_instances, features_query):
    """Compute Euclidean distances from one query to all instances."""
    instances = np.asarray(features_instances, dtype=np.float64)
    query = np.asarray(features_query, dtype=np.float64)
    if instances.ndim != 2 or query.ndim != 1:
        raise ValueError("Instances must be 2D and the query must be 1D.")
    if instances.shape[1] != query.size:
        raise ValueError("Query feature count must match instance feature count.")
    return np.sqrt(np.sum((instances - query) ** 2, axis=1))


def k_nearest_neighbors(k, feature_train, features_query):
    """Return the indices of the k closest training rows to one query."""
    if not 1 <= k <= len(feature_train):
        raise ValueError("k must be between 1 and the number of training rows.")
    distances = compute_distances(feature_train, features_query)
    return np.argsort(distances, kind="stable")[:k]


def predict_output_of_query(k, features_train, output_train, features_query):
    """Predict one query's output by averaging its k nearest neighbors."""
    neighbors = k_nearest_neighbors(k, features_train, features_query)
    return float(np.mean(np.asarray(output_train)[neighbors]))


def nearest_neighbors_for_queries(
    features_train,
    features_queries,
    k,
    batch_size=64,
):
    """Find sorted neighbor indices for a query matrix in memory-bounded batches."""
    train = np.asarray(features_train, dtype=np.float64)
    queries = np.asarray(features_queries, dtype=np.float64)
    if train.ndim != 2 or queries.ndim != 2:
        raise ValueError("Training and query features must both be 2D.")
    if train.shape[1] != queries.shape[1]:
        raise ValueError("Training and query feature counts must match.")
    if not 1 <= k <= len(train):
        raise ValueError("k must be between 1 and the number of training rows.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    all_neighbors = np.empty((len(queries), k), dtype=np.int64)
    for start in range(0, len(queries), batch_size):
        stop = min(start + batch_size, len(queries))
        differences = queries[start:stop, np.newaxis, :] - train[np.newaxis, :, :]
        squared_distances = np.sum(differences**2, axis=2)
        all_neighbors[start:stop] = np.argsort(
            squared_distances,
            axis=1,
            kind="stable",
        )[:, :k]
    return all_neighbors


def predict_output(k, features_train, output_train, features_query):
    """Predict outputs for all queries using the mean of k nearest prices."""
    neighbors = nearest_neighbors_for_queries(features_train, features_query, k)
    return np.asarray(output_train, dtype=np.float64)[neighbors].mean(axis=1)


def residual_sum_of_squares(actual, predicted):
    """Compute residual sum of squares."""
    errors = np.asarray(predicted, dtype=np.float64) - np.asarray(
        actual,
        dtype=np.float64,
    )
    return float(errors @ errors)


def main():
    train = read_house_data(TRAIN_DATA_PATH)
    test = read_house_data(TEST_DATA_PATH)
    validation = read_house_data(VALID_DATA_PATH)

    features_train, output_train = get_numpy_data(train, FEATURE_LIST, "price")
    features_test, output_test = get_numpy_data(test, FEATURE_LIST, "price")
    features_valid, output_valid = get_numpy_data(
        validation,
        FEATURE_LIST,
        "price",
    )
    features_train, norms = normalize_features(features_train)
    features_test /= norms
    features_valid /= norms

    print(f"Training houses: {len(train):,}")
    print(f"Validation houses: {len(validation):,}")
    print(f"Test houses: {len(test):,}")
    print(f"Feature vector length including intercept: {features_train.shape[1]}")

    # Check the notebook's distance and vectorization values.
    query = features_test[0]
    tenth_house_distance = compute_distances(features_train[9:10], query)[0]
    first_ten_distances = compute_distances(features_train[:10], query)
    difference_to_last = features_train[-1] - query
    all_training_distances = compute_distances(features_train, query)
    print(f"Distance to 10th training house: {tenth_house_distance:.12g}")
    print(
        "Closest among first 10 training houses (zero-based index): "
        f"{int(np.argmin(first_ten_distances))}"
    )
    print(f"diff[-1].sum(): {difference_to_last.sum():.12g}")
    print(f"Distance to training house 101: {all_training_distances[100]:.12g}")
    if not np.isclose(
        difference_to_last.sum(),
        -0.0934339605842,
        atol=5e-8,
        rtol=0.0,
    ):
        raise AssertionError("The notebook's vectorized-difference check failed.")
    if not np.isclose(
        all_training_distances[100],
        0.0237082324496,
        atol=1e-10,
        rtol=0.0,
    ):
        raise AssertionError("The notebook's distance check failed.")

    # Answer the single-query and k-neighbor questions for test house 3.
    query_index = 2
    query_neighbors = k_nearest_neighbors(
        4,
        features_train,
        features_test[query_index],
    )
    one_neighbor = int(
        k_nearest_neighbors(
            1,
            features_train,
            features_test[query_index],
        )[0]
    )
    one_neighbor_prediction = float(output_train[one_neighbor])
    four_neighbor_prediction = predict_output_of_query(
        4,
        features_train,
        output_train,
        features_test[query_index],
    )
    print("\nThird test-house query")
    print(f"Closest training-house index (zero-based): {one_neighbor}")
    print(f"Closest training-house index (one-based): {one_neighbor + 1}")
    print(f"One-neighbor predicted price: ${one_neighbor_prediction:,.2f}")
    print(f"Four nearest training indices (zero-based): {query_neighbors.tolist()}")
    print(f"Four-neighbor predicted price: ${four_neighbor_prediction:,.2f}")

    # Find the lowest prediction among the first 10 test houses with k=10.
    first_ten_predictions = predict_output(
        10,
        features_train,
        output_train,
        features_test[:10],
    )
    lowest_prediction_index = int(np.argmin(first_ten_predictions))
    print("\nFirst 10 test-house predictions with k=10")
    print(f"Predictions: {np.round(first_ten_predictions, 2).tolist()}")
    print(
        f"Lowest predicted-value index: {lowest_prediction_index} "
        f"(one-based {lowest_prediction_index + 1})"
    )
    print(
        f"Lowest predicted price: ${first_ten_predictions[lowest_prediction_index]:,.2f}"
    )

    # Reuse the nearest-neighbor ordering for all k values in validation.
    max_k = 15
    validation_neighbors = nearest_neighbors_for_queries(
        features_train,
        features_valid,
        max_k,
    )
    validation_rss = {}
    print("\nValidation RSS by k")
    for k in range(1, max_k + 1):
        predictions = output_train[validation_neighbors[:, :k]].mean(axis=1)
        validation_rss[k] = residual_sum_of_squares(output_valid, predictions)
        print(f"  k={k:2d}: RSS={validation_rss[k]:.10g}")

    best_k = min(validation_rss, key=validation_rss.get)
    test_predictions = predict_output(
        best_k,
        features_train,
        output_train,
        features_test,
    )
    test_rss = residual_sum_of_squares(output_test, test_predictions)
    print(f"\nBest k from validation: {best_k}")
    print(f"Test RSS at best k: {test_rss:.10g}")


if __name__ == "__main__":
    main()
