"""Complete the Module 6 deep-feature image retrieval assignment.

Uses the deep_features column supplied with the course CSVs and scikit-learn
nearest neighbors. Place image_train_data.csv and image_test_data.csv beside
this script to run offline; otherwise, the public course CSVs are loaded.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


TRAIN_URL = "https://d396qusza40orc.cloudfront.net/phoenixassets/image_train_data.csv"
TEST_URL = "https://d396qusza40orc.cloudfront.net/phoenixassets/image_test_data.csv"
LOCAL_TRAIN = Path(__file__).with_name("image_train_data.csv")
LOCAL_TEST = Path(__file__).with_name("image_test_data.csv")
CATEGORIES = ["dog", "cat", "automobile", "bird"]


def load_image_data(path, url):
    """Load identifiers, labels, and precomputed deep features from a CSV."""
    source = path if path.exists() else url
    print(f"Loading image data from: {source}")
    return pd.read_csv(source, usecols=["id", "image", "label", "deep_features"])


def parse_feature_vector(value):
    """Convert a CSV string such as '[0.1 0.2 ...]' to a numeric vector."""
    vector = np.fromstring(value.strip().strip("[]"), sep=" ", dtype=np.float64)
    if vector.size != 4096:
        raise ValueError(
            f"Expected 4096 deep features per image, received {vector.size}."
        )
    return vector


def build_category_models(train_data, train_features):
    """Fit one Euclidean nearest-neighbor model for each training label."""
    models = {}
    category_rows = {}

    for category in CATEGORIES:
        row_indices = np.flatnonzero(train_data["label"].eq(category).to_numpy())
        if row_indices.size == 0:
            raise ValueError(f"No training images found for {category!r}.")

        model = NearestNeighbors(
            n_neighbors=5,
            metric="euclidean",
            algorithm="brute",
            n_jobs=-1,
        )
        model.fit(train_features[row_indices])
        models[category] = model
        category_rows[category] = row_indices

    return models, category_rows


def query_category(model, category_rows, train_data, query_features, k):
    """Query a category model and return distances plus matched training rows."""
    distances, local_indices = model.kneighbors(query_features, n_neighbors=k)
    training_rows = category_rows[local_indices]
    return distances, training_rows, train_data.iloc[training_rows.ravel()]


def main():
    train_data = load_image_data(LOCAL_TRAIN, TRAIN_URL)
    test_data = load_image_data(LOCAL_TEST, TEST_URL)
    train_features = np.vstack(train_data["deep_features"].map(parse_feature_vector))
    test_features = np.vstack(test_data["deep_features"].map(parse_feature_vector))

    print(f"\nTraining images: {len(train_data):,}")
    print(f"Test images: {len(test_data):,}")

    # 1. Find the least common category in the training data.
    category_counts = train_data["label"].value_counts()
    print("\n1. Training category counts")
    for category in CATEGORIES:
        print(f"{category}: {int(category_counts.get(category, 0))}")
    least_common = category_counts[category_counts == category_counts.min()].index
    print("Least common category: " + ", ".join(map(str, least_common)))

    # Train a separate nearest-neighbor index within each image category.
    models, category_rows = build_category_models(train_data, train_features)

    # 2. Find the closest cat and dog training examples to the first test image.
    first_test = test_features[:1]
    print(f"\nFirst test image: id={test_data.iloc[0]['id']}, "
          f"label={test_data.iloc[0]['label']}")
    for category in ["cat", "dog"]:
        distances, _, nearest_rows = query_category(
            models[category], category_rows[category], train_data, first_test, 1
        )
        nearest = nearest_rows.iloc[0]
        print(
            f"Nearest {category} image: training id={nearest['id']}, "
            f"distance={distances[0, 0]:.6f}, image={nearest['image']}"
        )

    # 3. Compare the mean distance to the five closest cat and dog images.
    print("\n3. Mean distance to five nearest category images")
    mean_distances = {}
    for category in ["cat", "dog"]:
        distances, _, _ = query_category(
            models[category], category_rows[category], train_data, first_test, 5
        )
        mean_distances[category] = float(distances.mean())
        print(f"Mean distance to {category}: {mean_distances[category]:.6f}")
    closest_category = min(mean_distances, key=mean_distances.get)
    print(f"First test image is closer on average to: {closest_category}")

    # 4. Classify each dog test image by the category of its nearest training
    #    neighbor. Also compute the optional cat sanity check from the prompt.
    def evaluate_one_vs_all(category):
        mask = test_data["label"].eq(category).to_numpy()
        query_features = test_features[mask]
        if query_features.shape[0] == 0:
            raise ValueError(f"No test images found for {category!r}.")

        distances_by_label = {}
        for candidate in CATEGORIES:
            distances, _, _ = query_category(
                models[candidate],
                category_rows[candidate],
                train_data,
                query_features,
                1,
            )
            distances_by_label[candidate] = distances[:, 0]

        own_distances = distances_by_label[category]
        other_distances = np.column_stack(
            [
                distances_by_label[candidate]
                for candidate in CATEGORIES
                if candidate != category
            ]
        )
        correct = own_distances < other_distances.min(axis=1)
        return int(correct.sum()), int(mask.sum())

    dog_correct, dog_total = evaluate_one_vs_all("dog")
    dog_accuracy = dog_correct / dog_total
    print("\n4. Dog 1-nearest-neighbor classification")
    print(f"Correct dog predictions: {dog_correct} of {dog_total}")
    print(f"Dog accuracy: {dog_accuracy:.6f} ({dog_accuracy:.2%})")

    cat_correct, cat_total = evaluate_one_vs_all("cat")
    print("\nCat sanity check")
    print(f"Correct cat predictions: {cat_correct} of {cat_total}")
    if cat_correct != 548:
        print("Note: the course notebook's reference count is 548.")


if __name__ == "__main__":
    main()
