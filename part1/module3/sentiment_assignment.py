"""Complete the Module 3 product-sentiment assignment.

This uses pandas and scikit-learn as alternatives to the notebook's Turi
Create workflow. Place amazon_baby.csv beside this script to run offline;
otherwise, the public course CSV is read directly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


DATA_URL = "https://d396qusza40orc.cloudfront.net/phoenixassets/amazon_baby.csv"
LOCAL_DATA = Path(__file__).with_name("amazon_baby.csv")
SELECTED_WORDS = [
    "awesome",
    "great",
    "fantastic",
    "amazing",
    "love",
    "horrible",
    "bad",
    "terrible",
    "awful",
    "wow",
    "hate",
]
PRODUCT_NAME = "Baby Trend Diaper Champ"


def load_products():
    """Load the Amazon reviews CSV from beside this script or the course URL."""
    source = LOCAL_DATA if LOCAL_DATA.exists() else DATA_URL
    print(f"Loading reviews from: {source}")
    return pd.read_csv(source)


def make_word_vectorizer(vocabulary=None):
    """Build a word-count vectorizer; a fixed vocabulary selects assignment words."""
    return CountVectorizer(
        lowercase=True,
        vocabulary=vocabulary,
    )


def main():
    products = load_products()
    products["review"] = products["review"].fillna("")

    # Count the selected words across all reviews, including three-star reviews.
    selected_vectorizer = make_word_vectorizer(SELECTED_WORDS)
    all_selected_counts = selected_vectorizer.fit_transform(products["review"])
    selected_word_totals = np.asarray(all_selected_counts.sum(axis=0)).ravel()
    word_totals = dict(zip(SELECTED_WORDS, selected_word_totals))
    most_used_word = max(word_totals, key=word_totals.get)
    least_used_word = min(word_totals, key=word_totals.get)

    print(f"Number of product reviews: {len(products):,}")
    print("\n1. Selected-word counts")
    for word in SELECTED_WORDS:
        print(f"{word:>10}: {word_totals[word]:,}")
    print(f"Most used selected word: {most_used_word}")
    print(f"Least used selected word: {least_used_word}")

    # Match the lecture notebook's label convention: drop three-star reviews;
    # ratings 4-5 are positive and ratings 1-2 are negative.
    products = products.loc[products["rating"] != 3].copy()
    products["sentiment"] = products["rating"] >= 4

    # Split once so both models use the same training and test reviews.
    train_indices, test_indices = train_test_split(
        np.arange(len(products)),
        test_size=0.2,
        random_state=0,
    )
    train_reviews = products["review"].iloc[train_indices]
    test_reviews = products["review"].iloc[test_indices]
    train_sentiment = products["sentiment"].iloc[train_indices]
    test_sentiment = products["sentiment"].iloc[test_indices]

    # 2. Train a logistic model using only the 11 selected words.
    selected_train = selected_vectorizer.transform(train_reviews)
    selected_test = selected_vectorizer.transform(test_reviews)
    selected_model = LogisticRegression(max_iter=1000)
    selected_model.fit(selected_train, train_sentiment)

    selected_coefficients = selected_model.coef_[0]
    selected_weights = {
        word: float(selected_coefficients[selected_vectorizer.vocabulary_[word]])
        for word in SELECTED_WORDS
    }
    most_positive_word = max(selected_weights, key=selected_weights.get)
    most_negative_word = min(selected_weights, key=selected_weights.get)

    print("\n2. Selected-word model coefficients")
    for word in SELECTED_WORDS:
        print(f"{word:>10}: {selected_weights[word]: .6f}")
    print(f"Most positive coefficient: {most_positive_word}")
    print(f"Most negative coefficient: {most_negative_word}")

    # 3. Train the all-word model and compare both models with a majority
    #    class baseline on the same held-out test reviews.
    all_words_vectorizer = make_word_vectorizer()
    all_words_train = all_words_vectorizer.fit_transform(train_reviews)
    all_words_test = all_words_vectorizer.transform(test_reviews)
    all_words_model = LogisticRegression(max_iter=1000)
    all_words_model.fit(all_words_train, train_sentiment)

    selected_accuracy = accuracy_score(
        test_sentiment, selected_model.predict(selected_test)
    )
    all_words_accuracy = accuracy_score(
        test_sentiment, all_words_model.predict(all_words_test)
    )
    majority_class = train_sentiment.mode().iloc[0]
    majority_predictions = np.full(len(test_sentiment), majority_class)
    majority_accuracy = accuracy_score(test_sentiment, majority_predictions)

    print("\n3. Test accuracy")
    print(f"Selected-word model: {selected_accuracy:.6f}")
    print(f"All-word model:      {all_words_accuracy:.6f}")
    print(f"Majority baseline:   {majority_accuracy:.6f}")

    # 4. Find the Diaper Champ review with the highest all-word probability,
    #    then score that same review with the selected-word model.
    diaper_reviews = products.loc[products["name"] == PRODUCT_NAME].copy()
    if diaper_reviews.empty:
        raise ValueError(f"No reviews found for {PRODUCT_NAME!r}.")

    diaper_all_words = all_words_vectorizer.transform(diaper_reviews["review"])
    positive_column = list(all_words_model.classes_).index(True)
    diaper_probabilities = all_words_model.predict_proba(diaper_all_words)[
        :, positive_column
    ]
    most_positive_position = int(np.argmax(diaper_probabilities))
    most_positive_review = diaper_reviews.iloc[most_positive_position]["review"]
    all_words_probability = float(diaper_probabilities[most_positive_position])

    selected_review_vector = selected_vectorizer.transform([most_positive_review])
    selected_positive_column = list(selected_model.classes_).index(True)
    selected_probability = float(
        selected_model.predict_proba(selected_review_vector)[0][
            selected_positive_column
        ]
    )
    review_word_counts = selected_review_vector.toarray()[0]
    review_selected_counts = dict(zip(SELECTED_WORDS, review_word_counts))

    print(f"\n4. Most positive {PRODUCT_NAME} review")
    print(f"All-word model positive probability: {all_words_probability:.6f}")
    print(f"Selected-word model positive probability: {selected_probability:.6f}")
    print("Selected-word counts in that review:")
    for word in SELECTED_WORDS:
        if review_selected_counts[word]:
            print(f"  {word}: {review_selected_counts[word]}")

    # Show influential words the all-word model used that are outside the
    # selected list, without printing the full customer review text.
    review_vector = diaper_all_words[most_positive_position]
    coefficients = all_words_model.coef_[0]
    feature_names = all_words_vectorizer.get_feature_names_out()
    contributions = []
    for feature_index, count in zip(review_vector.indices, review_vector.data):
        word = feature_names[feature_index]
        contribution = float(coefficients[feature_index] * count)
        if word not in SELECTED_WORDS and contribution > 0:
            contributions.append((word, contribution))
    contributions.sort(key=lambda item: item[1], reverse=True)

    print("Strong positive all-word features outside selected_words:")
    for word, contribution in contributions[:10]:
        print(f"  {word}: {contribution:.4f}")

    print(
        "\nNote: this uses scikit-learn's 80/20 split with random_state=0. "
        "Turi Create's random_split and text tokenizer can produce slightly "
        "different metrics."
    )


if __name__ == "__main__":
    main()
