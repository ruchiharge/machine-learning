"""Complete the Module 4 Wikipedia article retrieval assignment.

Uses pandas and scikit-learn as alternatives to the notebook's Turi Create
workflow. Place people_wiki.csv beside this script to run offline; otherwise,
the public course CSV is read directly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_distances
from sklearn.neighbors import NearestNeighbors


DATA_URL = "https://d396qusza40orc.cloudfront.net/phoenixassets/people_wiki.csv"
LOCAL_DATA = Path(__file__).with_name("people_wiki.csv")
TARGET_PEOPLE = ["Elton John", "Victoria Beckham", "Paul McCartney"]


def load_people():
    """Load Wikipedia articles from a local CSV or the course's public URL."""
    source = LOCAL_DATA if LOCAL_DATA.exists() else DATA_URL
    print(f"Loading Wikipedia articles from: {source}")
    people = pd.read_csv(source)
    people["text"] = people["text"].fillna("")
    return people.reset_index(drop=True)


def article_index(people, name):
    """Return the row index for a person's article, or raise a clear error."""
    matches = people.index[people["name"].eq(name)]
    if matches.empty:
        raise ValueError(f"No article found for {name!r}.")
    return int(matches[0])


def top_terms(matrix, row_index, feature_names, count=3):
    """Return the highest-weight terms in one sparse document vector."""
    row = matrix.getrow(row_index)
    ranked = sorted(
        zip(row.indices, row.data),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        (str(feature_names[index]), float(weight))
        for index, weight in ranked[:count]
    ]


def nearest_other_article(model, matrix, people, name, query_count=10):
    """Find the nearest article whose title differs from the query title."""
    query_index = article_index(people, name)
    distances, indices = model.kneighbors(
        matrix[query_index],
        n_neighbors=min(query_count, len(people)),
    )

    for distance, neighbor_index in zip(distances[0], indices[0]):
        neighbor_name = people.iloc[int(neighbor_index)]["name"]
        if int(neighbor_index) != query_index and neighbor_name != name:
            return str(neighbor_name), float(distance)

    raise ValueError(f"No other article was found for {name!r}.")


def main():
    people = load_people()
    print(f"Number of articles: {len(people):,}")

    # Represent each article with word counts, then apply unsmoothed IDF:
    # tf-idf = term count * log(number of documents / document frequency).
    count_vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    word_counts = count_vectorizer.fit_transform(people["text"])
    document_frequency = np.asarray((word_counts > 0).sum(axis=0)).ravel()
    inverse_document_frequency = np.log(
        word_counts.shape[0] / document_frequency
    )
    tfidf = word_counts.multiply(inverse_document_frequency).tocsr()
    feature_names = count_vectorizer.get_feature_names_out()

    elton_index = article_index(people, "Elton John")

    # 1. Compare the most frequent Elton John terms with his highest TF-IDF
    #    terms. TF-IDF gives more weight to terms that are rarer in the corpus.
    print("\n1. Elton John: top three terms")
    print("Word counts:")
    for word, value in top_terms(word_counts, elton_index, feature_names):
        print(f"  {word}: {value:g}")
    print("TF-IDF:")
    for word, value in top_terms(tfidf, elton_index, feature_names):
        print(f"  {word}: {value:.6f}")

    # 2. Compare Elton John's TF-IDF vector with two other singer articles.
    print("\n2. Cosine distances from Elton John (TF-IDF)")
    singer_distances = {}
    for name in TARGET_PEOPLE[1:]:
        other_index = article_index(people, name)
        distance = float(
            cosine_distances(tfidf[elton_index], tfidf[other_index])[0, 0]
        )
        singer_distances[name] = distance
        print(f"  Elton John to {name}: {distance:.6f}")
    closest_singer = min(singer_distances, key=singer_distances.get)
    print(f"Closer to Elton John: {closest_singer}")

    # 3. Build cosine-distance nearest-neighbor models using both
    #    representations and retrieve the nearest different article.
    count_model = NearestNeighbors(metric="cosine", algorithm="brute")
    count_model.fit(word_counts)
    tfidf_model = NearestNeighbors(metric="cosine", algorithm="brute")
    tfidf_model.fit(tfidf)

    print("\n3. Nearest different article by feature representation")
    for name in TARGET_PEOPLE[:2]:
        count_neighbor, count_distance = nearest_other_article(
            count_model, word_counts, people, name
        )
        tfidf_neighbor, tfidf_distance = nearest_other_article(
            tfidf_model, tfidf, people, name
        )
        print(f"  {name} (word counts): {count_neighbor} "
              f"(cosine distance {count_distance:.6f})")
        print(f"  {name} (TF-IDF):      {tfidf_neighbor} "
              f"(cosine distance {tfidf_distance:.6f})")

    print(
        "\nNote: smaller cosine distance means more similar. The TF-IDF "
        "weighting and tokenization may differ slightly from Turi Create."
    )


if __name__ == "__main__":
    main()
