"""Complete the required Module 5 song-data assignment questions.

Place song_data.csv beside this script to run offline. If it is not present,
the script reads the public course CSV.
"""

from pathlib import Path

import pandas as pd


DATA_URL = "https://d396qusza40orc.cloudfront.net/phoenixassets/song_data.csv"
LOCAL_DATA = Path(__file__).with_name("song_data.csv")
ARTISTS_TO_CHECK = [
    "Kanye West",
    "Foo Fighters",
    "Taylor Swift",
    "Lady GaGa",
]


def load_song_data():
    """Load the song listening data from a local CSV or the course URL."""
    source = LOCAL_DATA if LOCAL_DATA.exists() else DATA_URL
    print(f"Loading song data from: {source}")
    return pd.read_csv(source)



def main():
    song_data = load_song_data()
    print(f"Listening records: {len(song_data):,}")

    # 1. Count distinct listeners for each artist in the assignment.
    unique_users_by_artist = song_data.groupby("artist")["user_id"].nunique()
    print("\n1. Unique users by artist")
    for artist in ARTISTS_TO_CHECK:
        if artist not in unique_users_by_artist.index:
            raise ValueError(f"No listening records found for {artist!r}.")
        print(f"{artist}: {int(unique_users_by_artist.loc[artist]):,}")

    # 2. Aggregate listen counts for every artist, then sort to find the
    #    least and most popular artists.
    total_listens_by_artist = (
        song_data.groupby("artist")["listen_count"].sum().sort_values()
    )
    least_popular_artist = total_listens_by_artist.index[0]
    most_popular_artist = total_listens_by_artist.index[-1]

    print("\n2. Total listens by artist")
    print(
        f"Least popular: {least_popular_artist} "
        f"({int(total_listens_by_artist.iloc[0]):,} listens)"
    )
    print(
        f"Most popular: {most_popular_artist} "
        f"({int(total_listens_by_artist.iloc[-1]):,} listens)"
    )

    print(
        "\nThe personalized top-song recommendation exercise is optional "
        "and is not needed for these assignment questions."
    )


if __name__ == "__main__":
    main()
