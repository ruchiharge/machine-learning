"""Complete the Module 2 King County house-price assignment.

Uses pandas and scikit-learn as an alternative to the notebook's Turi Create
workflow. Place home_data.csv beside this script to run without downloading it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_URL = "https://d396qusza40orc.cloudfront.net/phoenixassets/home_data.csv"
LOCAL_DATA = Path(__file__).with_name("home_data.csv")

MY_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "zipcode",
]

ADVANCED_FEATURES = MY_FEATURES + [
    "condition",
    "grade",
    "waterfront",
    "view",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
]


def load_sales_data():
    """Load the local course CSV, or read it from the course's public URL."""
    source = LOCAL_DATA if LOCAL_DATA.exists() else DATA_URL
    print(f"Loading sales data from: {source}")
    # ZIP codes are categories, not continuous numeric measurements.
    return pd.read_csv(source, dtype={"zipcode": "string"})


def train_and_measure_rmse(features, train_data, test_data):
    """Train a linear model and return its RMSE on the shared test set."""
    # Encode zipcode as a category and pass the numeric features through.
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "zipcode",
                OneHotEncoder(handle_unknown="ignore"),
                ["zipcode"],
            )
        ],
        remainder="passthrough",
    )
    model = make_pipeline(preprocessing, LinearRegression())
    model.fit(train_data[features], train_data["price"])
    predictions = model.predict(test_data[features])
    rmse = np.sqrt(mean_squared_error(test_data["price"], predictions))
    return float(rmse)


def main():
    sales = load_sales_data()
    print(f"Number of houses: {len(sales):,}")

    # 1. Find the ZIP code with the highest average sale price, then report
    #    the average sale price for houses in that ZIP code.
    average_price_by_zip = sales.groupby("zipcode")["price"].mean()
    highest_price_zip = average_price_by_zip.idxmax()
    highest_zip_average = average_price_by_zip.loc[highest_price_zip]
    print("\n1. Highest-average-price ZIP code")
    print(f"ZIP code: {highest_price_zip}")
    print(f"Average sale price: ${highest_zip_average:,.2f}")

    # 2. Count homes with more than 2,000 and no more than 4,000 sqft.
    in_size_range = sales["sqft_living"].gt(2000) & sales["sqft_living"].le(4000)
    matching_houses = int(in_size_range.sum())
    size_fraction = matching_houses / len(sales)
    print("\n2. Homes with 2,000 < sqft_living <= 4,000")
    print(f"Matching houses: {matching_houses:,} of {len(sales):,}")
    print(f"Fraction: {size_fraction:.8f} ({size_fraction:.2%})")

    # 3. Split the original, unfiltered sales data once and use the same
    #    training and test rows for both feature sets.
    train_data, test_data = train_test_split(
        sales,
        test_size=0.2,
        random_state=0,
    )
    print("\n3. Linear regression model comparison")
    print(f"Training houses: {len(train_data):,}")
    print(f"Test houses: {len(test_data):,}")

    my_features_rmse = train_and_measure_rmse(
        MY_FEATURES, train_data, test_data
    )
    advanced_features_rmse = train_and_measure_rmse(
        ADVANCED_FEATURES, train_data, test_data
    )
    rmse_reduction = my_features_rmse - advanced_features_rmse

    print(f"my_features RMSE: ${my_features_rmse:,.2f}")
    print(f"advanced_features RMSE: ${advanced_features_rmse:,.2f}")
    print(
        "RMSE reduction (my_features - advanced_features): "
        f"${rmse_reduction:,.2f}"
    )

    print(
        "\nNote: this uses scikit-learn's 80/20 split with random_state=0. "
        "The exact RMSE can differ from Turi Create's random_split."
    )


if __name__ == "__main__":
    main()
