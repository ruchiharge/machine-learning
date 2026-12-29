import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from numpy.polynomial.polynomial import Polynomial
from sklearn.linear_model import LinearRegression


# Example data: house sizes in square feet and sale prices in dollars.
# Replace these values with the data from the lecture when available.
sizes = np.array([1000, 1500, 2000, 2500, 3000])
prices = np.array([200000, 250000, 280000, 310000, 360000])


def main():
    # scikit-learn expects the feature matrix to have shape (samples, features).
    features = sizes.reshape(-1, 1)
    sklearn_model = LinearRegression()
    sklearn_model.fit(features, prices)

    print("scikit-learn")
    print("Intercept (beta_0):", sklearn_model.intercept_)
    print("Slope (beta_1):", sklearn_model.coef_[0])

    # Predict the price for a house of 1,800 square feet.
    new_size = np.array([[1800]])
    sklearn_prediction = sklearn_model.predict(new_size)[0]
    print("Predicted price for 1800 sqft:", sklearn_prediction)

    # Apply manually supplied intercept and slope to the example sizes.
    manual_square_footage = [1000, 1500, 2000, 2500, 3000]
    w0 = 50000
    w1 = 100
    manual_predictions = [
        w0 + w1 * sqft for sqft in manual_square_footage
    ]
    print("\nManual linear-model predictions:", manual_predictions)

    # Plot the observed data and the fitted scikit-learn regression line.
    plt.scatter(sizes, prices, color="blue", label="Data")
    size_line = np.linspace(sizes.min(), sizes.max(), 100).reshape(-1, 1)
    price_line = sklearn_model.predict(size_line)
    plt.plot(size_line, price_line, color="red", label="Fitted line")
    plt.xlabel("Size (sqft)")
    plt.ylabel("Price ($)")
    plt.title("House Prices: Linear Regression")
    plt.legend()
    plt.tight_layout()

    # statsmodels requires an explicit constant column for the intercept.
    statsmodels_features = sm.add_constant(sizes)
    statsmodels_model = sm.OLS(prices, statsmodels_features)
    results = statsmodels_model.fit()

    print("\nstatsmodels")
    print(results.summary())

    # Supply both the constant and size for the statsmodels prediction.
    statsmodels_prediction = results.predict(np.array([[1, 1800]]))[0]
    print("Predicted price for 1800 sqft:", statsmodels_prediction)

    # Fit a separate quadratic model to example data with y = x^2.
    quadratic_x = np.array([1, 2, 3, 4, 5])
    quadratic_y = np.array([1, 4, 9, 16, 25])
    quadratic_model = Polynomial.fit(quadratic_x, quadratic_y, 2)

    # Evaluate the fitted curve for plotting and on the original data for RSS.
    quadratic_x_fit = np.linspace(quadratic_x.min(), quadratic_x.max(), 100)
    quadratic_y_fit = quadratic_model(quadratic_x_fit)
    quadratic_predictions = quadratic_model(quadratic_x)
    residual_sum_squares = np.sum((quadratic_y - quadratic_predictions) ** 2)
    print("\nQuadratic residual sum of squares:", residual_sum_squares)

    plt.figure()
    plt.scatter(quadratic_x, quadratic_y, label="Quadratic data")
    plt.plot(quadratic_x_fit, quadratic_y_fit, label="Quadratic fit")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Quadratic Polynomial Fit")
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()