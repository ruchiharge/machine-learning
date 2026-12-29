# Coursera - University of Washington Machine Learning

This repository contains coursework, notes, notebooks, and code from the
University of Washington machine learning course on Coursera. It is a
work in progress; this README will be maintained as more course material is
added.

## Repository contents

### Module 1

- `peopleexample.ipynb` and `test.ipynb` — Jupyter notebooks
- `people-example.csv` — example data used with the notebooks

### Module 2

- `house_prices.py` — linear regression examples using scikit-learn and
  statsmodels, a manual linear model, and a quadratic polynomial fit
- `notes.txt` — notes on regression, residual error, model complexity, and
  train/test evaluation
- `regression-intro-annotated.pdf` — annotated regression lecture material

## Running the house price examples

Install the Python packages used by the script:

```bash
python -m pip install numpy matplotlib scikit-learn statsmodels
```

Then run it from the repository root:

```bash
python module2/house_prices.py
```

The script prints regression results and opens plots. Its house-price values
are example data and can be replaced with course or other data as needed.

## Status

Course materials and examples are being added incrementally. Contents and
instructions may change as the repository grows.
