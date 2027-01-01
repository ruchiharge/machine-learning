# Coursera - University of Washington Machine Learning

This repository contains coursework, notes, notebooks, and code from the
University of Washington machine learning course on Coursera. It is a
work in progress; this README will be maintained as more course material is
added.

## Repository contents

All six course modules are organized under [`part1/`](./part1/):

- [`module1/`](./part1/module1/) — introductory notebooks and example data
- [`module2/`](./part1/module2/) — regression notebooks, data, notes, and
  house-price assignment scripts
- [`module3/`](./part1/module3/) — sentiment-analysis notebook, data, and
  assignment script
- [`module4/`](./part1/module4/) — Wikipedia retrieval notebook, data, and
  assignment script
- [`module5/`](./part1/module5/) — song recommendation notebook, data, and
  assignment script
- [`module6/`](./part1/module6/) — image retrieval notebooks, data, and
  assignment script

[`part2/`](./part2/) is reserved for later course material.

## Running the assignment scripts

The scripts use pandas and scikit-learn where Turi Create is not available.
Install the common dependencies with:

```bash
python -m pip install numpy pandas matplotlib scikit-learn statsmodels
```

Run an assignment script from the repository root, for example:

```bash
python part1/module2/house_price_assignment.py
python part1/module3/sentiment_assignment.py
python part1/module4/wikipedia_retrieval_assignment.py
python part1/module5/song_recommendation_assignment.py
python part1/module6/image_retrieval_assignment.py
```

Where a course CSV is not present beside a script, it attempts to download the
public course dataset. The original Jupyter notebooks may require Turi Create.

## Status

Course materials and examples are being added incrementally. Contents and
instructions may change as the repository grows.
