# Application of Machine Learning Algorithms in Prediction of Hotel Booking Cancellations

Predicts whether a hotel booking will be canceled. The main model is a tuned Random Forest, and a separate script compares five algorithms on the same bookings: Random Forest, k-Nearest Neighbors, Naive Bayes, SVM and Decision Tree.

## Setup

```
pip install -r requirements.txt
```

`compare.py` needs scikit-learn 1.7 or newer.

Download the Kaggle Hotel Reservations dataset and save it as `data/Hotel Reservations.csv`. It is not included here.

## Usage

Train the model and print the test results:

```
python train.py
```

Show the features the model relies on most:

```
python analyze.py
```

Compare the five algorithms:

```
python compare.py
```

Search for better Random Forest settings:

```
python tune.py
```

Add a cancellation probability to each booking in a CSV:

```
python predict.py bookings.csv scored.csv
```

`analyze.py` and `predict.py` need the model saved by `train.py`.

## How it is evaluated

- About 25,000 bookings are used for training and the rest for testing.
- Identical bookings always stay on the same side of the split, so the model is not tested on bookings it has already seen.
- Tuning uses 5-fold cross-validation on the training bookings only.
- The comparison uses scikit-learn's default settings for every algorithm. Naive Bayes gets its features as yes/no columns.

## Files

| File | Purpose |
|---|---|
| `dataset.py` | Loads and checks the bookings |
| `model.py` | Encoding and Random Forest pipeline |
| `train.py` | Trains and evaluates the main model |
| `tune.py` | Searches Random Forest settings |
| `compare.py` | Compares five algorithms |
| `analyze.py` | Lists the most important features |
| `predict.py` | Scores new bookings |
