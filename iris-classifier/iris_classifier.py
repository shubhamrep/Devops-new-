"""Iris flower classifier: a first machine-learning project.

Trains a model on the iris dataset that ships with scikit-learn, checks how
well it works on flowers it has not seen, then predicts the species of one
flower.

Usage:
    python iris_classifier.py
    python iris_classifier.py 6.3 2.9 5.6 1.8
"""

import math
import sys

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MEASUREMENT_NAMES = ["sepal length", "sepal width", "petal length", "petal width"]
DEFAULT_FLOWER = [5.1, 3.5, 1.4, 0.2]


def read_flower(arguments):
    """Return four measurements (in cm) from the command line, or the default flower."""
    if not arguments:
        return DEFAULT_FLOWER

    if len(arguments) != 4:
        raise SystemExit(
            "Give exactly 4 numbers in cm: " + ", ".join(MEASUREMENT_NAMES) + "."
        )

    try:
        flower = [float(value) for value in arguments]
    except ValueError:
        raise SystemExit("All 4 measurements must be numbers, for example: 5.1 3.5 1.4 0.2")

    if not all(math.isfinite(value) and value > 0 for value in flower):
        raise SystemExit("All 4 measurements must be greater than 0.")

    return flower


def main():
    flower = read_flower(sys.argv[1:])

    # Step 1: load the data. Each flower has 4 measurements (the features)
    # and a known species (the label).
    iris = load_iris()
    species = iris.target_names
    print(f"Loaded {len(iris.data)} flowers of {len(species)} species: {', '.join(species)}")

    # Step 2: keep 20% of the flowers aside. The model never sees them while
    # learning, so they show how it performs on new flowers.
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target,
    )
    print(f"Training on {len(X_train)} flowers, testing on {len(X_test)}")

    # Step 3: train. The pipeline puts the measurements on the same scale,
    # then learns which measurements point to which species.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    # Step 4: evaluate on the flowers that were kept aside.
    predictions = model.predict(X_test)
    print(f"\nTest accuracy: {model.score(X_test, y_test):.1%}")

    print("\nConfusion matrix (rows = actual species, columns = predicted species):")
    print(" " * 12 + "".join(f"{name:>12}" for name in species))
    for name, row in zip(species, confusion_matrix(y_test, predictions)):
        print(f"{name:<12}" + "".join(f"{count:>12}" for count in row))

    # Step 5: predict the species of one flower.
    probabilities = model.predict_proba([flower])[0]
    best = probabilities.argmax()

    print("\nFlower to classify:")
    for name, value in zip(MEASUREMENT_NAMES, flower):
        print(f"  {name:<13}{value} cm")

    print(f"\nPredicted species: {species[best]}")
    print("Confidence per species:")
    for name, probability in zip(species, probabilities):
        print(f"  {name:<12}{probability:>6.1%}")


if __name__ == "__main__":
    main()
