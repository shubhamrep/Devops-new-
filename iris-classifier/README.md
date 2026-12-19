# Iris flower classifier

A first machine-learning project. It trains a model to recognise three species
of iris flower from four measurements, checks how accurate the model is, and
predicts the species of a flower you describe.

The data is the iris dataset that ships with scikit-learn, so nothing is
downloaded.

## Setup

You need Python 3. Run these commands in PowerShell from this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first command creates a private Python environment in `.venv`. The second
installs scikit-learn into it.

## Run

```powershell
.\.venv\Scripts\python.exe iris_classifier.py
```

Expected output:

```text
Loaded 150 flowers of 3 species: setosa, versicolor, virginica
Training on 120 flowers, testing on 30

Test accuracy: 93.3%

Confusion matrix (rows = actual species, columns = predicted species):
                  setosa  versicolor   virginica
setosa                10           0           0
versicolor             0           9           1
virginica              0           1           9

Flower to classify:
  sepal length 5.1 cm
  sepal width  3.5 cm
  petal length 1.4 cm
  petal width  0.2 cm

Predicted species: setosa
Confidence per species:
  setosa       98.1%
  versicolor    1.9%
  virginica     0.0%
```

To classify your own flower, give four measurements in centimetres, in this
order: sepal length, sepal width, petal length, petal width.

```powershell
.\.venv\Scripts\python.exe iris_classifier.py 6.3 2.9 5.6 1.8
```

## How it works

| Step | What happens | Why |
|---|---|---|
| 1. Load | Reads 150 flowers, each with 4 measurements and a known species. | The model learns from examples with known answers. |
| 2. Split | Keeps 30 flowers aside and trains on the other 120. | Testing on unseen flowers shows how the model handles new data. |
| 3. Train | Scales the measurements, then fits a logistic regression model. | The model learns which measurements point to which species. |
| 4. Evaluate | Predicts the 30 held-back flowers and compares with the true species. | Accuracy and the confusion matrix show where the model is right and wrong. |
| 5. Predict | Predicts the species of one flower and shows its confidence. | This is how a trained model is used. |

In the confusion matrix, the diagonal holds the correct predictions. The two
mistakes are between versicolor and virginica, whose measurements overlap.

## Things to try

1. Run it with different measurements and watch the confidence change.
2. Change `test_size=0.2` to `0.5` in `iris_classifier.py` and see how the
   accuracy changes when the model trains on fewer flowers.
3. Change `random_state=42` to another number to get a different split.

The iris dataset is small and made for teaching. A high score here does not
mean the model would work on flowers measured elsewhere.
