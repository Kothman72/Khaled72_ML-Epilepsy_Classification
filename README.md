# Epilepsy type classification: an end-to-end ML pipeline

A learning project that takes a tabular clinical dataset from Kaggle, builds a
leakage-safe scikit-learn pipeline, saves it for reuse, and serves it through a
small Streamlit app.

> **Research and education only.** This is not a clinically validated medical
> device and must not be used for diagnosis or treatment. See
> [Limitations](#limitations).

## What it does

Given 33 patient features (age, seizure characteristics, triggers, medical
history, MRI/CT result, and so on), the model predicts one of five classes:
`Focal Epilepsy`, `Generalized Epilepsy`, `Structural Epilepsy`,
`Unknown Epilepsy` and `No_Epilepsy`.

| Part | File |
| --- | --- |
| Training notebook (data audit, model comparison, saving) | [khaled72-ml-epilepsy-classification.ipynb](khaled72-ml-epilepsy-classification.ipynb) |
| Saved pipeline and its metadata | [model/](model) |
| Streamlit web app | [app.py](app.py) |
| Step-by-step learning guide | [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) |

## Results (exploratory holdout)

The final model is a gradient-boosted tree classifier
(`HistGradientBoostingClassifier`) inside one pipeline with its preprocessing.
On a 4,000-row holdout:

| Metric | Value |
| --- | --- |
| Accuracy | 0.915 |
| Macro precision | 0.855 |
| Macro recall | 0.904 |
| Macro F1 | 0.869 |

Three classes are predicted well; `Unknown Epilepsy` is hard (precision about
0.45, recall about 0.79). Cross-validated macro F1 is 0.869 against 0.906 on the
training folds, a gap of 0.037. The holdout was inspected during development, so
these numbers are exploratory, not a final independent test. The
[guide](docs/PROJECT_GUIDE.md) explains how to read them.

## Quick start (Windows PowerShell)

Requires Python 3.13. Run these from the project folder.

```powershell
# 1. Create one virtual environment and install the pinned packages
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 2. Download the dataset (CC0) into data\
New-Item -ItemType Directory data -Force | Out-Null
curl.exe -L --fail -o data\epilepsy.zip "https://www.kaggle.com/api/v1/datasets/download/rahulkumarcodefiles/epilepsy-dataset?dataset_version_number=1"
Expand-Archive data\epilepsy.zip -DestinationPath data -Force

# 3. Launch the app (a trained pipeline is already included in model\)
.\.venv\Scripts\streamlit.exe run app.py
```

To retrain, open the notebook in VS Code, select the `.venv` kernel, and run all
cells. Retraining overwrites the files in `model\`. `requirements.txt` holds the
packages the app needs (also used by Streamlit Community Cloud);
`requirements-dev.txt` adds the notebook tools.

The dataset is
[Epilepsy Dataset, version 1](https://www.kaggle.com/datasets/rahulkumarcodefiles/epilepsy-dataset)
by Rahulkumar_CodeFiles on Kaggle, listed as CC0. It is not stored in this
repository. Expected files in `data\`:

* `For_Training_EEG_Free_FEATURE_Epilepsy_Dataset.csv.csv`
* `For_Testing_EEG_FREE_FEATURE_Epilepsy_Dataset.csv.csv`

## Deploy on Streamlit Community Cloud

Use the default **Python 3.12** (3.11-3.13 also work) in the app's
"Advanced settings" and set the main file to `app.py`. Streamlit 1.68 needs
Python 3.11 or newer, so a 3.10 app fails with "Error running app". The Python
version can only be changed by deleting the app and deploying it again.

## Using the saved pipeline in Python

```python
import joblib
import pandas as pd

pipeline = joblib.load("model/epilepsy_pipeline.joblib")
rows = pd.read_csv("data/For_Training_EEG_Free_FEATURE_Epilepsy_Dataset.csv.csv")
features = rows.drop(columns=["Target/Epilepsy Type"]).iloc[:5]
print(pipeline.predict(features))
```

The pipeline expects a DataFrame with the original 33 column names (listed in
`model/metadata.json`) and returns the original string labels. Missing values
are imputed and unseen categories are ignored. This example only shows the input
format; those rows may have been used for training. Load only joblib files you
trust, because loading one can execute code, and use the pinned package
versions.

## Project layout

```text
.
|-- app.py                                      Streamlit app
|-- khaled72-ml-epilepsy-classification.ipynb   Training notebook
|-- model/                                      epilepsy_pipeline.joblib, metadata.json
|-- docs/PROJECT_GUIDE.md                       Educational walkthrough
|-- requirements.txt                            App dependencies (pinned)
|-- requirements-dev.txt                        Adds notebook tools
`-- data/                                       Downloaded CSVs (git-ignored)
```

## Limitations

* **Not clinical.** Data provenance is not established, and some predictors may
  only be known after diagnosis or treatment.
* **Test file overlap.** All 4,500 rows of Kaggle's supplied test file also
  appear in its training file, so that file cannot measure generalization. The
  notebook audits it and uses a fresh holdout from the training CSV instead.
* **Row-level split.** The data has no patient identifiers, so patient overlap
  between train and holdout cannot be ruled out. Real performance on new
  patients, hospitals or time periods is unknown.
* **Data quality.** The training data includes at least one negative weight.
* **Rare class.** `Unknown Epilepsy` is only about 4% of the data and is poorly
  predicted.

## License and attribution

The dataset is CC0 on Kaggle. No license has been chosen for this code yet;
until one is added, all rights are reserved by the author.
