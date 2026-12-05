# Project guide: how this epilepsy classifier works

This guide walks through the project in the order you would build it, and
explains *why* each step is done. It assumes basic Python and pandas, and no
prior machine-learning experience. Terms in **bold** are explained where they
first appear.

> This is a learning project. The model must not be used for medical decisions.

## 1. The problem

**Classification** means predicting a category from input features. Here the
input is a table of 33 columns describing a patient, and the output is one of
five labels: `Focal Epilepsy`, `Generalized Epilepsy`, `Structural Epilepsy`,
`Unknown Epilepsy` or `No_Epilepsy`. Because there are more than two labels,
this is **multi-class** classification.

Despite the file names, this dataset contains no EEG signals. Its columns are
numbers (age, weight, height, seizure frequency and duration) and Yes/No-style
answers (aura before seizure, family history, MRI result, and so on).

## 2. Look at the data before modeling

The notebook first checks the data. Findings that shaped later decisions:

* 20,000 labeled rows, no missing values, no duplicate rows.
* **Class imbalance**: `Focal` and `No_Epilepsy` are about 30% each, but
  `Unknown Epilepsy` is only about 4%. A model can look accurate while
  ignoring the rare class.
* **Data leakage in the supplied test file.** Kaggle ships a "testing" CSV, but
  all 4,500 of its rows also appear in the training CSV. Testing on it would
  measure memory, not learning, so the notebook does not evaluate on it.

> **Data leakage** is any way information from the evaluation data reaches
> training. It makes scores look better than reality. Checking for it is one of
> the most valuable habits in ML.

## 3. Hold out data you never tune on

The notebook splits the training CSV into 80% for building the model (16,000
rows) and 20% **holdout** (4,000 rows). The split is **stratified**, meaning each
class keeps the same share in both parts, which matters for the rare class.

Everything about choosing the model uses only the 80%. The holdout is for
reporting at the end. In this project the holdout was looked at during
development, so its scores are labeled *exploratory*, not a final test.

## 4. One pipeline for everything

Models need numbers, and real data has gaps and text. The notebook builds a
single scikit-learn **Pipeline** so preprocessing and model travel together:

| Column type | Steps |
| --- | --- |
| Numeric | fill missing values with the median, then standardize (zero mean, unit spread) |
| Categorical (text) | fill missing values with `"missing"`, then **one-hot encode** (each category becomes its own 0/1 column; unseen categories become all zeros) |
| Final step | the classifier |

Why a pipeline? Preprocessing must be **learned only from training data**. For
example, the median is computed on the training rows and then reused on new
rows. Putting it in the pipeline guarantees that, including inside
cross-validation, and means the saved file works on raw input at prediction
time.

## 5. Choosing a model without peeking

The notebook compares three kinds of model:

1. **Majority-class baseline.** Always predicts the most common class. It scores
   about 31% accuracy and a macro F1 of 0.09. Any real model must beat it.
2. **Logistic regression.** A simple, fast linear model.
3. **Histogram gradient boosting.** An ensemble of many small decision trees,
   each correcting the previous ones. It handles mixed feature effects well.

Each candidate (and a few settings of each) is scored with **3-fold stratified
cross-validation**: the 16,000 rows are split into three parts; the model trains
on two parts and is scored on the third, rotating three times. Averages from
this are far more reliable than a single split.

## 6. Metrics: more than accuracy

For one class, using "predicted Focal" as the example:

* **Precision**: of the rows predicted Focal, how many really are Focal?
* **Recall**: of the rows that really are Focal, how many did we find?
* **F1**: a single number that balances precision and recall.
* **Macro** average: compute the metric for each class and average, giving the
  rare class the same weight as the common ones. **Accuracy** counts every row
  equally, so it can hide failure on a small class.

Models are therefore selected by **macro F1**, while accuracy, macro precision
and macro recall are reported too.

## 7. Overfitting and underfitting

* **Underfitting**: the model is too simple to learn the pattern. Both training
  and validation scores are low.
* **Overfitting**: the model memorizes training rows. Training scores are high
  but validation scores are much lower.

The notebook measures this directly as the **gap** between training and
cross-validation macro F1. The first, more flexible boosted trees reached 0.95
on training folds but only 0.86 in validation (gap 0.087), a warning sign. The
notebook then:

1. added regularization (fewer, shallower trees, larger leaves, an L2 penalty),
2. added a rule that only models with a gap of at most 0.05 may be selected,
3. tried class weighting so the rare class counts more.

The selected model has a gap of 0.037 (0.906 train vs 0.869 validation). It is
better balanced, but no rule of thumb proves a model is free of overfitting;
this is a check, not a guarantee.

Underfitting is not the issue here: the baseline scores 0.09 while the chosen
model scores 0.87 in validation, so the model is learning real structure.

## 8. Reading the final results

On the 4,000-row holdout: accuracy 0.915, macro precision 0.855, macro recall
0.904, macro F1 0.869.

The per-class view is more honest:

| Class | Precision | Recall |
| --- | --- | --- |
| Focal | 0.98 | 0.86 |
| Generalized | 0.85 | 0.86 |
| No_Epilepsy | 1.00 | 1.00 |
| Structural | 1.00 | 1.00 |
| Unknown | 0.45 | 0.79 |

`Unknown Epilepsy` is the weak spot: the model finds most true cases (recall
0.79) but many of its "Unknown" predictions are wrong (precision 0.45). Class
weighting likely contributed to this trade-off of precision for recall. Which
trade-off is right
depends on the cost of each kind of mistake, which is a domain decision, not
only a technical one.

The confusion matrix in the notebook shows which classes get mixed up. Most
errors are between Focal, Generalized and Unknown.

## 9. Saving and serving

The fitted pipeline is saved with `joblib` to
`model/epilepsy_pipeline.joblib`. `model/metadata.json` records the input column
names and types, class names, scores, selected settings, a hash of the training
file, and library versions.

The notebook reloads the file and checks that it gives identical predictions,
and that missing values and an unseen category are accepted.

[app.py](../app.py) is a small Streamlit app. It loads the pipeline once, builds
a form from the saved schema (choices come from the fitted encoder, so the form
cannot offer values the model never saw), and shows the predicted class,
confidence and class probabilities.

Practical deployment notes:

* A saved model is tied to library versions; keep the pins in
  `requirements.txt`.
* Only load joblib files you trust: they can run code when loaded.
* Model "confidence" is a score from the model, not a calibrated clinical risk.

## 10. What this project cannot tell you

* **No patient identifiers.** If the same patient appears in both training and
  holdout rows, scores are optimistic. Real validation needs patient-level
  splits and data from other hospitals and time periods.
* **Possible label shortcuts.** Some columns (for example the MRI result or
  "structural abnormality detected") may be closely tied to the diagnosis
  itself, and may not be known when a prediction would be needed.
* **Unclear provenance.** It is not documented how the data were collected,
  and the data includes odd values (such as a negative weight). It may be
  synthetic or heavily processed.
* **Clinical use** would need independent validation and regulatory review.

## 11. Exercises

1. Remove `Structural Brain Abnormality Detected` and `MRI/CT Scan Result` from the
   inputs and see how much each metric drops. What does that say about leakage?
2. Add a fourth candidate model (for example a random forest) to the notebook's
   grid and compare its train/validation gap.
3. Change the selection rule from macro F1 to recall on `Unknown Epilepsy`. How
   do the other classes change?
4. Plot a calibration curve for the final model. Are its probabilities
   trustworthy?
5. Write a test that loads the saved pipeline and checks it rejects an input
   with a missing column.

## 12. Glossary

* **Pipeline**: ordered steps (preprocess, then model) fitted together.
* **Cross-validation**: repeated train/validate rotations to estimate
  performance.
* **Holdout**: data kept aside from model selection for final reporting.
* **Stratified**: preserving class proportions when splitting.
* **One-hot encoding**: turning a category into one 0/1 column per value.
* **Regularization**: a constraint that discourages overly complex models.
* **Macro average**: an unweighted mean of a metric across classes.
* **Class weighting**: making mistakes on rare classes count more in training.
