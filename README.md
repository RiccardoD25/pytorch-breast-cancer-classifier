# PyTorch Breast Cancer Classifier

## Project Overview

This project develops and evaluates a binary classification model in PyTorch
using the Wisconsin Diagnostic Breast Cancer dataset. The model predicts
whether a tumor is malignant or benign from 30 numerical diagnostic features.

The project was completed for the Week 2 assignment and demonstrates data
inspection, preprocessing, custom PyTorch datasets and data loaders, neural
network training, early stopping, hyperparameter tuning, and held-out test
evaluation.

## Dataset

The Wisconsin Diagnostic Breast Cancer dataset contains:

- 569 observations
- 30 numerical features
- Two outcome classes: benign and malignant
- No missing values

The original scikit-learn target was remapped so that:

- `0` = benign
- `1` = malignant

Dataset source:  
[Scikit-learn breast cancer dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)

## Project Workflow

The Python program performs the following steps:

1. Loads and inspects the dataset.
2. Checks for missing values, duplicate rows, and potential outliers.
3. Creates a stratified 70% training, 15% validation, and 15% testing split.
4. Fits `StandardScaler` only on the training data to prevent data leakage.
5. Creates a custom PyTorch `Dataset` and `DataLoader`.
6. Builds a multilayer perceptron using `nn.Module`.
7. Trains the model with binary cross-entropy loss and the Adam optimizer.
8. Uses early stopping when validation loss does not improve for 20 epochs.
9. Compares four hyperparameter configurations.
10. Evaluates the selected model once on the held-out test set.

## Neural Network Architecture

The selected model uses:

- 30 input features
- First hidden layer: 64 neurons
- Second hidden layer: 32 neurons
- ReLU activation functions
- Dropout for regularization
- One output logit for binary classification

Training settings:

| Setting | Selected Value |
|---|---:|
| Hidden-layer size | 64 |
| Learning rate | 0.001 |
| Batch size | 32 |
| Dropout | 0.20 |
| Loss function | `BCEWithLogitsLoss` |
| Optimizer | Adam |
| Classification threshold | 0.50 |

## Test Results

The held-out test set contained 86 observations:

- 54 benign
- 32 malignant

| Metric | Test Result |
|---|---:|
| Accuracy | 100% |
| Precision | 100% |
| Recall | 100% |
| F1 score | 100% |
| ROC AUC | 1.000 |

The model correctly classified every observation in this particular fixed test
split. These results demonstrate the workflow successfully, but they should not
be interpreted as evidence that the model is ready for clinical use.

## Repository File

- `pytorch_breast_cancer_project.py` — complete preprocessing, PyTorch model,
  training, tuning, evaluation, and visualization code.

## Requirements

- Python 3.10 or newer
- PyTorch
- NumPy
- Pandas
- Matplotlib
- scikit-learn

Install the required packages with:

```bash
pip install torch numpy pandas matplotlib scikit-learn
```

## How to Run

Clone or download the repository, open a terminal in the project folder, and
run:

```bash
python pytorch_breast_cancer_project.py
```

The program creates a `project_outputs` folder containing:

- `results.json`
- `learning_curve.png`
- `confusion_matrix.png`

## Limitations and Future Improvements

- The dataset is relatively small and curated.
- The reported results are based on one fixed train/validation/test split.
- Perfect performance on this split does not establish clinical reliability.
- Outlier measurements were retained because extreme clinical values may be
  valid observations.
- Future work should use repeated cross-validation, probability calibration,
  explainability methods, and validation with an independent dataset.

## Disclaimer

This project is an educational machine-learning demonstration and is not a
clinical diagnostic tool.

## Author

Riccardo De Simini
