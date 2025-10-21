# Breast Cancer Classification Project

**A reusable Python framework for binary classification of breast cancer tumors using XGBoost and Logistic Regression.**

## Description
This project provides a Python framework for binary classification of breast cancer tumors using **XGBoost** and **Logistic Regression**. It includes data preprocessing, feature selection, hyperparameter optimization with Optuna, model evaluation, and visualization of results.

## Dataset
- Format: CSV
- Path: `https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data`
- The target column `diagnosis` is encoded as:
  - `B = 0` (benign)
  - `M = 1` (malignant)

## Features
- Automatic feature selection based on correlation with the target variable.
- Standardization of features.
- Split into training, validation, and test sets.

## Models
- **XGBoost** (`XGBClassifier`)
- **Logistic Regression** (`LogisticRegression`)

## Hyperparameter Optimization
- Performed using **Optuna**.
- Objective: Maximize F1 score using 3-fold cross-validation.

## Evaluation Metrics
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score, Support)
- ROC AUC Score
- Accuracy Score

## Visualization
- Correlation heatmap
- Confusion matrix heatmap
- ROC curve
- Precision-Recall curve
- Train vs Cross-validation F1 score
- Overfitting visualization for XGBoost and Logistic Regression

## Dependencies
```text
pandas
numpy
matplotlib
seaborn
optuna
scikit-learn
xgboost
```

## Usage
```python
from breast_cancer_wisconsin import BaseModel

# Initialize model
model = BaseModel('path/to/downloaded/breast-cancer-wisconsin-data.csv', model_type='xgb')  # or 'logistic'

# Load and preprocess data
model.load_and_preprocess()

# Hyperparameter optimization
model.optimize(n_trials=50)

# Evaluate the model
model.evaluate()

# Visualization
model.plot_confusion_matrix()
model.plot_correlation()
model.plot_roc_curve()
model.plot_pr_curve()
model.plot_train_vs_cv()
model.plot_overfit_xgb()       # if using XGB
model.plot_overfit_logistic()  # if using Logistic Regression
```

## Project Structure
```text
Breast-Cancer-Classification/
│
├── base_model.py      # Main code with BaseModel class
├── README.md          # Project description
├── requirements.txt   # Python dependencies
└── outputs/           # Optional folder for plots and results
```

