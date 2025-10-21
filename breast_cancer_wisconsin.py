import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, classification_report, confusion_matrix,roc_auc_score,
                             RocCurveDisplay, PrecisionRecallDisplay)
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression


class BaseModel:
    def __init__(self, data_path, model_type = 'xgb'):
        """
        Base model for classification
        model_type: 'xgb' for XGBClassifier, 'logistic' for LogisticRegression
        """

        self.data_path = data_path
        self.df = None

        # Train, validation, and test splits for features (X) and target (y)
        self.X_train, self.X_val, self.X_test = None, None, None
        self.y_train, self.y_val, self.y_test = None, None, None
        self.model_type = model_type.lower()

        # Initialize model with default parameters based on model_type
        if self.model_type == 'xgb':
            self.model = XGBClassifier(random_state = 42, eval_metric = 'logloss')

        elif self.model_type == 'logistic':
            self.model = LogisticRegression(max_iter = 1000, random_state = 42)

        else:
            raise ValueError("model_type must be 'xgb' or 'logistic'")

        # Placeholder for the optimized model after hyperparameter tuning
        self.best_model = None

    def load_and_preprocess(self):
        """
        Load the dataset from CSV, preprocess it, encode the target variable,
        select highly correlated features, standardize features, and split into
        training, validation, and test sets.

        Raises:
            ValueError: if the file is not a CSV file.
        """

        # Check if file extension is .csv
        if not self.data_path.lower().endswith('.csv'):
            raise ValueError(f'Unsupported file type: {self.data_path}. Only CSV files are allowed.')

        self.df = pd.read_csv(self.data_path)
        self.df.drop(['id', 'Unnamed: 32'], axis = 1, inplace = True, errors = 'ignore')

        # Encode target variable: 'B' -> 0 (benign), 'M' -> 1 (malignant)
        self.df['diagnosis'] = self.df['diagnosis'].map({'B': 0, 'M': 1})

        # Separate features (X) and target (y)
        X = self.df.drop('diagnosis', axis = 1)
        y = self.df['diagnosis']


        # Split data into train + validation and test sets (80% train_val, 20% test)
        X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size = 0.2, stratify = y,
                                                                    random_state = 42)

        # Split train_val into training and validation sets (75% train, 25% val)
        X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size = 0.25,
                                                          stratify = y_train_val, random_state = 42)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        self.X_train, self.X_val, self.X_test = X_train, X_val, X_test
        self.y_train, self.y_val, self.y_test = y_train, y_val, y_test

    def optimize(self, n_trials=50):
        """
        Perform hyperparameter optimization using Optuna for either XGBClassifier or LogisticRegression.
        Parameters:
        -----------
        n_trials: int (Number of optimization trials to run. )
        """

        # Objective function for Optuna to maximize F1 score via cross-validation
        def objective(trial):

            # Define hyperparameter search space for XGBoost
            if self.model_type == 'xgb':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log = True),
                    'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                    'gamma': trial.suggest_float('gamma', 0, 1),
                    'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log = True),
                    'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log = True),
                    'tree_method': 'hist',
                    'device' : 'cpu',
                    'eval_metric': 'logloss',
                    'random_state': 42
                }
                model = XGBClassifier(**params)


            # Define hyperparameter search space for Logistic Regression
            elif self.model_type == 'logistic':
                params = {
                    'penalty': trial.suggest_categorical('penalty', ['l1', 'l2']),
                    'C': trial.suggest_float('C', 1e-3, 10, log = True),
                    'solver': trial.suggest_categorical('solver', ['liblinear', 'saga']),
                    'max_iter': 1000,
                    'random_state': 42
                }
                model = LogisticRegression(**params)

            else:
                raise ValueError('Unsupported model_type')

            # Evaluate model using 3-fold cross-validation with F1 scoring
            score = cross_val_score(model, self.X_train, self.y_train, cv = 3, scoring = 'f1', n_jobs = -1).mean()

            return score

        print(f'Running Optuna optimization for {self.model_type.upper()} .......')

        # Create an Optuna study and maximize the objective function
        study = optuna.create_study(direction = 'maximize')
        study.optimize(objective, n_trials = n_trials)

        # Print best hyperparameters and corresponding F1 score
        print('Best params: ', study.best_params)
        print('Best CV F1: ', study.best_value)


        # Train the best model on the full training set
        if self.model_type == 'xgb':
            self.best_model = XGBClassifier(**study.best_params)
        else:
            self.best_model = LogisticRegression(**study.best_params)

        self.best_model.fit(self.X_train, self.y_train)

    def evaluate(self):
        """
        Evaluate the trained best model on the test set using multiple metrics.

        Metrics displayed:
        - Confusion Matrix
        - Classification Report (Precision, Recall, F1-score, Support)
        - ROC AUC Score
        - Accuracy Score
        """

        # Make predictions on the test set
        y_pred = self.best_model.predict(self.X_test)

        print('Confusion Matrix:\n', confusion_matrix(self.y_test, y_pred))
        print(classification_report(self.y_test, y_pred, digits=4))
        print('ROC AUC: ', roc_auc_score(self.y_test, y_pred))
        print('Accuracy: ', accuracy_score(self.y_test, y_pred))

    # ---------- Visualization Methods ----------
    def plot_correlation(self):
        """
        Plot a heatmap of feature correlations in the dataset.

        -Helps to visually inspect which features are strongly correlated with the target or with each other.
        """

        plt.figure(figsize = (12, 12))
        sns.heatmap(self.df.corr(), annot = True, fmt = '.2f', cmap = 'magma', vmin = -1, vmax = 1)
        plt.title('Correlation Heatmap')
        plt.show()

    def plot_confusion_matrix(self):
        """
        Plot the confusion matrix of the best model on the test set.

        - True Positives, True Negatives, False Positives, False Negatives are displayed as a heatmap.
        """

        y_pred = self.best_model.predict(self.X_test)
        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot = True, fmt = 'd', cmap = 'Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()

    def plot_roc_curve(self):
        """
        Plot the ROC curve for the best model on the test set.

        - Displays the trade-off between True Positive Rate and False Positive Rate.
        """

        RocCurveDisplay.from_estimator(self.best_model, self.X_test, self.y_test)
        plt.title('ROC Curve')
        plt.show()

    def plot_pr_curve(self):
        """
        Plot the Precision-Recall curve for the best model on the test set.

        - Useful for evaluating models on imbalanced datasets.
        """

        PrecisionRecallDisplay.from_estimator(self.best_model, self.X_test, self.y_test)
        plt.title('Precision-Recall Curve')
        plt.show()

    def plot_train_vs_cv(self):
        """
        Compare the F1 score on training set vs validation set.

        - Helps detect overfitting or underfitting.
        - Red line: F1 score on training set
        - Blue line: F1 score on validation set
        """
        # F1 score on training set
        train_score = f1_score(self.y_train, self.best_model.predict(self.X_train))
        # F1 score on validation set
        val_score = f1_score(self.y_val, self.best_model.predict(self.X_val))

        plt.figure(figsize=(6, 4))
        plt.bar(['Train', 'Validation'], [train_score, val_score], color=['red', 'blue'])
        plt.ylim(0, 1)
        plt.ylabel('F1 Score')
        plt.title('Train vs Validation F1 Score')
        for i, v in enumerate([train_score, val_score]):
            plt.text(i, v + 0.02, f"{v:.3f}", ha='center')
        plt.show()


    def plot_overfit_xgb(self):
        """
        Plot train vs validation log loss over iterations for XGBClassifier.

        - Only applicable if model_type is 'xgb'.
        - Helps visualize overfitting during training.
        """

        if self.model_type != 'xgb':
            print('This plot is only available for XGBClassifier')
            return

        eval_set = [(self.X_train, self.y_train), (self.X_val, self.y_val)]
        self.best_model.fit(self.X_train, self.y_train, eval_set=eval_set, verbose=False)
        results = self.best_model.evals_result()
        train_loss = results['validation_0']['logloss']
        val_loss = results['validation_1']['logloss']

        plt.figure(figsize = (8, 5))
        plt.plot(train_loss, label = 'Train Loss')
        plt.plot(val_loss, label = 'Validation Loss')
        plt.xlabel('Iterations')
        plt.ylabel('Log Loss')
        plt.title('Overfitting Curve - XGB')
        plt.legend()
        plt.show()

    def plot_overfit_logistic(self):
        """
        Plot train vs validation F1 score for Logistic Regression as training size increases.

        - Only applicable if model_type is 'logistic'.
        - Helps detect overfitting or underfitting as dataset size grows.
        """

        if self.model_type != 'logistic':
            print('This plot is only available for Logistic Regression')
            return

        train_sizes, train_scores, val_scores = learning_curve(self.best_model, self.X_train, self.y_train, cv = 5,
                                     scoring = 'f1', train_sizes = np.linspace(0.1, 1.0, 10), n_jobs = -1)

        train_mean = np.mean(train_scores, axis = 1)
        val_mean = np.mean(val_scores, axis = 1)

        plt.figure(figsize = (8, 5))
        plt.plot(train_sizes, train_mean, 'o-', label = 'Train F1')
        plt.plot(train_sizes, val_mean, 'o-', label = 'Validation F1')
        plt.xlabel('Training Size')
        plt.ylabel('F1 Score')
        plt.title('Overfitting Curve - Logistic Regression')
        plt.legend()
        plt.show()




def run_model(data_path, model_type='xgb', n_trials=50):
    """
    Helper function to run the full ML pipeline for a given model.
    """
    model = BaseModel(data_path, model_type=model_type)
    model.load_and_preprocess()
    model.optimize(n_trials=n_trials)
    model.evaluate()
    model.plot_confusion_matrix()
    model.plot_correlation()
    model.plot_roc_curve()
    model.plot_pr_curve()
    model.plot_train_vs_cv()

    if model_type == 'xgb':
        model.plot_overfit_xgb()
    else:
        model.plot_overfit_logistic()

    return model


if __name__ == '__main__':
    DATA_PATH = 'D:/dataset/New folder/data.csv'

    # Run XGBoost model
    xgb_model = run_model(DATA_PATH, model_type='xgb', n_trials=50)

    # Run Logistic Regression model
    log_model = run_model(DATA_PATH, model_type='logistic', n_trials=50)

