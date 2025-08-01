import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

class DiseasePredictor:
    def __init__(self):
        self.models = {
            'naive_bayes': GaussianNB(),
            'multinomial_nb': MultinomialNB(),
            'decision_tree': DecisionTreeClassifier(random_state=42),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'gradient_boosting': GradientBoostingClassifier(random_state=42)
        }
        self.trained_models = {}
        self.label_encoder = LabelEncoder()
        self.feature_columns = []

    def load_data(self, file_path):
        try:
            print(f"Loading data from: {file_path}")
            data = pd.read_csv(file_path)

            if 'Unnamed: 0' in data.columns:
                data = data.drop('Unnamed: 0', axis=1)

            print(f"Data shape: {data.shape}")
            print(f"Columns: {list(data.columns)}")
            return data
        except Exception as e:
            print(f"Error loading data: {e}")
            return None

    def preprocess_data(self, data, target_column='target'):
        print("Preprocessing data...")

        if target_column not in data.columns:
            print(f"Target column '{target_column}' not found in dataset")
            print(f"Available columns: {list(data.columns)}")
            return None, None

        X = data.drop(target_column, axis=1)
        y = data[target_column]

        self.feature_columns = list(X.columns)
        y_encoded = self.label_encoder.fit_transform(y)

        print(f"Features shape: {X.shape}")
        print(f"Target classes: {len(self.label_encoder.classes_)}")
        print(f"Unique diseases: {list(self.label_encoder.classes_)}")

        return X, y_encoded

    def train_models(self, X, y, test_size=0.2):
        print("\nSplitting data into train and test sets...")

        min_test_size = max(len(np.unique(y)) / len(y), test_size)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=min_test_size, random_state=42, stratify=y
        )

        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")

        results = {}

        for name, model in self.models.items():
            print(f"\nTraining {name.replace('_', ' ').title()}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            cv_folds = min(2, len(y_train))
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds)

            results[name] = {
                'model': model,
                'accuracy': accuracy_score(y_test, y_pred),
                'cv_mean': cv_scores.mean() if len(cv_scores) > 0 else 0,
                'cv_std': cv_scores.std() if len(cv_scores) > 0 else 0,
                'predictions': y_pred,
                'test_labels': y_test
            }
            self.trained_models[name] = model
            print(f"Accuracy: {results[name]['accuracy']:.4f}")
            print(f"Cross-validation: {results[name]['cv_mean']:.4f} (+/- {results[name]['cv_std'] * 2:.4f})")

        return results

    def display_results(self, results):
        print("\n" + "=" * 60)
        print("MODEL PERFORMANCE COMPARISON")
        print("=" * 60)

        for name, result in results.items():
            print(f"\n{name.replace('_', ' ').title()}:")
            print(f"  Test Accuracy: {result['accuracy']:.4f}")
            print(f"  CV Score: {result['cv_mean']:.4f} (+/- {result['cv_std'] * 2:.4f})")

        best_model_name, best_model_data = max(results.items(), key=lambda x: x[1]['accuracy'])
        print(f"\nBest Model: {best_model_name.replace('_', ' ').title()}")
        print(f"Best Accuracy: {best_model_data['accuracy']:.4f}")

        target_names = [str(cls) for cls in self.label_encoder.classes_]
        print(f"\nDetailed Classification Report for {best_model_name.replace('_', ' ').title()}:")
        print(classification_report(best_model_data['test_labels'], best_model_data['predictions'], target_names=target_names))

    def save_models(self, results, save_dir='saved_models'):
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        print(f"\nSaving models to {save_dir}/...")

        for name, result in results.items():
            with open(os.path.join(save_dir, f"{name}_model.pkl"), 'wb') as f:
                pickle.dump(result['model'], f)
            print(f"Saved {name} model")

        with open(os.path.join(save_dir, "label_encoder.pkl"), 'wb') as f:
            pickle.dump(self.label_encoder, f)
        print("Saved label encoder")

        with open(os.path.join(save_dir, "feature_columns.pkl"), 'wb') as f:
            pickle.dump(self.feature_columns, f)
        print("Saved feature columns")

    def hyperparameter_tuning(self, X, y, model_name='random_forest'):
        print(f"\nPerforming hyperparameter tuning for {model_name}...")

        if model_name == 'random_forest':
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            }
            model = RandomForestClassifier(random_state=42)
        else:
            print("Tuning available only for Random Forest in this script.")
            return None

        grid_search = GridSearchCV(model, param_grid, cv=min(2, len(y)), scoring='accuracy', n_jobs=-1)
        grid_search.fit(X, y)

        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        return grid_search.best_estimator_

def main():
    predictor = DiseasePredictor()

    data_path = 'dataset/training_data.csv'
    data = predictor.load_data(data_path)
    if data is None:
        print("Failed to load dataset.")
        return

    target_col = 'target' if 'target' in data.columns else 'prognosis'
    if target_col not in data.columns:
        print("No target column found.")
        return

    X, y = predictor.preprocess_data(data, target_column=target_col)
    if X is None or y is None:
        print("Failed to preprocess data.")
        return

    results = predictor.train_models(X, y)
    predictor.display_results(results)
    predictor.save_models(results)

    print("\nPerforming hyperparameter tuning...")
    best_rf = predictor.hyperparameter_tuning(X, y, 'random_forest')
    if best_rf:
        min_test_size = max(len(np.unique(y)) / len(y), 0.2)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=min_test_size, random_state=42, stratify=y
        )
        best_rf.fit(X_train, y_train)
        tuned_accuracy = accuracy_score(y_test, best_rf.predict(X_test))
        print(f"Tuned Random Forest Accuracy: {tuned_accuracy:.4f}")

if __name__ == "__main__":
    main()
