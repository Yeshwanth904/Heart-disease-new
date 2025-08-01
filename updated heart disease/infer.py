"""
Disease Prediction from Symptoms - Inference Script
Author: Your Name
Description: Make predictions using pre-trained models
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.metrics import accuracy_score, classification_report

class DiseaseInference:
    def __init__(self, model_dir='saved_models'):
        self.model_dir = model_dir
        self.models = {}
        self.label_encoder = None
        self.feature_columns = []
        self.load_models()
    
    def load_models(self):
        """Load all pre-trained models and encoders"""
        if not os.path.exists(self.model_dir):
            print(f"Model directory '{self.model_dir}' not found!")
            return
        
        print("Loading pre-trained models...")
        
        # Load label encoder
        encoder_path = os.path.join(self.model_dir, "label_encoder.pkl")
        if os.path.exists(encoder_path):
            with open(encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            print("Loaded label encoder")
        
        # Load feature columns
        features_path = os.path.join(self.model_dir, "feature_columns.pkl")
        if os.path.exists(features_path):
            with open(features_path, 'rb') as f:
                self.feature_columns = pickle.load(f)
            print(f"Loaded {len(self.feature_columns)} feature columns")
        
        # Load models
        model_files = [f for f in os.listdir(self.model_dir) if f.endswith('_model.pkl')]
        
        for model_file in model_files:
            model_name = model_file.replace('_model.pkl', '')
            model_path = os.path.join(self.model_dir, model_file)
            
            with open(model_path, 'rb') as f:
                self.models[model_name] = pickle.load(f)
            print(f"Loaded {model_name} model")
        
        print(f"Successfully loaded {len(self.models)} models")
    
    def predict_single(self, symptoms_dict, model_name='random_forest'):
        """Make prediction for a single case"""
        if model_name not in self.models:
            print(f"Model '{model_name}' not found!")
            return None
        
        # Create feature vector
        feature_vector = np.zeros(len(self.feature_columns))
        
        for symptom, value in symptoms_dict.items():
            if symptom in self.feature_columns:
                idx = self.feature_columns.index(symptom)
                feature_vector[idx] = value
            else:
                print(f"Warning: Symptom '{symptom}' not found in training features")
        
        # Reshape for prediction
        feature_vector = feature_vector.reshape(1, -1)
        
        # Make prediction
        model = self.models[model_name]
        prediction = model.predict(feature_vector)[0]
        prediction_proba = model.predict_proba(feature_vector)[0] if hasattr(model, 'predict_proba') else None
        
        # Convert prediction back to disease name
        disease = self.label_encoder.inverse_transform([prediction])[0]
        
        # Get confidence if available
        confidence = np.max(prediction_proba) if prediction_proba is not None else None
        
        return {
            'disease': disease,
            'confidence': confidence,
            'prediction_code': prediction
        }
    
    def predict_multiple(self, symptoms_list, model_name='random_forest'):
        """Make predictions for multiple cases"""
        predictions = []
        
        for i, symptoms in enumerate(symptoms_list):
            print(f"Predicting case {i+1}...")
            result = self.predict_single(symptoms, model_name)
            if result:
                predictions.append(result)
        
        return predictions
    
    def predict_from_csv(self, csv_path, model_name='random_forest'):
        """Make predictions from CSV file"""
        try:
            data = pd.read_csv(csv_path)
            print(f"Loaded {len(data)} cases from {csv_path}")
            
            predictions = []
            
            for idx, row in data.iterrows():
                symptoms_dict = row.to_dict()
                
                # Remove target column if present
                if 'prognosis' in symptoms_dict:
                    del symptoms_dict['prognosis']
                
                result = self.predict_single(symptoms_dict, model_name)
                if result:
                    result['case_id'] = idx
                    predictions.append(result)
            
            return predictions
            
        except Exception as e:
            print(f"Error reading CSV file: {e}")
            return None
    
    def evaluate_test_set(self, test_csv_path, target_column='prognosis'):
        """Evaluate all models on test set"""
        try:
            test_data = pd.read_csv(test_csv_path)
            print(f"Evaluating on {len(test_data)} test cases...")
            
            X_test = test_data.drop(target_column, axis=1)
            y_test = self.label_encoder.transform(test_data[target_column])
            
            results = {}
            
            for model_name, model in self.models.items():
                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                
                results[model_name] = {
                    'accuracy': accuracy,
                    'predictions': y_pred,
                    'true_labels': y_test
                }
                
                print(f"\n{model_name.replace('_', ' ').title()} Results:")
                print(f"Accuracy: {accuracy:.4f}")
            
            # Find best model
            best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
            print(f"\nBest performing model: {best_model[0]} (Accuracy: {best_model[1]['accuracy']:.4f})")
            
            return results
            
        except Exception as e:
            print(f"Error evaluating test set: {e}")
            return None
    
    def interactive_prediction(self):
        """Interactive symptom input for prediction"""
        print("\n" + "="*50)
        print("INTERACTIVE DISEASE PREDICTION")
        print("="*50)
        print("Available symptoms:")
        
        # Display available symptoms in groups of 5
        for i, symptom in enumerate(self.feature_columns, 1):
            print(f"{i:3d}. {symptom}")
            if i % 5 == 0:
                print()
        
        print("\nEnter symptoms (comma-separated symptom names or numbers):")
        print("Example: fever,cough,headache or 1,5,10")
        
        user_input = input("Your symptoms: ").strip()
        
        if not user_input:
            print("No symptoms entered!")
            return
        
        # Parse input
        symptoms_dict = {}
        inputs = [x.strip() for x in user_input.split(',')]
        
        for inp in inputs:
            if inp.isdigit():
                # User entered symptom number
                idx = int(inp) - 1
                if 0 <= idx < len(self.feature_columns):
                    symptom = self.feature_columns[idx]
                    symptoms_dict[symptom] = 1
                else:
                    print(f"Invalid symptom number: {inp}")
            else:
                # User entered symptom name
                if inp in self.feature_columns:
                    symptoms_dict[inp] = 1
                else:
                    print(f"Symptom '{inp}' not found in database")
        
        if not symptoms_dict:
            print("No valid symptoms found!")
            return
        
        print(f"\nRecognized symptoms: {list(symptoms_dict.keys())}")
        
        # Make predictions with all models
        print("\nPredictions:")
        print("-" * 40)
        
        for model_name in self.models.keys():
            result = self.predict_single(symptoms_dict, model_name)
            if result:
                confidence_str = f" (Confidence: {result['confidence']:.3f})" if result['confidence'] else ""
                print(f"{model_name.replace('_', ' ').title():20s}: {result['disease']}{confidence_str}")
    
    def get_symptom_importance(self, model_name='random_forest'):
        """Get feature importance for tree-based models"""
        if model_name not in self.models:
            print(f"Model '{model_name}' not found!")
            return None
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance = list(zip(self.feature_columns, importances))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            
            print(f"\nTop 10 Most Important Symptoms ({model_name}):")
            print("-" * 50)
            for i, (symptom, importance) in enumerate(feature_importance[:10], 1):
                print(f"{i:2d}. {symptom:30s}: {importance:.4f}")
            
            return feature_importance
        else:
            print(f"Feature importance not available for {model_name}")
            return None

def main():
    # Initialize inference system
    inferencer = DiseaseInference()
    
    if not inferencer.models:
        print("No models loaded! Please train models first using main.py")
        return
    
    while True:
        print("\n" + "="*50)
        print("DISEASE PREDICTION SYSTEM")
        print("="*50)
        print("1. Interactive Prediction")
        print("2. Predict from CSV file")
        print("3. Evaluate on test set")
        print("4. Show symptom importance")
        print("5. Exit")
        
        choice = input("\nSelect option (1-5): ").strip()
        
        if choice == '1':
            inferencer.interactive_prediction()
        
        elif choice == '2':
            csv_path = input("Enter CSV file path(default:test_data.csv): ").strip()
            model_name = input("Enter model name (default: random_forest): ").strip() or 'random_forest'
            
            predictions = inferencer.predict_from_csv(csv_path, model_name)
            if predictions:
                print(f"\nPredictions:")
                for pred in predictions[:10]:  # Show first 10
                    confidence_str = f" (Confidence: {pred['confidence']:.3f})" if pred['confidence'] else ""
                    print(f"Case {pred['case_id']}: {pred['disease']}{confidence_str}")
                
                if len(predictions) > 10:
                    print(f"... and {len(predictions) - 10} more cases")
        
        elif choice == '3':
            test_path = input("Enter test CSV file path: ").strip()
            results = inferencer.evaluate_test_set(test_path)
        
        elif choice == '4':
            model_name = input("Enter model name (default: random_forest): ").strip() or 'random_forest'
            inferencer.get_symptom_importance(model_name)
        
        elif choice == '5':
            print("Goodbye!")
            break
        
        else:
            print("Invalid option! Please try again.")

if __name__ == "__main__":
    main()