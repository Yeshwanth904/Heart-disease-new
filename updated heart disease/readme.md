Disease Prediction from Symptoms

A comprehensive machine learning project that predicts diseases based on symptoms using multiple algorithms including Naive Bayes, Decision Tree, Random Forest, and Gradient Boosting.

 -  Project Overview

This project explores the application of machine learning algorithms to predict diseases from patient symptoms. It provides a complete pipeline from data preprocessing to model training, evaluation, and inference with an interactive demo interface.

 -  Features

-  -Multiple ML Algorithms -: Naive Bayes, Decision Tree, Random Forest, Gradient Boosting
-  -Interactive Demo -: Jupyter notebook with symptom checker widget
-  -Model Comparison -: Comprehensive performance analysis and visualization
-  -Inference System -: Command-line and programmatic prediction interface
-  -Feature Importance -: Analysis of most significant symptoms
-  -Hyperparameter Tuning -: Automated model optimization
-  -Data Visualization -: Dataset statistics and model performance plots

 -  Project Structure

```
disease-prediction/
├── dataset/
│   ├── training_data.csv          # Training dataset
│   └── test_data.csv             # Test dataset
├── saved_models/
│   ├── naive_bayes_model.pkl     # Trained Naive Bayes model
│   ├── decision_tree_model.pkl   # Trained Decision Tree model
│   ├── random_forest_model.pkl   # Trained Random Forest model
│   ├── gradient_boosting_model.pkl # Trained Gradient Boosting model
│   ├── label_encoder.pkl         # Label encoder for diseases
│   └── feature_columns.pkl       # Feature column names
├── main.py                       # Main training script
├── infer.py                      # Inference script
├── demo.ipynb                    # Interactive Jupyter demo
├── requirements.txt              # Python dependencies
├── environment.yml               # Conda environment file
└── README.md                     # This file
```

 -  Installation

 -# Option 1: Using pip

1. Clone the repository:
```bash
git clone <your-repo-url>
cd disease-prediction
```

2. Create a virtual environment:
```bash
python -m venv disease_pred_env
source disease_pred_env/bin/activate  # On Windows: disease_pred_env\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

 -# Option 2: Using conda

1. Clone the repository:
```bash
git clone <your-repo-url>
cd disease-prediction
```

2. Create conda environment:
```bash
conda env create -f environment.yml
conda activate disease-prediction
```

 - Dataset Format

Your dataset should be a CSV file with the following structure:

-  -Symptom columns -: Binary values (0 or 1) indicating presence/absence of symptoms
-  -Target column -: Disease names (should be named 'prognosis' by default)

Example:
```csv
fever,cough,headache,fatigue,nausea,prognosis
1,1,0,1,0,Common Cold
0,1,1,0,1,Migraine
1,0,1,1,0,Flu
```

 -  Usage

 -# 1. Training Models

```bash
python main.py
```

This will:
- Load your dataset from `dataset/training_data.csv`
- Preprocess the data
- Train all four ML models
- Evaluate and compare performance
- Save trained models to `saved_models/`

 -# 2. Making Predictions

 - - Interactive Mode:
```bash
python infer.py
```

Then select option 1 for interactive symptom input.

 - - Programmatic Usage:
```python
from infer import DiseaseInference

# Initialize inference system
inferencer = DiseaseInference()

# Predict for single case
symptoms = {'fever': 1, 'cough': 1, 'headache': 1}
result = inferencer.predict_single(symptoms, model_name='random_forest')
print(f"Predicted disease: {result['disease']}")
print(f"Confidence: {result['confidence']:.3f}")
```

 - - Batch Prediction from CSV:
```python
predictions = inferencer.predict_from_csv('your_data.csv', 'random_forest')
```

 -# 3. Interactive Demo

Launch Jupyter notebook:
```bash
jupyter notebook demo.ipynb
```

The demo provides:
- Interactive symptom checker widget
- Model performance comparison plots
- Feature importance visualization
- Dataset statistics analysis

 - 🔧 Configuration

 -# Customizing for Your Dataset

1.  -Update file paths - in `main.py`:
```python
data_path = 'path/to/your/dataset.csv'
```

2.  -Change target column name - if different from 'prognosis':
```python
X, y = predictor.preprocess_data(data, target_column='your_target_column')
```

3.  -Modify model parameters - in the `DiseasePredictor` class:
```python
self.models = {
    'random_forest': RandomForestClassifier(n_estimators=200, random_state=42),
    # ... other models
}
```

 -  Model Performance

The system trains and compares four different algorithms:

1.  -Naive Bayes -: Fast, works well with small datasets
2.  -Decision Tree -: Interpretable, good for understanding decision logic
3.  -Random Forest -: Usually best performance, handles overfitting well
4.  -Gradient Boosting -: Often high accuracy, good for complex patterns

Performance metrics include:
- Accuracy score
- Cross-validation scores
- Confusion matrices
- Classification reports

 -  Visualization Features

- Model Comparison : Bar charts comparing algorithm performance
- Confusion Matrix -: Detailed prediction accuracy per disease
-  -Feature Importance -: Most significant symptoms for prediction
-  -Dataset Statistics -: Distribution of diseases and symptoms

 Important Notes

1. Medical Disclaimer: This project is for educational and demonstration purposes only. Always consult healthcare professionals for medical advice.

2. Data Quality: Ensure your dataset is clean and properly formatted. The quality of predictions depends heavily on training data quality.

3. Model Validation: Always validate models on unseen test data before deployment.

Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

 License

This project is licensed under the MIT License - see the LICENSE file for details.

 Acknowledgments

- Inspired by the original work by anujdutt9
- Built using scikit-learn and other open-source libraries
- Dataset sources and medical knowledge bases

Contact
