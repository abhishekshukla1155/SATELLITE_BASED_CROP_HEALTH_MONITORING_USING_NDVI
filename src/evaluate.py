import pandas as pd
import numpy as np
import joblib
import os
import sys
import json
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config

def evaluate_model(model_path, test_data_path):
    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    
    print(f"Loading test data from {test_data_path}...")
    # This assumes test data is saved separately or we reload the full labeled set and split again.
    # Ideally, train_ml.py should save X_test and y_test to ensure same split.
    # For now, let's assume train_ml.py saves specific test set or we just load the full labeled set and re-split same seed.
    # Better: Let train_ml.py handle the heavy evaluation or save the test set.
    # Let's check what train_ml.py does. 
    # Current plan: evaluate.py is a separate step. 
    # Let's assume train_ml.py exports 'data/test_data.csv' or similar.
    # If not, let's make evaluate.py responsible for just loading the metrics if they were dumped, 
    # OR running evaluation on a fresh validation set.
    
    # Let's create a dummy implementation that reads the Metrics JSON if it exists, 
    # or expects a test.csv
    
    try:
        test_df = pd.read_csv(test_data_path)
        y_true = test_df['label']
        # Drop label and any non-feature columns
        X_test = test_df.drop(columns=['label'])
        
        y_pred = model.predict(X_test)
        
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average='macro'),
            "f1_weighted": f1_score(y_true, y_pred, average='weighted'),
            "report": classification_report(y_true, y_pred, output_dict=True)
        }
        
        print("Evaluation Metrics:")
        print(f"Accuracy: {metrics['accuracy']}")
        print(f"F1 Macro: {metrics['f1_macro']}")
        
        output_path = os.path.join(config.OUTPUT_DIR, "evaluation_metrics.json")
        if not os.path.exists(config.OUTPUT_DIR):
            os.makedirs(config.OUTPUT_DIR)
            
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"Metrics saved to {output_path}")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")

if __name__ == "__main__":
    # Example usage
    model_path = os.path.join(config.MODEL_DIR, "rf_model_v1.1.pkl")
    test_data_path = os.path.join(os.path.dirname(config.DATA_PATH), "labels", "test_set.csv")
    
    if os.path.exists(model_path) and os.path.exists(test_data_path):
        evaluate_model(model_path, test_data_path)
    else:
        print("Model or Test data not found. Run train_ml.py first.")
