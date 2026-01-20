import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
import shap
import matplotlib.pyplot as plt
import os
import sys
import json

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config, data_loader, preprocessing, feature_engineering

# Ensure matplotlib doesn't try to use X11
plt.switch_backend('Agg')

def main():
    print("Loading Labeled Data...")
    labels_path = os.path.join(os.path.dirname(config.DATA_PATH), 'labels', 'labeled_points.csv')
    
    if not os.path.exists(labels_path):
        print(f"Error: {labels_path} not found. Run generate_labels.py first.")
        return

    try:
        df = pd.read_csv(labels_path)
    except Exception as e:
        print(f"Error reading csv: {e}")
        return
        
    print(f"Loaded {len(df)} samples.")
    
    # Stratified Sample for speed (e.g. 20k)
    if len(df) > 20000:
        print("Subsampling to 20,000 samples for rapid training...")
        df = df.groupby('label', group_keys=False).apply(lambda x: x.sample(min(len(x), int(20000 * len(x)/len(df))), random_state=42))
        df = df.reset_index(drop=True)
        
    print("Labels distribution:")
    print(df['label'].value_counts())
    
    # Feature Engineering
    print("Feature Engineering...")
    # The CSV essentially has columns NDVI_M1...M12 + label.
    # We need to extract features from these raw values.
    # feature_engineering.extract_features expects (N, 6) or similar raw data.
    # Wait, the plan said "NDVI_Month_1...12". Check if we have 12 months in data_loader.
    # data_loader loaded 'data' (Bands, H, W) -> moved to (H, W, Bands).
    # If bands=12, then we have 12 months.
    # Let's check columns in df.
    feature_cols = [c for c in df.columns if c.startswith('NDVI_M')]
    X_raw = df[feature_cols].values
    y = df['label'].values
    
    # Extract engineered features
    X_features_df = feature_engineering.extract_features(X_raw)
    
    # Combine raw + engineered? 
    # Plan says "Raw Features" AND "Engineered Features".
    # So we concatenate.
    X_final_df = pd.concat([df[feature_cols], X_features_df], axis=1)
    feature_names = X_final_df.columns.tolist()
    X = X_final_df.values
    
    print(f"Features shape: {X.shape}")
    
    # Split Data (Train/Test)
    # We use Stratified Split to maintain class ratio
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    
    # Save Test Set for Evaluate.py
    test_df = pd.DataFrame(X_test, columns=feature_names)
    test_df['label'] = y_test
    test_set_path = os.path.join(os.path.dirname(labels_path), "test_set.csv")
    test_df.to_csv(test_set_path, index=False)
    print(f"Test set saved to {test_set_path}")
    
    # 5-Fold CV on Train set
    print("\n--- Running 5-Fold CV ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    models_to_test = {
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, eval_metric='mlogloss')
    }
    
    results = {}
    
    for name, model in models_to_test.items():
        print(f"\nTraining {name}...")
        acc_scores = []
        f1_scores = []
        
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            
            model.fit(X_tr, y_tr)
            preds = model.predict(X_val)
            
            acc_scores.append(accuracy_score(y_val, preds))
            f1_scores.append(f1_score(y_val, preds, average='weighted'))
            
        mean_acc = np.mean(acc_scores)
        mean_f1 = np.mean(f1_scores)
        results[name] = {"acc": mean_acc, "f1": mean_f1}
        print(f"{name}: Mean Acc={mean_acc:.4f}, Mean F1={mean_f1:.4f}")

    # Select Best Model
    best_model_name = max(results, key=lambda k: results[k]['f1'])
    print(f"\nBest Model: {best_model_name}")
    
    # Train Best Model on Full Train Set
    best_model = models_to_test[best_model_name]
    best_model.fit(X_train, y_train)
    
    # Evaluate on Held-out Test Set
    print("\n--- Final Evaluation on Test Set ---")
    y_pred_test = best_model.predict(X_test)
    print(classification_report(y_test, y_pred_test))
    
    # Save Metrics
    metrics = {
        "best_model": best_model_name,
        "cv_results": results,
        "test_report": classification_report(y_test, y_pred_test, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred_test).tolist()
    }
    
    if not os.path.exists(config.OUTPUT_DIR):
        os.makedirs(config.OUTPUT_DIR)
    
    with open(os.path.join(config.OUTPUT_DIR, "metrics_report.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    # Save Model
    if not os.path.exists(config.MODEL_DIR):
        os.makedirs(config.MODEL_DIR)
    model_path = os.path.join(config.MODEL_DIR, f"{best_model_name.lower()}_model_v1.1.pkl")
    joblib.dump(best_model, model_path)
    print(f"Model saved to {model_path}")
    
    # Explainability (SHAP)
    print("\nGenerating SHAP plots...")
    try:
        if best_model_name == "XGBoost" or best_model_name == "RandomForest":
            explainer = shap.TreeExplainer(best_model)
        else:
            explainer = shap.Explainer(best_model, X_train)
            
        # Sample for SHAP (speed)
        sample_size = min(500, len(X_test))
        X_explain = X_test[:sample_size]
        shap_values = explainer.shap_values(X_explain)
        
        # Summary Plot
        plt.figure()
        shap.summary_plot(shap_values, X_explain, feature_names=feature_names, show=False, plot_type="bar")
        plt.savefig(os.path.join(config.OUTPUT_DIR, "shap_summary_bar.png"), bbox_inches='tight')
        plt.close()
        
        plt.figure()
        # For multi-class, shap_values is list. plotting for class 1 (Moderate) or 2 (Healthy) often useful.
        # But 'beeswarm' doesn't support list directly in newer versions without specifying class?
        # Let's try flexible call.
        shap.summary_plot(shap_values, X_explain, feature_names=feature_names, show=False)
        plt.savefig(os.path.join(config.OUTPUT_DIR, "shap_summary_beeswarm.png"), bbox_inches='tight')
        plt.close()
        print("SHAP plots saved.")
        
    except Exception as e:
        print(f"Error generating SHAP: {e}")

if __name__ == "__main__":
    main()
