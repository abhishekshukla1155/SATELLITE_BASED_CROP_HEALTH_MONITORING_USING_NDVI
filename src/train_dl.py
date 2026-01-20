import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config, data_loader, preprocessing, models

def main():
    print("Loading data for DL...")
    # Using small subset for dev
    raw_data, profile = data_loader.load_ndvi_data(limit_rows=50)
    
    print("Preprocessing...")
    X_flat, original_shape, mask = preprocessing.preprocess_data(raw_data)
    
    print("Generating labels...")
    y = preprocessing.generate_labels_clustering(X_flat, n_clusters=3)
    
    # Reshape for DL: (Samples, TimeSteps, Features)
    # X_flat is (Samples, 6)
    # We want (Samples, 6, 1)
    X_dl = X_flat.reshape((X_flat.shape[0], 6, 1))
    
    print(f"DL Input shape: {X_dl.shape}")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_dl, y, test_size=config.TEST_SIZE, random_state=config.SEED)
    
    # Train CNN
    print("\n--- Training 1D CNN ---")
    cnn = models.get_cnn_model(input_shape=(6, 1), num_classes=3)
    cnn.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=config.VAL_SIZE)
    
    loss, acc = cnn.evaluate(X_test, y_test)
    print(f"CNN Accuracy: {acc}")
    
    if not os.path.exists(config.MODEL_DIR):
        os.makedirs(config.MODEL_DIR)
    cnn.save(os.path.join(config.MODEL_DIR, "cnn_model.h5"))
    
    # Train LSTM
    print("\n--- Training LSTM ---")
    lstm = models.get_lstm_model(input_shape=(6, 1), num_classes=3)
    lstm.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=config.VAL_SIZE)
    
    loss, acc = lstm.evaluate(X_test, y_test)
    print(f"LSTM Accuracy: {acc}")
    
    lstm.save(os.path.join(config.MODEL_DIR, "lstm_model.h5"))
    
    print("DL Training Complete.")

if __name__ == "__main__":
    main()
