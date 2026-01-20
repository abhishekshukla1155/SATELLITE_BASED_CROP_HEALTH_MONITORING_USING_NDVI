import numpy as np
import pandas as pd

class UncertaintySampler:
    def __init__(self, random_state=42):
        self.random_state = random_state

    def select_uncertain_samples(self, model, X_pool, n_samples=100):
        """
        Selects samples with the highest uncertainty (lowest confidence).
        
        Args:
            model: Trained scikit-learn compatible model (must have predict_proba).
            X_pool: Pool of unlabeled/labeled data to query from.
            n_samples: Number of samples to select.
            
        Returns:
            indices: Indices of the selected samples in X_pool.
        """
        if not hasattr(model, "predict_proba"):
            raise ValueError("Model must implement predict_proba for uncertainty sampling.")
            
        probs = model.predict_proba(X_pool)
        
        # Uncertainty metric: 1 - max(probability) (Least Confidence)
        # Higher value means model is less confident about the top class.
        uncertainty = 1 - np.max(probs, axis=1)
        
        # Select indices with highest uncertainty
        # Argsort returns smallest to largest, so we take the last n_samples
        sorted_indices = np.argsort(uncertainty)
        selected_indices = sorted_indices[-n_samples:]
        
        return selected_indices

    def select_entropy_samples(self, model, X_pool, n_samples=100):
        """
        Selects samples based on Entropy.
        """
        if not hasattr(model, "predict_proba"):
            raise ValueError("Model must implement predict_proba.")
            
        probs = model.predict_proba(X_pool)
        # Avoid log(0)
        epsilon = 1e-10
        entropy = -np.sum(probs * np.log(probs + epsilon), axis=1)
        
        sorted_indices = np.argsort(entropy)
        selected_indices = sorted_indices[-n_samples:]
        
        return selected_indices
