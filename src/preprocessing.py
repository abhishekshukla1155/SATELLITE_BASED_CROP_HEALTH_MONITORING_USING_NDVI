import numpy as np
import pandas as pd

def preprocess_data(data_3d):
    """
    Flattens the spatial dimensions and filters out NaNs or background pixels.
    
    Args:
        data_3d (np.array): Input array of shape (Height, Width, Bands).
        
    Returns:
        np.array: Cleaned data of shape (N_valid_pixels, Bands).
        tuple: Original shape for reconstruction (Height, Width).
        np.array: Mask of valid pixels (boolean).
    """
    h, w, c = data_3d.shape
    
    # Flatten
    data_flat = data_3d.reshape(-1, c)
    
    # Check for NaNs (using mean of all bands to detect invalid pixels quickly)
    # Assuming if one band is NaN, the pixel is invalid. 
    # Or if your data uses a nodata value (like -9999), handle that.
    # Sentinel-2 data usually has nodata or valid range -1 to 1 for NDVI.
    
    # Create mask: valid if not nan and not infinite
    mask = np.isfinite(data_flat).all(axis=1)
    
    # You might also want to filter out non-vegetation range if known, e.g., low NDVI
    # But for now, let's keep all valid numeric values.
    
    cleaned_data = data_flat[mask]
    
    print(f"Original pixels: {h*w}, Valid pixels: {cleaned_data.shape[0]}")
    
    return cleaned_data, (h, w), mask

from sklearn.cluster import KMeans

def generate_labels_clustering(data, n_clusters=3, seed=42):
    """
    Generates labels using KMeans clustering on the NDVI time series.
    Assumes 3 clusters: Stressed, Moderate, Healthy.
    We sort clusters by their mean NDVI so that 0=Low, 1=Medium, 2=High.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(data)
    
    # Calculate mean NDVI per cluster to interpret them
    cluster_means = []
    for i in range(n_clusters):
        # Mean of all pixels in cluster i, mean across all bands
        mean_val = data[labels == i].mean()
        cluster_means.append((i, mean_val))
    
    # Sort by mean NDVI value (ascending)
    cluster_means.sort(key=lambda x: x[1])
    
    # Create a mapping from original cluster ID to sorted class ID (0, 1, 2)
    mapping = {old_id: new_id for new_id, (old_id, _) in enumerate(cluster_means)}
    
    # Map labels
    mapped_labels = np.array([mapping[l] for l in labels])
    
    print("Cluster interpretation (Sorted by Mean NDVI):")
    for new_id, (old_id, val) in enumerate(cluster_means):
        print(f"Class {new_id}: Mean NDVI ~ {val:.4f}")
        
    return mapped_labels

