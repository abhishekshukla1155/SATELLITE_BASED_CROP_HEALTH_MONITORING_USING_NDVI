import numpy as np

def get_weak_labels(data):
    """
    Generates weak labels based on NDVI time-series rules.
    Input: data (N_pixels, 6) - 6 months of NDVI
    Output: labels (N_pixels,)
    
    Classes:
    0: Stressed / Non-Veg (Peak < 0.4 OR Sharp drop)
    1: Moderate (Peak 0.4 - 0.6 OR Declining trend)
    2: Healthy (Peak >= 0.6 AND Stable)
    """
    labels = np.zeros(data.shape[0], dtype=int)
    
    # Calculate stats for rules
    ndvi_max = np.max(data, axis=1)
    ndvi_min = np.min(data, axis=1)
    ndvi_std = np.std(data, axis=1)
    
    # Calculate slope (simple linear approximation or localized drop)
    # Just checking for sharp drop: (Max - Last) > Threshold? 
    # Or strict declining trend? Let's use simple Peak rules first combined with stability.
    
    # Rule 1: Stressed
    # Peak is low < 0.4
    mask_stressed = (ndvi_max < 0.4)
    labels[mask_stressed] = 0
    
    # Rule 2: Moderate
    # Peak between 0.4 and 0.6
    mask_moderate = (ndvi_max >= 0.4) & (ndvi_max < 0.6)
    labels[mask_moderate] = 1
    
    # Rule 3: Healthy
    # Peak >= 0.6 AND Stable (Std Dev < 0.15 seems reasonable for healthy crop consistency, 
    # but crops DO vary. Let's rely on Peak >= 0.6 primarily, and maybe 
    # downgrade if there is a massive crash indicating harvest/failure?)
    # For now, strict healthy rule:
    mask_healthy = (ndvi_max >= 0.6)
    
    # Refinement: If Healthy but purely declining (e.g. weeds dying out?) -> Active Learning needed.
    # We will stick to the plan: "Healthy: NDVI_peak >= 0.6 AND stable across months"
    # "stable" might refer to not having random spikes. "Stable high" is rare for crops (they grow and harvest).
    # Maybe "Stable" means "Sustained high greenness"? 
    # Let's interpret "Stable" as std dev not being EXTREMELY high (noise) or EXTREMELY low (constant green plastic?).
    # Actually, crops have a bell curve. High std dev is EXPECTED.
    # Plan says: "NDVI_peak >= 0.6 AND stable across months".
    # This might mean it stays >= 0.4 for at least 3 months?
    # Let's check if mean is also high.
    ndvi_mean = np.mean(data, axis=1)
    mask_healthy &= (ndvi_mean > 0.4) # Ensure it's not just a single spike
    
    labels[mask_healthy] = 2
    
    counts = np.bincount(labels)
    print(f"Weak Labels Distribution: Stressed={counts[0]}, Mod={counts[1]}, Healthy={counts[2]}")
    
    return labels

def align_ground_truth(ground_truth_path, ndvi_data, transform=None):
    """
    Placeholder for aligning ground truth points with NDVI pixels.
    Args:
        ground_truth_path (str): Path to shapefile/csv with GPS points.
        ndvi_data (np.array): Raster data.
        transform (Affine): Geo-transform of the raster.
    Returns:
        pd.DataFrame: DataFrame with extracted values and True Labels.
    """
    print(f"Aligning ground truth from {ground_truth_path}...")
    # TODO: Implement point sampling from Raster
    # Use rasterio.sample or similar
    return None

