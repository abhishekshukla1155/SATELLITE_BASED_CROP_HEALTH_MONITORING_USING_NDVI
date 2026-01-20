import numpy as np
import pandas as pd
from scipy.stats import linregress

def extract_features(data):
    """
    Extracts statistical features from NDVI time-series.
    Input: data (N_pixels, 6) - numpy array
    Output: features (N_pixels, N_features) - pandas DataFrame
    """
    df = pd.DataFrame(data, columns=[f'NDVI_M{i+1}' for i in range(data.shape[1])])
    
    # Statistical Features
    df['NDVI_mean'] = np.mean(data, axis=1)
    df['NDVI_std'] = np.std(data, axis=1)
    df['NDVI_max'] = np.max(data, axis=1)
    df['NDVI_min'] = np.min(data, axis=1)
    df['NDVI_range'] = df['NDVI_max'] - df['NDVI_min']
    
    # Peak Month (Argmax) + 1 to be 1-indexed
    df['NDVI_peak_month'] = np.argmax(data, axis=1) + 1
    
    # Slope (Linear Regression per pixel)
    # Vectorized least squares for slope:
    x = np.arange(data.shape[1])
    n = len(x)
    sum_x = np.sum(x)
    sum_x_sq = np.sum(x**2)
    # y = data (N, 6)
    sum_y = np.sum(data, axis=1)
    sum_xy = np.sum(data * x, axis=1)
    
    numerator = n * sum_xy - sum_x * sum_y
    denominator = n * sum_x_sq - sum_x**2
    # Add epsilon to avoid excessive precision errors if denominator is 0 (unlikely for fixed 6 months)
    slope = numerator / (denominator + 1e-9)
    
    df['NDVI_slope'] = slope
    
    return df
