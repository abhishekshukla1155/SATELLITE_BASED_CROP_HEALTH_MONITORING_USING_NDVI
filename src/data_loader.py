import rasterio
import numpy as np
import src.config as config

def load_ndvi_data(limit_rows=None):
    """
    Loads the NDVI GeoTIFF data.
    
    Args:
        limit_rows (int, optional): If provided, reads only the top N rows (for testing/memory constraints).
        
    Returns:
        np.array: A numpy array of shape (Height, Width, Bands) or (Pixels, Bands) if flattened.
        profile: The rasterio profile of the source file.
    """
    with rasterio.open(config.DATA_PATH) as src:
        profile = src.profile
        model_data = src.read()  # Shape: (Bands, Height, Width)
        
        # Transpose to (Height, Width, Bands) for easier pixel-wise processing
        data_transposed = np.moveaxis(model_data, 0, -1)
        
        if limit_rows:
            data_transposed = data_transposed[:limit_rows, :, :]
            
        print(f"Data loaded with shape: {data_transposed.shape}")
        return data_transposed, profile
