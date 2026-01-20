import rasterio
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config

def inspect_data():
    try:
        with rasterio.open(config.DATA_PATH) as src:
            print("--- GeoTIFF Metadata ---")
            print(f"Driver: {src.driver}")
            print(f"Width: {src.width}, Height: {src.height}")
            print(f"Count (Bands): {src.count}")
            print(f"Dtypes: {src.dtypes}")
            print(f"CRS: {src.crs}")
            print(f"Transform: {src.transform}")
            print(f"Block shapes: {src.block_shapes}")
            
            # Estimate memory usage for full load
            # width * height * bands * bytes_per_pixel
            dtype_size = np.dtype(src.dtypes[0]).itemsize
            total_pixels = src.width * src.height * src.count
            size_gb = (total_pixels * dtype_size) / (1024**3)
            print(f"Estimated Uncompressed Size: {size_gb:.2f} GB")

    except Exception as e:
        print(f"Error inspecting data: {e}")

if __name__ == "__main__":
    import numpy as np # Need numpy for size calc
    inspect_data()
