import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, "ndvi_6_months_2024-0000000000-0000000000.tif")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

# Data config
BANDS = ["NDVI_M2", "NDVI_M3", "NDVI_M6", "NDVI_M7", "NDVI_M8", "NDVI_M9"]
CLASSES = {
    0: "Stressed / No Vegetation", 
    1: "Moderate Health",
    2: "Healthy"
}

# Training config
SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
