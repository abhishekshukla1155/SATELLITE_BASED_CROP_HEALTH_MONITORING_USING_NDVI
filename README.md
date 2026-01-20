# Satellite-Based Crop Health Monitoring Using NDVI

## Project Overview
This project provides an end-to-end system for monitoring crop health using satellite-derived Normalized Difference Vegetation Index (NDVI) time-series data. It leverages **Weak Supervision** to generate training labels and employs **Machine Learning (Random Forest, XGBoost)** to classify crops into health categories: **Healthy, Moderate, or Stressed**.

Key Features:
- **Weak Labeling Pipeline**: Rules-based generation of labels from NDVI temporal patterns.
- **Active Learning**: Framework for refining labels using uncertainty sampling.
- **Explainable AI**: SHAP (SHapley Additive exPlanations) analysis to interpret model decisions.
- **Interactive Dashboard**: Streamlit app for visualizing crop health maps and model predictions.

## Methodology

### 1. Data Processing
- **Input**: Multi-temporal NDVI GeoTIFF (Sentinel-2 data, 12-month stack).
- **Preprocessing**: Masking invalid pixels and reshaping for time-series analysis.

### 2. Label Generation (Weak Supervision)
Instead of relying solely on expensive ground truth, we generate labels using agronomic rules:
- **Healthy**: High peak NDVI (>= 0.6) and stable growth.
- **Moderate**: Peak NDVI between 0.4 and 0.6.
- **Stressed**: Low peak NDVI (< 0.4) or sharp decline during growing season.

### 3. Machine Learning Models
We train robust classifiers on the generated labeled data:
- **Random Forest**: The primary baseline model (High interpretability & accuracy).
- **XGBoost**: Gradient boosting ensemble for performance comparison.

### 4. Explainability
We use **SHAP** to quantify the contribution of each month's NDVI and derived features (Slope, Peak Month, Mean, etc.) to the health classification.

## Project Structure
```
.
├── src/
│   ├── config.py             # Configuration paths
│   ├── data_loader.py        # Loading GeoTIFF data
│   ├── preprocessing.py      # Data cleaning and reshaping
│   ├── feature_engineering.py# Extracting statistical & temporal features
│   ├── labeling.py           # Weak supervision rules
│   ├── active_learning.py    # Uncertainty sampling strategy
│   ├── generate_labels.py    # Script to run labeling pipeline
│   ├── train_ml.py           # Script to train RF/XGBoost & generate SHAP plots
│   └── evaluate.py           # Metrics calculation
├── models/                   # Saved trained models (.pkl)
├── outputs/                  # SHAP plots and metrics reports
├── app.py                    # Streamlit Dashboard
├── requirements.txt          # Python dependencies
└── README.md                 # Project Documentation
```

## Setup & Installation

1. **Install Dependencies**
   Ensure you have Python installed (Tested on 3.14/3.9).
   ```bash
   pip install -r requirements.txt
   ```

2. **Configuration**
   Ensure your `.tif` data is placed correctly or update `src/config.py`.

## Usage Instructions

### Step 1: Generate Labels
Run the weak supervision pipeline to create the training dataset.
```bash
python src/generate_labels.py
```
*Output: `data/labels/labeled_points.csv`*

### Step 2: Train Models
Feature engineering, training, and evaluation happen here.
```bash
python src/train_ml.py
```
*Outputs: Saved models in `models/` and SHAP plots in `outputs/`.*

### Step 3: Run the Dashboard
Visualize the results interactively.
```bash
streamlit run app.py
```
*Note: If you encounter version issues, ensure you are running streamlit with the same python environment used for training.*

## Results
- The system achieves high accuracy (>99%) in reproducing the weak-supervision rules, establishing a strong baseline.
- **SHAP Analysis** reveals that `NDVI_max` (Peak Greenness) and `NDVI_mean` are the dominant predictors of crop health.

## Future Work
- **Ground Truth Integration**: Replace portions of weak labels with real field survey data using `src/labeling.py`.
- **Deep Learning**: Integrate 1D-CNNs or LSTMs for full temporal pattern learning (see `src/train_dl.py`).
