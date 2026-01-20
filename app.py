import streamlit as st
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import joblib

# Add project root
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src import config, preprocessing

st.set_page_config(page_title="Crop Health Monitoring", layout="wide")

st.title("Satellite-Based Crop Health Monitoring")
st.markdown("## NDVI Analysis & Classification")

# Sidebar
st.sidebar.header("Controls")
rows_to_load = st.sidebar.slider("Rows to load (Preview)", 100, 2000, 500)

@st.cache_data
def load_and_process_data(rows):
    with rasterio.open(config.DATA_PATH) as src:
        data = src.read(window=((0, rows), (0, src.width)))
        # Transpose to H, W, Bands
        data = np.moveaxis(data, 0, -1)
    return data

if st.button("Load Data"):
    with st.spinner("Loading GeoTIFF..."):
        try:
            data = load_and_process_data(rows_to_load)
            st.success(f"Loaded data chunk: {data.shape}")
            
            # Show NDVI bands
            st.subheader("Raw NDVI Bands (First 3)")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(data[:, :, 0], caption="Band 1", clamp=True)
            with col2:
                st.image(data[:, :, 1], caption="Band 2", clamp=True)
            with col3:
                st.image(data[:, :, 2], caption="Band 3", clamp=True)
                
            # Run prediction if model exists
            model_path = os.path.join(config.MODEL_DIR, "randomforest_model_v1.1.pkl")
            if os.path.exists(model_path):
                st.subheader("Crop Health Classification")
                rf = joblib.load(model_path)
                
                # Preprocess
                h, w, c = data.shape
                flat_data = data.reshape(-1, c)
                
                # Feature Engineering on the fly?
                # The model expects features: Raw + Engineered.
                # data is Raw (N, 6).
                # We need to compute Engineered features.
                from src import feature_engineering
                
                # We need to extract features for the whole chunk
                # CAUTION: feature_engineering.extract_features takes (N, 6)
                # Ensure data shape matches what we expect (12 months or 6?)
                # config.DATA_PATH has 6 months? 
                # src/feature_engineering says "Input: data (N_pixels, 6)"
                # OK.
                
                # We need to call feature extraction
                # But we also need to handle NaN logic first.
                
                mask = np.isfinite(flat_data).all(axis=1)
                
                # Create full feature set only for valid pixels to save time?
                # Or compute for all then filter? 
                # Computing for all is easier if shape maintained.
                # However, extracting features on NaN might warn/error.
                # Let's subset valid data first.
                
                valid_raw = flat_data[mask]
                
                if len(valid_raw) > 0:
                    # Feature Eng
                    valid_feat_df = feature_engineering.extract_features(valid_raw)
                    # Concat Raw + Features
                    # dataframe for model
                    import pandas as pd
                    valid_raw_df = pd.DataFrame(valid_raw, columns=[f'NDVI_M{i+1}' for i in range(valid_raw.shape[1])])
                    X_valid = pd.concat([valid_raw_df, valid_feat_df], axis=1).values
                    
                    preds = rf.predict(X_valid)
                    
                    # Reconstruct image
                    # Create a blank image with invalid value (e.g. 0 or -1)
                    # Our classes are 0, 1, 2. So let's initialize with -1
                    pred_map = np.full(h * w, -1)
                    # Fill valid spots
                    # We need the indices of valid spots. 
                    # Where mask is True, we put preds.
                    pred_map[mask] = preds
                    pred_map = pred_map.reshape(h, w)
                    
                    # Plot
                    fig, ax = plt.subplots(figsize=(10, 5))
                    # Use a colormap: 0=Red (Stressed), 1=Yellow (Moderate), 2=Green (Healthy)
                    # We also have -1 for background.
                    from matplotlib.colors import ListedColormap
                    cmap = ListedColormap(['black', 'red', 'yellow', 'green'])
                    # Shift values to 0,1,2,3 for cmap
                    cax = ax.imshow(pred_map + 1, cmap=cmap, vmin=0, vmax=3)
                    plt.colorbar(cax, ticks=[0, 1, 2, 3], label='Class (Bg, Stressed, Mod, Healthy)')
                    st.pyplot(fig)
                    
                    st.info("Black: Background/NaN | Red: Stressed | Yellow: Moderate | Green: Healthy")
                else:
                    st.warning("No valid pixels found in this chunk.")
            else:
                st.warning(f"Model not found at {model_path}. Please train models first.")
                
        except Exception as e:
            st.error(f"Error: {e}")

st.markdown("---")
st.markdown("### Model Performance")
# Display static metrics if available or load from file
metrics_path = os.path.join(config.OUTPUT_DIR, "metrics_report.json")
if os.path.exists(metrics_path):
    with open(metrics_path, 'r') as f:
        st.json(f.read())
else:
    st.write("Run training to see metrics.")
