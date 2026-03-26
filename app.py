import streamlit as st
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import os
import sys
import joblib
import pandas as pd
from io import BytesIO

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src import config, preprocessing, feature_engineering

# --- Page Config ---
st.set_page_config(
    page_title="Crop Health - Satellite Monitoring",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3.5em;
        background-color: #2e7d32;
        color: white;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #1b5e20;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .plot-container {
        border: 1px solid #e1e4e8;
        border-radius: 12px;
        padding: 15px;
        background-color: white;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    h1, h2, h3 {
        color: #1b5e20;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Utility Functions ---

@st.cache_data
def load_data(rows_to_load):
    """Loads a chunk of GeoTIFF data using rasterio."""
    try:
        with rasterio.open(config.DATA_PATH) as src:
            # Read a specific window to save memory and time
            data = src.read(window=((0, rows_to_load), (0, src.width)))
            # Reorder from (Bands, H, W) to (H, W, Bands) for pixel-wise processing
            data = np.moveaxis(data, 0, -1)
            return data, src.profile
    except Exception as e:
        st.error(f"❌ Error loading GeoTIFF: {e}")
        return None, None

def plot_ndvi_preview(data):
    """Displays the first three NDVI bands in a clean side-by-side layout."""
    st.subheader("📡 Temporal NDVI Band Preview")
    st.markdown("Visualizing initial, peak, and late-season growth stages.")
    
    cols = st.columns(3)
    titles = ["Initial Growth (Band 1)", "Peak Growth (Band 2)", "Late Season (Band 3)"]
    
    for i in range(min(3, data.shape[2])):
        with cols[i]:
            fig, ax = plt.subplots(figsize=(6, 5))
            # aspect='auto' helps maintain fill, but we use proper figsize
            im = ax.imshow(data[:, :, i], cmap='RdYlGn', aspect='auto')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(titles[i], fontsize=12, fontweight='bold')
            ax.axis('off')
            st.pyplot(fig, width="stretch")
            plt.close(fig)

def plot_health_map(pred_map):
    """Renders the crop health classification with a custom colormap and legend."""
    st.subheader("🎯 Intelligence-Driven Crop Health Status")
    
    # Custom Palette: 
    # -1: Dark (Background)
    # 0: Red (Stressed)
    # 1: Gold (Moderate)
    # 2: ForestGreen (Healthy)
    colors = ['#1a1a1a', '#e53935', '#ffb300', '#2e7d32']
    cmap = ListedColormap(colors)
    
    # Large, clear figure
    fig, ax = plt.subplots(figsize=(14, 7))
    # pred_map values are -1 to 2 -> Shift to 0 to 3 for colormap index
    im = ax.imshow(pred_map + 1, cmap=cmap, vmin=0, vmax=3, aspect='auto')
    
    # Elegant Legend
    labels = {
        'Background / No Data': '#1a1a1a',
        'Stressed (At Risk)': '#e53935',
        'Moderate (Stable)': '#ffb300',
        'Healthy (Optimal)': '#2e7d32'
    }
    patches = [mpatches.Patch(color=c, label=l) for l, c in labels.items()]
    ax.legend(handles=patches, loc='center left', bbox_to_anchor=(1, 0.5), 
              frameon=False, fontsize=12)
    
    ax.set_title("Classified Crop Health Map", fontsize=16, pad=20, fontweight='bold')
    ax.axis('off')
    
    # Display in streamlit
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    return fig

def get_download_image(fig):
    """Converts a matplotlib figure to a downloadable memory buffer."""
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight', dpi=150)
    return buf.getvalue()

# --- Application Main Entry ---

def main():
    # Sidebar
    st.sidebar.image("https://img.icons8.com/fluency/96/000000/earth-planet.png", width=70)
    st.sidebar.title("Agri-Sentinel Dashboard")
    st.sidebar.markdown("Powered by **Remote Sensing & ML**")
    st.sidebar.markdown("---")
    
    st.sidebar.header("🕹️ Controls")
    scan_depth = st.sidebar.slider("Sampling Density (Rows)", 100, 2000, 500, step=100)
    
    st.sidebar.markdown("---")
    st.sidebar.header("📑 Project Details")
    st.sidebar.info(
        "**Input:** 6-Band NDVI Stack\n\n"
        "**Model:** Random Forest (RF)\n\n"
        "**Output:** 3 Health Classes"
    )

    # Main Header
    st.title("🛰️ Satellite Crop Health Monitoring")
    st.markdown("Developed specifically for **Precision Agricultural Analytics** using NDVI time-series.")
    st.write("---")

    if st.sidebar.button("Run Analytics Pipeline"):
        with st.spinner("⚡ Processing satellite data chunk..."):
            data, profile = load_data(scan_depth)
            
            if data is not None:
                # Use Tabs for a professional, non-cluttered UI
                tab_viz, tab_ml, tab_stats = st.tabs([
                    "🌈 Visual Inspection", 
                    "🧠 Health Classification", 
                    "📊 Performance Metrics"
                ])
                
                with tab_viz:
                    plot_ndvi_preview(data)
                    st.divider()
                    st.write(f"**Spatial Extent:** {data.shape[0]}x{data.shape[1]} pixels | **Spectral Bands:** {data.shape[2]}")

                with tab_ml:
                    model_path = os.path.join(config.MODEL_DIR, "randomforest_model_v1.1.pkl")
                    
                    if os.path.exists(model_path):
                        try:
                            # Handle potential version mismatch warnings
                            import warnings
                            with warnings.catch_warnings(record=True) as w:
                                rf = joblib.load(model_path)
                                if len(w) > 0 and "InconsistentVersionWarning" in str(w[-1].message):
                                    st.warning(f"⚠️ Model Version Mismatch: {w[-1].message}. Consider retraining the model in this environment.")
                        except Exception as e:
                            st.error(f"❌ Failed to load model: {e}")
                            st.info("💡 Try running the training script again in this environment: `python src/train_ml.py`")
                            st.stop()
                            
                        h, w, c = data.shape
                        flat_data = data.reshape(-1, c)
                        
                        # Handle NaNs
                        mask = np.isfinite(flat_data).all(axis=1)
                        valid_pixels = flat_data[mask]
                        
                        if len(valid_pixels) > 0:
                            # Local Feature Engineering
                            valid_feat = feature_engineering.extract_features(valid_pixels)
                            valid_raw_df = pd.DataFrame(valid_pixels, columns=[f'NDVI_M{i+1}' for i in range(c)])
                            X_input = pd.concat([valid_raw_df, valid_feat], axis=1).values
                            
                            # Prediction
                            preds = rf.predict(X_input)
                            
                            # Reconstruct Full Map
                            health_map = np.full(h * w, -1)
                            health_map[mask] = preds
                            health_map = health_map.reshape(h, w)
                            
                            # Plot
                            map_fig = plot_health_map(health_map)
                            
                            # Action Items
                            st.write("---")
                            col_dl, col_blank = st.columns([1, 3])
                            with col_dl:
                                st.download_button(
                                    label="📥 Download Map (High-Res)",
                                    data=get_download_image(map_fig),
                                    file_name=f"crop_health_analysis_{scan_depth}.png",
                                    mime="image/png"
                                )
                        else:
                            st.warning("⚠️ No valid vegetative pixels detected in this scan.")
                    else:
                        st.error("📉 Classifier missing. Please run the training script first.")

                with tab_stats:
                    st.subheader("Model Performance Indicators")
                    m_path = os.path.join(config.OUTPUT_DIR, "metrics_report.json")
                    if os.path.exists(m_path):
                        import json
                        with open(m_path, 'r') as f:
                            metrics = json.load(f)
                        
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Selected Model", metrics.get("best_model", "RF"))
                        m2.metric("Overall Accuracy", f"{metrics['test_report']['accuracy']:.2%}")
                        m3.metric("F1-Score (Weighted)", f"{metrics['test_report']['weighted avg']['f1-score']:.3f}")
                        
                        st.write("---")
                        st.markdown("### Feature Importance (SHAP Global)")
                        # Embed SHAP summary if exists
                        shap_path = os.path.join(config.OUTPUT_DIR, "shap_summary_bar.png")
                        if os.path.exists(shap_path):
                            st.image(shap_path, caption="SHAP Values indicating predictor impact.")
                    else:
                        st.info("💡 Metrics are available after model training is completed.")
            
    else:
        # Landing State
        st.info("👈 Use the controls in the sidebar to select scan depth and run the pipeline.")
        
        # Professional Infographic-style text
        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.markdown("### 🛰️ Remote Sensing")
            st.caption("Leveraging multi-temporal NDVI stacks to capture crop phenology.")
        with col_info2:
            st.markdown("### 🦾 ML Analytics")
            st.caption("Classifying health status using advanced Random Forest ensembles.")
        with col_info3:
            st.markdown("### 📈 Explainability")
            st.caption("Interpretable results powered by SHAP (Shapley Additive Explanations).")

if __name__ == "__main__":
    main()
