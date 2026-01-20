import numpy as np
import pandas as pd
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config, data_loader, labeling, preprocessing

def main():
    print("Loading data for Label Generation...")
    # Load all data or a manageable chunk. 
    # For prototype/demo, we can load a smaller chunk if memory is an issue, 
    # but let's try to load enough to get good distribution.
    raw_data, profile = data_loader.load_ndvi_data(limit_rows=100) # Load subset for speed
    
    # Preprocess
    print("Preprocessing...")
    data_flat, _, mask = preprocessing.preprocess_data(raw_data)
    
    # Generate Weak Labels
    print("Applying Weak Supervision Rules...")
    labels = labeling.get_weak_labels(data_flat)
    
    # Filter out label -1 (if any, though we default to 0/1/2) 
    # If we had "unknown" class, we would handle it here.
    
    # Create DataFrame
    print("Creating Labeled Dataset...")
    df = pd.DataFrame(data_flat, columns=[f'NDVI_M{i+1}' for i in range(data_flat.shape[1])])
    df['label'] = labels
    
    # Save
    labels_dir = os.path.join(os.path.dirname(config.DATA_PATH), 'labels') # Assuming data/labels/ strucutre
    # Adjust path if needed. User said: data/labels/labeled_points.csv
    # Config DATA_PATH is likely .../data/ndvi_....tif
    # So we want .../data/labels/
    
    data_dir = os.path.dirname(config.DATA_PATH)
    labels_output_dir = os.path.join(data_dir, 'labels')
    
    if not os.path.exists(labels_output_dir):
        os.makedirs(labels_output_dir)
        
    output_path = os.path.join(labels_output_dir, "labeled_points.csv")
    df.to_csv(output_path, index=False)
    print(f"Labeled points saved to {output_path}")
    print(df['label'].value_counts())
    
    # Optional: Save a subsample for visual inspection or quicker training debugging
    sample_path = os.path.join(labels_output_dir, "labeled_points_sample.csv")
    df.sample(n=min(10000, len(df)), random_state=42).to_csv(sample_path, index=False)
    print(f"Sample saved to {sample_path}")

if __name__ == "__main__":
    main()
