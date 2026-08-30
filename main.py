import os
import glob
import re # Import the regular expression library
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Set the path to the folder containing your CSV files.
folder_path = "Torque data"
# Use glob to find all files ending with .csv in the specified folder.
file_paths = glob.glob(os.path.join(folder_path, "*.csv"))

# Print the number of files found to confirm the script is reading them correctly.
print(f"Found {len(file_paths)} CSV files")

# Initialize empty lists to store the extracted data, labels, and file attributes.
data_list = []
labels = []
feature_names = []
file_attributes = []

# Generate a list of feature names to use for plotting and analysis.
# This makes it easy to know which value corresponds to which feature.
joint_names = [f"joint{i+1}" for i in range(6)]
stat_features = ["mean", "std", "min", "max"]
for j_name in joint_names:
    for s_feat in stat_features:
        feature_names.append(f"{j_name}_{s_feat}")

# Loop through each CSV file found in the folder.
for f in file_paths:
    # Read the CSV file into a pandas DataFrame.
    df = pd.read_csv(f)
    
    # Drop the 'timestamp_ms' column, as it's not needed for feature extraction.
    torques = df.drop(columns=["timestamp_ms"])
    
    # Extract four statistical features (mean, std, min, max) for each of the 6 joint torque columns.
    features = []
    for col in torques.columns:
        features.extend([
            torques[col].mean(),
            torques[col].std(),
            torques[col].min(),
            torques[col].max()
        ])
    
    # Append the list of 24 features to our main data list.
    data_list.append(features)
    
    # Use regular expressions to extract attributes from the filename.
    # The pattern looks for numbers (d+), "kg", and "withobject" or other text.
    match = re.search(r'Data_(\d+)_(\d+)_(\d+)kg_(.*)\.csv', os.path.basename(f))
    if match:
        pendant_speed = int(match.group(1))
        joints_speed = int(match.group(2))
        weight = int(match.group(3))
        # Determine if the trial was with or without an object based on the filename.
        object_status = "with object" if "withobject" in match.group(4).lower() else "without object"
        
        # Store all extracted attributes in a dictionary for this data point.
        file_attributes.append({
            "pendant_speed": pendant_speed,
            "joints_speed": joints_speed,
            "weight": weight,
            "object_status": object_status,
            "cluster_label": "collision" if "withobject" in match.group(4).lower() else "no_collision"
        })
    else:
        # Handle cases where the filename does not match the expected pattern.
        file_attributes.append({
            "pendant_speed": np.nan,
            "joints_speed": np.nan,
            "weight": np.nan,
            "object_status": "unknown",
            "cluster_label": "unknown"
        })
        
    # The original label generation is still here for historical reasons.
    if "withobject" in f.lower():
        labels.append("collision")
    else:
        labels.append("no_collision")

# Convert the list of features into a NumPy array for scikit-learn.
X = np.array(data_list)
# Convert the list of attribute dictionaries into a pandas DataFrame.
attributes_df = pd.DataFrame(file_attributes)

# Initialize the StandardScaler to normalize the data. This is crucial for PCA
# and K-means, as they are sensitive to the scale of features.
scaler = StandardScaler()
# Fit the scaler to the data and then transform it.
X_scaled = scaler.fit_transform(X)

# Initialize PCA to reduce the data from 24 dimensions down to 2 components.
pca = PCA(n_components=2)
# Fit PCA to the scaled data and transform the data.
X_pca = pca.fit_transform(X_scaled)

# Print the explained variance ratio. This tells us how much of the original data's
# variance is captured by PCA1 and PCA2. A higher value means the 2 components
# are a better representation of the original 24 features.
print("\nExplained variance ratio for each principal component:")
for i, ratio in enumerate(pca.explained_variance_ratio_):
    print(f"  PCA{i+1}: {ratio:.2f} ({ratio*100:.1f}%)")
print(f"  Total explained variance: {pca.explained_variance_ratio_.sum():.2f} ({pca.explained_variance_ratio_.sum()*100:.1f}%)")

# Get the principal components (also known as loadings). This is a matrix
# that shows the weight or contribution of each original feature to the new
# principal components.
components = pca.components_

# Initialize KMeans with 2 clusters, as we have two expected groups ("collision" and "no_collision").
kmeans = KMeans(n_clusters=2, random_state=42)
# Fit the model and predict the cluster for each data point.
clusters = kmeans.fit_predict(X_pca)
# Add the K-means cluster IDs to our attributes DataFrame.
attributes_df['kmeans_cluster'] = clusters

# Plot 1: Unsupervised Clustering based on K-means results.
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=attributes_df['kmeans_cluster'], cmap="viridis", s=100)
# Label each point with its "collision" or "no_collision" status from the filename.
for i, label in enumerate(attributes_df['cluster_label']):
    plt.text(X_pca[i,0]+0.02, X_pca[i,1]+0.02, label, fontsize=9)
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.title("Torque Data Clustering (Unsupervised)")
plt.colorbar(label="Cluster ID")
plt.show()

# Plot 2: Scatter plot colored by Pendant Speed.
plt.figure(figsize=(8, 6))
scatter2 = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=attributes_df['pendant_speed'], cmap="inferno", s=100)
# Label each point with only the "P" for pendant speed.
for i, p_speed in enumerate(attributes_df['pendant_speed']):
    plt.text(X_pca[i, 0] + 0.02, X_pca[i, 1] + 0.02, f"P:{p_speed}", fontsize=8)
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.title("Torque Data Colored by Pendant Speed (RPM) with Labels")
plt.colorbar(scatter2, label="Pendant Speed")
plt.show()

# Plot 3: Scatter plot colored by Object Weight.
plt.figure(figsize=(8, 6))
scatter3 = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=attributes_df['weight'], cmap="cividis", s=100)
# Label each point with only the "W" for weight.
for i, weight in enumerate(attributes_df['weight']):
    plt.text(X_pca[i, 0] + 0.02, X_pca[i, 1] + 0.02, f"W:{weight}kg", fontsize=8)
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.title("Torque Data Colored by Object Weight (kg) with Labels")
plt.colorbar(scatter3, label="Object Weight")
plt.show()

# Create a figure with two subplots side-by-side to compare PCA1 and PCA2 loadings.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Plot the loadings for PCA1 as a horizontal bar chart.
ax1.barh(feature_names, components[0], color='skyblue')
ax1.set_title("Feature Contribution to PCA1")
ax1.set_xlabel("Weight")
ax1.set_ylabel("Feature")
ax1.set_xlim(-0.5, 0.5) # Set a fixed x-axis for comparison
ax1.axvline(0, color='black', linewidth=0.5) # Add a line at x=0 for clarity
ax1.grid(axis='x', linestyle='--', alpha=0.6)

# Plot the loadings for PCA2 as a horizontal bar chart.
ax2.barh(feature_names, components[1], color='lightcoral')
ax2.set_title("Feature Contribution to PCA2")
ax2.set_xlabel("Weight")
ax2.set_ylabel("Feature")
ax2.set_xlim(-0.5, 0.5) # Set a fixed x-axis for comparison
ax2.axvline(0, color='black', linewidth=0.5) # Add a line at x=0 for clarity
ax2.grid(axis='x', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()

# Define a helper function to print the top N most important features for a component.
def print_top_features(component, component_name, n=5):
    """
    Helper function to print the top N features based on their absolute weight.
    This provides a clear, textual summary of the most influential features.
    """
    # Calculate the absolute value of weights to find the magnitude of contribution.
    abs_weights = np.abs(component)
    # Get the indices of features sorted by their absolute weight in descending order.
    sorted_indices = np.argsort(abs_weights)[::-1]
    print(f"\nTop {n} features contributing to {component_name}:")
    # Loop through the top N indices and print the feature name and its weight.
    for i in range(n):
        idx = sorted_indices[i]
        feature_name = feature_names[idx]
        weight = component[idx]
        print(f"  - {feature_name}: {weight:.4f} (Weight)")

# Call the helper function to print the top features for PCA1 and PCA2.
print_top_features(components[0], "PCA1")
print_top_features(components[1], "PCA2")
