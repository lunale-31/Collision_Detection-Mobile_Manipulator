import os
import glob
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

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
    match = re.search(r'Data_(\d+)_(\d+)_(\d+)kg_(.*)\.csv', os.path.basename(f))
    if match:
        pendant_speed = int(match.group(1))
        joints_speed = int(match.group(2))
        weight = int(match.group(3))
        object_status = "with object" if "withobject" in match.group(4).lower() else "without object"
        
        file_attributes.append({
            "pendant_speed": pendant_speed,
            "joints_speed": joints_speed,
            "weight": weight,
            "object_status": object_status,
            "cluster_label": "collision" if "withobject" in match.group(4).lower() else "no_collision"
        })
    else:
        file_attributes.append({
            "pendant_speed": np.nan,
            "joints_speed": np.nan,
            "weight": np.nan,
            "object_status": "unknown",
            "cluster_label": "unknown"
        })
        
    if "withobject" in f.lower():
        labels.append("collision")
    else:
        labels.append("no_collision")

# Convert the list of features into a NumPy array for scikit-learn.
X = np.array(data_list)
# Convert the list of attribute dictionaries into a pandas DataFrame.
attributes_df = pd.DataFrame(file_attributes)
# Convert the labels to a numerical format (0 and 1) for the classifier.
y = np.array([1 if l == "collision" else 0 for l in labels])

# Initialize the StandardScaler to normalize the data.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("\nExplained variance ratio for each principal component:")
for i, ratio in enumerate(pca.explained_variance_ratio_):
    print(f"  PCA{i+1}: {ratio:.2f} ({ratio*100:.1f}%)")
print(f"  Total explained variance: {pca.explained_variance_ratio_.sum():.2f} ({pca.explained_variance_ratio_.sum()*100:.1f}%)")

components = pca.components_

kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(X_pca)
attributes_df['kmeans_cluster'] = clusters

# Plot 1: Unsupervised Clustering based on K-means results.
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=attributes_df['kmeans_cluster'], cmap="viridis", s=100)
for i, label in enumerate(attributes_df['cluster_label']):
    plt.text(X_pca[i,0]+0.02, X_pca[i,1]+0.02, label, fontsize=9)
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.title("Torque Data Clustering (Unsupervised)")
plt.colorbar(label="Cluster ID")
plt.show()

# Plot 2: Scatter plot colored by Pendant Speed with simplified labels.
plt.figure(figsize=(8, 6))
scatter2 = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=attributes_df['pendant_speed'], cmap="inferno", s=100)
for i, p_speed in enumerate(attributes_df['pendant_speed']):
    plt.text(X_pca[i, 0] + 0.02, X_pca[i, 1] + 0.02, f"P:{p_speed}", fontsize=8)
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.title("Torque Data Colored by Pendant Speed (RPM) with Labels")
plt.colorbar(scatter2, label="Pendant Speed")
plt.show()

# Plot 3: Scatter plot colored by Object Weight with simplified labels.
plt.figure(figsize=(8, 6))
scatter3 = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=attributes_df['weight'], cmap="cividis", s=100)
for i, weight in enumerate(attributes_df['weight']):
    plt.text(X_pca[i, 0] + 0.02, X_pca[i, 1] + 0.02, f"W:{weight}kg", fontsize=8)
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.title("Torque Data Colored by Object Weight (kg) with Labels")
plt.colorbar(scatter3, label="Object Weight")
plt.show()

# Plot feature contributions to PCA1 and PCA2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

ax1.barh(feature_names, components[0], color='skyblue')
ax1.set_title("Feature Contribution to PCA1")
ax1.set_xlabel("Weight")
ax1.set_ylabel("Feature")
ax1.set_xlim(-0.5, 0.5)
ax1.axvline(0, color='black', linewidth=0.5)
ax1.grid(axis='x', linestyle='--', alpha=0.6)

ax2.barh(feature_names, components[1], color='lightcoral')
ax2.set_title("Feature Contribution to PCA2")
ax2.set_xlabel("Weight")
ax2.set_ylabel("Feature")
ax2.set_xlim(-0.5, 0.5)
ax2.axvline(0, color='black', linewidth=0.5)
ax2.grid(axis='x', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()

# Supervised Learning with Logistic Regression
print("\n--- Training Logistic Regression Model ---")

# Split the data into training and testing sets.
# The `y` vector is the target (collision vs. no_collision).
# `test_size=0.2` means 20% of the data will be used for testing.
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# Initialize the Logistic Regression model.
model = LogisticRegression()

# Train the model on the training data.
model.fit(X_train, y_train)

# Make predictions on the unseen test data.
y_pred = model.predict(X_test)

# Print the evaluation metrics.
print("\nModel Evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["no_collision", "collision"]))
