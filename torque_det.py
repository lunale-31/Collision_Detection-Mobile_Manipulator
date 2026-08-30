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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import DecisionBoundaryDisplay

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

print("\n--- Training Random Forest Model ---")

# Split the data into training and testing sets.
# The `y` vector is the target (collision vs. no_collision).
# `test_size=0.2` means 20% of the data will be used for testing.
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# Initialize the Random Forest Classifier model.
# `n_estimators` is the number of trees in the forest.
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model on the training data.
model.fit(X_train, y_train)

# Make predictions on the unseen test data.
y_pred = model.predict(X_test)

# Print the evaluation metrics.
print("\nModel Evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["no_collision", "collision"]))

print("\n--- Visualizing a Decision Boundary as a 'Torque Limit' ---")
# Use the PCA-transformed data for plotting.
X_plot = X_pca
y_plot = y

# Train a simple, linear Logistic Regression model for visualization.
# This model will find a straight line boundary to separate the classes.
# The `C` parameter is set to 1.0 for this example.
boundary_model = LogisticRegression(C=1.0, random_state=42)
boundary_model.fit(X_plot, y_plot)

# Create a figure for the plot.
plt.figure(figsize=(10, 8))

# Plot the decision boundary.
disp = DecisionBoundaryDisplay.from_estimator(
    boundary_model,
    X_plot,
    response_method="predict",
    plot_method="pcolormesh",
    alpha=0.3,
    cmap=plt.cm.viridis,
    ax=plt.gca()
)

# Plot the data points.
scatter_plot = plt.scatter(X_plot[:, 0], X_plot[:, 1], c=y_plot, cmap=plt.cm.viridis, s=100, edgecolors='k')

# Add labels to the data points for better readability.
for i, label in enumerate(attributes_df['cluster_label']):
    plt.text(X_plot[i, 0] + 0.02, X_plot[i, 1] + 0.02, label, fontsize=9)

plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.title("Visualizing the 'Collision Limit' on PCA Plot")
plt.show()

print("\nThis plot shows a clear decision boundary. You can interpret this as a 'limit' in the PCA-transformed feature space. Any new data point that falls on the 'collision' side of the line would be classified as a collision.")
