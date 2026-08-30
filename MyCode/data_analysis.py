import os
import glob
import re 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
from sklearn.model_selection import cross_val_score
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from scipy.stats import kurtosis

# 1. Load all CSV files in folder and extract features

# Set the path to the folder containing your CSV files.
folder_path = "Torque data"

# Use glob to find all files ending with .csv in the specified folder.
file_paths = glob.glob(os.path.join(folder_path, "*.csv"))

print(f"Found {len(file_paths)} CSV files")

data_list = [] # Our features
labels = []
feature_names = []
file_attributes = [] # Speeds, weight, labels of each csv file

# Generate a list of feature names to use for plotting and analysis.
joint_names = [f"joint{i+1}" for i in range(6)]
stat_features = ["max", "outliers"]
for j_name in joint_names:
    for s_feat in stat_features:
        feature_names.append(f"{j_name}_{s_feat}")

# Loop through each CSV file found in the folder.
for f in file_paths:

    df = pd.read_csv(f)
    torques = df.drop(columns=["timestamp_ms"])
    
    features = []
    for col in torques.columns:

        features.extend([
            torques[col].max(),
            kurtosis(torques[col]) # Kurtosis = high when there are outliers in low variance signal (for our case outlier = collision moment or when the arm switches its direction of movement)
        ])
    
    data_list.append(features)
    
    # Use regular expressions to extract attributes from the filename.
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
        
    # The label generation.
    if "withobject" in f.lower():
        labels.append("collision")
    else:
        labels.append("no_collision")

# Convert the list of features into a NumPy array for scikit-learn.
X = np.array(data_list)
# Convert the list of attribute dictionaries into a pandas DataFrame.
attributes_df = pd.DataFrame(file_attributes)

# 2. Normalize features

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. PCA for visualization and analysis

# Reduce the data from 24 dimensions down to 2 components.
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Print the explained variance ratio. This tells us how much of the original data's
# variance is captured by PCA1 and PCA2. A higher value means the 2 components
# are a better representation of the original features.
print("\nExplained variance ratio for each principal component:")
for i, ratio in enumerate(pca.explained_variance_ratio_):
    print(f"  PCA{i+1}: {ratio:.2f} ({ratio*100:.1f}%)")
print(f"  Total explained variance: {pca.explained_variance_ratio_.sum():.2f} ({pca.explained_variance_ratio_.sum()*100:.1f}%)")

# 4. K-means clustering

kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(X_pca)

# Add the K-means cluster IDs to our attributes DataFrame.
attributes_df['kmeans_cluster'] = clusters

# 5. Plots and visualization

# Plot 1: PCA plot colored by collision vs no-collision (ground truth)
plt.figure(figsize=(8,6))

color_map = {
    "collision": "red",
    "no_collision": "blue"
}

colors = [color_map[label] for label in attributes_df['cluster_label']]

plt.scatter(X_pca[:,0], X_pca[:,1], c=colors, s=100)

# Label each point with its "collision" or "no_collision" status from the filename.
for i, label in enumerate(attributes_df['cluster_label']):
    plt.text(X_pca[i,0]+0.02, X_pca[i,1]+0.02, label, fontsize=9)

plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.title("Torque Data PCA (Collision vs No Collision)")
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

# 6. Random Forest feature importance for collision detection

# label encoder fix collision as 1 and no collision as 0
y = LabelEncoder().fit_transform(labels)

rf = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    class_weight="balanced"
)

# Fit RF
rf.fit(X_scaled, y)

# Predict
y_pred = rf.predict(X_scaled)

# Classification report
print(classification_report(y, y_pred, target_names=["no_collision", "collision"]))

# Confusion matrix
cm = confusion_matrix(y, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["no_collision", "collision"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# Feature Importance
importances = rf.feature_importances_
feature_names_rf = feature_names
forest_importances = pd.Series(importances, index=feature_names_rf)
top_importances = forest_importances.sort_values(ascending=False).head(15)

for feature, importance in top_importances.items():
    print(f"Feature: {feature}, Importance: {importance:.4f}")

plt.figure(figsize=(10, 8))
sns.barplot(x=top_importances.values, y=top_importances.index)
plt.xlabel('Mean Decrease in Impurity')
plt.ylabel('Features')
plt.tight_layout()
plt.show()

# y_shuffled = shuffle(y, random_state=42)
# scores = cross_val_score(rf, X_scaled, y_shuffled, cv=5)
# print("Shuffled-label accuracy:", scores.mean())

# EXTRA: Random Forest Decision Boundary (2D)

# 1. Train a RF model ONLY on the 2 PCA components for visualization
rf_viz = RandomForestClassifier(n_estimators=100, random_state=42)
rf_viz.fit(X_pca, y)

# 2. Create a "Mesh Grid" (a fine net of points covering the plot area)
# We add some margin (+/- 1) so points aren't cut off at the edge
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
h = 0.02  # Step size of the mesh (lower = smoother but slower)

xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

# 3. Ask the model to predict every single point on that grid
Z = rf_viz.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# 4. Plot the contours and the original points
plt.figure(figsize=(10, 8))

# Draw the boundary (Contour regions)
plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)

# Draw the original data points on top
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, 
                      cmap=plt.cm.coolwarm, edgecolors='k', s=100)

plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.title('Random Forest Decision Boundary (PCA Projection)')

# Add a custom legend
handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='Collision'),
           plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='No Collision')]
plt.legend(handles=handles, loc='best')

plt.show()
