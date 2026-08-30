import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import re
from sklearn.neighbors import KNeighborsClassifier


# Folder path
folder_path = r"D:\Masters\Lund\projects\Torque data\Torque data"
file_paths = glob.glob(os.path.join(folder_path, "*.csv"))
print("Number of CSV files found:", len(file_paths))

all_features = []
labels = []
attr_list = []

# Feature name reference
joints = ["joint1","joint2","joint3","joint4","joint5","joint6"]
stat_feats = ["mean","std","min","max"]
feature_names = [f"{j}_{s}" for j in joints for s in stat_feats]

# Loop through each file
for file in file_paths:
    df = pd.read_csv(file)
    
    if "timestamp_ms" in df.columns:
        df = df.drop(columns=["timestamp_ms"])
    
    feat = []
    for col in df.columns:
        feat.extend([df[col].mean(), df[col].std(), df[col].min(), df[col].max()])
    
    all_features.append(feat)
    
    name = os.path.basename(file)
    m = re.search(r'Data_(\d+)_(\d+)_(\d+)kg_(.*)\.csv', name)
    if m:
        pendant = int(m.group(1))
        jointspeed = int(m.group(2))
        weight = int(m.group(3))
        if "withobject" in m.group(4).lower():
            status = "with object"
            label = 1
        else:
            status = "without object"
            label = 0
        attr_list.append([pendant, jointspeed, weight, status])
        labels.append(label)

X = np.array(all_features)
y = np.array(labels)
attr_df = pd.DataFrame(attr_list, columns=["pendant_speed","joint_speed","weight","object_status"])

# PCA for visualization (scaling all data only for plotting)
scaler_full = StandardScaler()
X_scaled_full = scaler_full.fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled_full)
print("Explained variance ratio:", pca.explained_variance_ratio_)

# KMeans clustering
kmeans = KMeans(n_clusters=2, random_state=0)
clusters = kmeans.fit_predict(X_pca)
attr_df["cluster"] = clusters

# Scatter plots
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap="viridis", s=100)
plt.title("PCA and Kmeans")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=attr_df["weight"], cmap="plasma", s=100)
plt.title("Torque Data Colored by Weight")
plt.xlabel("PCA1")
plt.ylabel("PCA2")
plt.colorbar(label="Weight (kg)")
plt.show()

print("\nTraining K-Nearest Neighbors classifier...")

# Split before scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Scale AFTER splitting
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# KNN model (you can tune n_neighbors)
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)

print("Accuracy:", round(accuracy_score(y_test, y_pred_knn), 2))
print("\nClassification report:")
print(classification_report(y_test, y_pred_knn, target_names=["no_collision","collision"]))
