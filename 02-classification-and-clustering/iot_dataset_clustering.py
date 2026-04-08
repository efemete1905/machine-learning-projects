import io
import time

import pandas as pd
import requests
from sklearn.cluster import AgglomerativeClustering, KMeans, DBSCAN
from sklearn.metrics import rand_score, adjusted_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo
import numpy as np


def get_dataset(dataset_id=942, max_attempts=10):
    """More robust dataset retrieval with multiple methods"""
    # Method 1: Try direct API fetch
    for attempt in range(3):
        try:
            print(f"Attempt {attempt + 1}/3 via direct API...")
            dataset = fetch_ucirepo(id=dataset_id)
            print("Dataset downloaded successfully!")
            return dataset
        except Exception as e:
            print(f"Error on attempt {attempt + 1}: {str(e)}")
            time.sleep(3)

    # Method 2: Try direct download via requests
    print("Trying alternative download method...")
    try:
        # Direct download links for the IoT dataset files
        features_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00942/Dataset/merged_dataset.csv"

        # Download with a longer timeout
        response = requests.get(features_url, timeout=30)
        if response.status_code == 200:
            print("Dataset downloaded successfully via direct link!")

            # Parse CSV
            df = pd.read_csv(io.StringIO(response.text))

            # Extract features and target
            target_col = 'Attack_label'  # Assuming this is the target column
            X = df.drop(columns=[target_col])
            y = df[target_col]

            # Create a mock dataset object with the structure expected by the rest of the code
            class MockDataset:
                class DataContainer:
                    def __init__(self, features, targets):
                        self.features = features
                        self.targets = targets

                def __init__(self, features, targets):
                    self.data = self.DataContainer(features, targets)

            return MockDataset(X, y)
        else:
            print(f"Failed to download via direct link: {response.status_code}")
    except Exception as e:
        print(f"Error with direct download: {str(e)}")

    # If we get here, all attempts failed
    print("All download attempts failed.")
    print("Please run this code with a more stable internet connection.")
    raise ConnectionError("Could not download the dataset after multiple attempts")


# Download the dataset
rt_iot2022 = get_dataset()
X = rt_iot2022.data.features
y = rt_iot2022.data.targets
print(X.head())


def experiment(X_test,y_test,y_pred):
    return {'rand': rand_score(y_test,y_pred),
            'mutual info': adjusted_mutual_info_score(y_test,y_pred),
            'silhouette score labels': silhouette_score(X_test,y_test),
            'silhouette score pred': silhouette_score(X_test,y_pred)}

 # Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Get ground truth labels
y_true = y.values.ravel()

# Dictionary to store results
results = {}

# 1. Hierarchical Clustering
print("\nRunning Hierarchical Clustering...")
agg = AgglomerativeClustering(n_clusters=3, linkage='single')
labels_hier = agg.fit_predict(X_scaled)

# Evaluate hierarchical clustering
results['Hierarchical'] = experiment(X_scaled, y_true, labels_hier)
print("Hierarchical Clustering Results:")
print(results['Hierarchical'])

# 2. K-Means Clustering
print("\nRunning K-Means Clustering...")
kmeans = KMeans(n_clusters=3, n_init=10, random_state=0)
labels_km = kmeans.fit_predict(X_scaled)

# Evaluate K-Means
results['KMeans'] = experiment(X_scaled, y_true, labels_km)
print("K-Means Clustering Results:")
print(results['KMeans'])

# 3. DBSCAN Clustering
print("\nRunning DBSCAN Clustering...")
dbscan = DBSCAN(eps=0.5, min_samples=5)
labels_db = dbscan.fit_predict(X_scaled)