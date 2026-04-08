import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Read the Excel file
file_path = os.path.join(os.path.dirname(__file__), 'temp.xlsx')
df = pd.read_excel(file_path)

# Select only the numeric columns for scaling
numeric_df = df.select_dtypes(include=['number'])

# Preprocess the data (e.g., handle missing values, normalize the data)
scaler = StandardScaler()

df_scaled = scaler.fit_transform(numeric_df)
print(df.head())

for n_clusters in [2, 3, 4]:
 # Apply k-means clustering
 kmeans = KMeans(n_clusters, random_state=42)  # Change n_clusters to the desired number of clusters
 df['Cluster'] = kmeans.fit_predict(df_scaled)

# Display the first few rows of the dataframe with cluster labels

# Find the cluster label for 'Türkiye'
 turkiye_cluster = df[df['name'] == 'Türkiye']['Cluster'].values[0]

 # Filter and print rows that are in the same cluster as 'Türkiye'
 same_cluster_df = df[df['Cluster'] == turkiye_cluster]
 print(same_cluster_df)