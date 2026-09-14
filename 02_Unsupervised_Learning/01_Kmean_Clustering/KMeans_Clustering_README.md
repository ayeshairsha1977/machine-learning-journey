# K-Means Clustering

## Overview

This project demonstrates **K-Means Clustering**, an unsupervised machine learning algorithm used to group similar data points into clusters.

The project uses a synthetic dataset generated with `make_blobs`, standardizes the features using `StandardScaler`, finds a suitable number of clusters using the **Elbow Method (WCSS)**, and applies K-Means clustering.

## Libraries Used

- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Dataset Generation

The dataset is generated using `make_blobs()`.

```python
X, y_true = make_blobs(
    n_samples=500,
    centers=5,
    cluster_std=0.6,
    random_state=42,
    n_features=3
)
```

### Dataset Details

- 500 samples
- 3 features
- 5 centers
- Cluster standard deviation = 0.6

## Steps Performed

### 1. Generate Synthetic Data

`make_blobs()` is used to create data points belonging to different clusters.

### 2. Convert Data into DataFrame

```python
df = pd.DataFrame(X)
```

The dataset contains three feature columns.

### 3. Feature Scaling

`StandardScaler` is used to standardize the features.

```python
scaler = StandardScaler()
X_scaler = scaler.fit_transform(X)
```

Scaling is important because K-Means uses distance calculations.

### 4. Elbow Method

The Elbow Method is used to determine a suitable value of K.

The **WCSS (Within-Cluster Sum of Squares)** is calculated for different values of K.

```python
wcss = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaler)
    wcss.append(kmeans.inertia_)
```

The WCSS values are plotted against K. The point where the decrease starts becoming much smaller is called the **elbow point**.

### 5. Apply K-Means

The final K-Means model is created using 5 clusters.

```python
kmeans_final = KMeans(
    n_clusters=5,
    random_state=42
)

cluster_labels = kmeans_final.fit_predict(X_scaler)
```

The cluster labels are added to the DataFrame:

```python
df['cluster_labels'] = cluster_labels
```

## Key Concepts Learned

### K-Means

K-Means is an unsupervised learning algorithm that divides data into K clusters based on similarity.

### Centroid

A centroid represents the center of a cluster. K-Means repeatedly assigns points to the nearest centroid and updates the centroid.

### WCSS / Inertia

WCSS measures how close the data points are to their assigned cluster centroid. Lower WCSS means the points are closer to their centroids.

### Elbow Method

The Elbow Method helps select a suitable number of clusters by plotting WCSS for different values of K.

### StandardScaler

StandardScaler transforms features so they have a mean close to 0 and a standard deviation close to 1.

## Applications

- Customer segmentation
- Market segmentation
- Image compression
- Document clustering
- Pattern recognition

## Advantages

- Simple to understand and implement
- Fast for many datasets
- Useful for discovering groups in unlabeled data

## Disadvantages

- The number of clusters must be selected
- Sensitive to feature scaling
- Sensitive to outliers
- Results can depend on initialization
- Not ideal for complex cluster shapes

## Conclusion

This project demonstrates the basic workflow of K-Means clustering:

**Data Generation → DataFrame → Feature Scaling → Elbow Method → K-Means → Cluster Labels**

