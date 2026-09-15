# DBSCAN Clustering

## What I Learned

I learned the basics of **DBSCAN (Density-Based Spatial Clustering of
Applications with Noise)** and compared it with **K-Means** using
synthetic moon-shaped data.

## Dataset

I used `make_moons()` from Scikit-learn to create a dataset with **500
samples**, a small amount of noise (`0.05`), and a fixed
`random_state=42`.

``` python
from sklearn.datasets import make_moons

X, y_true = make_moons(
    n_samples=500,
    noise=0.05,
    random_state=42
)
```

`make_moons()` is useful for clustering because the data has **curved,
non-spherical clusters**.

## Preprocessing

I converted the generated data into a DataFrame and used
`StandardScaler` to standardize the features.

``` python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
x_scale = scaler.fit_transform(X)
```

## K-Means vs DBSCAN

I first applied K-Means with 2 clusters:

``` python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(x_scale)
kmeans_label = kmeans.predict(x_scale)
```

Then I applied DBSCAN:

``` python
from sklearn.cluster import DBSCAN

dbscan = DBSCAN(eps=0.3, min_samples=5)
df["dbscan_label"] = dbscan.fit_predict(x_scale)
```

## Important DBSCAN Concepts

### 1. `eps`

`eps` is the **maximum distance used to consider points as neighbors**.

In my example:

``` python
eps=0.3
```

So DBSCAN looks for points within this neighborhood distance.

### 2. `min_samples`

`min_samples` specifies the **minimum number of nearby points needed to
form a dense region**.

In my example:

``` python
min_samples=5
```

### 3. Noise

DBSCAN can identify points that do not belong to a dense cluster as
**noise**.

DBSCAN commonly represents noise with the label:

``` text
-1
```

## Why `fit_predict()` in DBSCAN?

For DBSCAN, I used:

``` python
dbscan.fit_predict(x_scale)
```

`fit_predict()` performs clustering and returns the cluster labels at
the same time.

It can be thought of as:

``` python
dbscan.fit(x_scale)
labels = dbscan.labels_
```

DBSCAN does not use a normal `predict()` step like K-Means because it
discovers clusters from the density and neighborhood structure of the
dataset rather than learning fixed centroids.

## Why K-Means Uses `predict()`

K-Means learns **centroids** during `fit()`.

After that, `predict()` can assign a point to the nearest centroid:

``` python
kmeans.fit(x_scale)
kmeans.predict(x_scale)
```

So:

-   **K-Means:** finds centroids → assigns points to the nearest
    centroid
-   **DBSCAN:** finds dense regions → assigns cluster labels based on
    density

## Visualization

I used Seaborn's `scatterplot()` and `hue` to visualize the cluster
labels:

``` python
sns.scatterplot(
    x=df["feature1"],
    y=df["feature2"],
    hue=df["dbscan_label"]
)
```

`hue` colors the points according to their cluster label, making
different clusters easier to see.

## Key Takeaways

-   DBSCAN is a **density-based clustering algorithm**.
-   `eps` controls the neighborhood distance.
-   `min_samples` controls how many nearby points are needed for a dense
    region.
-   DBSCAN can identify **noise/outliers**.
-   DBSCAN is useful for **non-spherical and curved clusters**.
-   `fit_predict()` gives the cluster labels after fitting DBSCAN.
-   K-Means works differently because it uses **centroids**.
-   `hue` is only for **visualizing cluster labels**, not for performing
    the clustering.

## Libraries Used

``` python
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, DBSCAN
```

## My Practice Notebook

The concepts above were practiced in `DBSCAN.ipynb`.
