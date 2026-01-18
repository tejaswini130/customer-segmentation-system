import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, fcluster


def compare_clustering_algorithms(df):
    """
    Runs KMeans, Hierarchical, DBSCAN and compares them
    Returns a list of comparison results
    """

    # Select numeric columns only
    data = df.select_dtypes(include="number").dropna()

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    results = []

    # -------------------- KMEANS --------------------
    kmeans = KMeans(n_clusters=3, random_state=42)
    k_labels = kmeans.fit_predict(scaled_data)

    results.append({
        "algorithm": "K-Means",
        "clusters": len(set(k_labels)),
        "silhouette": round(silhouette_score(scaled_data, k_labels), 3),
        "pros": "Fast, simple, scalable",
        "cons": "Needs predefined K"
    })

    # -------------------- HIERARCHICAL --------------------
    linked = linkage(scaled_data, method="ward")
    h_labels = fcluster(linked, t=3, criterion="maxclust")

    results.append({
        "algorithm": "Hierarchical",
        "clusters": len(set(h_labels)),
        "silhouette": round(silhouette_score(scaled_data, h_labels), 3),
        "pros": "Interpretable, dendrogram-based",
        "cons": "Slow for large datasets"
    })

    # -------------------- DBSCAN --------------------
    dbscan = DBSCAN(eps=0.8, min_samples=5)
    d_labels = dbscan.fit_predict(scaled_data)

    # Remove noise points (-1)
    if len(set(d_labels)) > 1 and -1 not in set(d_labels):
        sil = round(silhouette_score(scaled_data, d_labels), 3)
    else:
        sil = "N/A"

    results.append({
        "algorithm": "DBSCAN",
        "clusters": len(set(d_labels)) - (1 if -1 in d_labels else 0),
        "silhouette": sil,
        "pros": "Detects noise, no K needed",
        "cons": "Sensitive to parameters"
    })

    return results
