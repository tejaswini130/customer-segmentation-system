import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def compute_clusters(df):
    numeric = df.select_dtypes(include="number").fillna(0)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric)

    km = KMeans(n_clusters=3, random_state=42)
    labels = km.fit_predict(scaled)
    return labels

def marketing_strategy(cluster):
    return {
        0: "High-value customers – loyalty programs and premium offers",
        1: "Medium-value customers – personalized discounts",
        2: "Low-value customers – awareness campaigns"
    }[cluster]
