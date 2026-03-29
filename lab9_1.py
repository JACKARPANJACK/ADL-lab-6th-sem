from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def load_spotify_features(csv_path: Path):
    df = pd.read_csv(csv_path)
    if "explicit" in df.columns:
        df["explicit"] = (
            df["explicit"]
            .astype(str)
            .str.strip()
            .str.upper()
            .map({"TRUE": 1, "FALSE": 0})
        )

    candidate_columns = [
        "track_number",
        "track_popularity",
        "explicit",
        "artist_popularity",
        "artist_followers",
        "album_total_tracks",
        "track_duration_min",
    ]

    feature_columns = [col for col in candidate_columns if col in df.columns]
    if not feature_columns:
        raise ValueError("No usable numeric features were found in the dataset.")

    feature_frame = df[feature_columns].copy()
    for col in feature_columns:
        feature_frame[col] = pd.to_numeric(feature_frame[col], errors="coerce")

    feature_frame = feature_frame.fillna(feature_frame.median(numeric_only=True))
    feature_frame = feature_frame.dropna()
    if feature_frame.empty:
        raise ValueError("Feature matrix is empty after preprocessing.")

    scaler = StandardScaler()
    x = scaler.fit_transform(feature_frame.values)
    return df.loc[feature_frame.index].copy(), x, feature_columns


def distance(point_a, point_b):
    return np.sqrt(np.sum((point_a - point_b) ** 2))


def initialize_clusters(x, k, seed=23):
    rng = np.random.default_rng(seed)
    indices = rng.choice(x.shape[0], size=k, replace=False)
    clusters = {}
    for idx, sample_index in enumerate(indices):
        clusters[idx] = {"center": x[sample_index].copy(), "points": []}
    return clusters


def assign_clusters(x, clusters, k):
    for idx in range(x.shape[0]):
        distances = []
        current_sample = x[idx]
        for i in range(k):
            distances.append(distance(current_sample, clusters[i]["center"]))
        current_cluster = int(np.argmin(distances))
        clusters[current_cluster]["points"].append(current_sample)
    return clusters


def update_clusters(x, clusters, k, seed=23):
    rng = np.random.default_rng(seed)
    max_shift = 0.0
    for i in range(k):
        points = np.array(clusters[i]["points"])
        old_center = clusters[i]["center"].copy()
        if points.shape[0] > 0:
            new_center = points.mean(axis=0)
        else:
            new_center = x[rng.integers(0, x.shape[0])]
        shift = distance(old_center, new_center)
        max_shift = max(max_shift, shift)
        clusters[i]["center"] = new_center
        clusters[i]["points"] = []
    return clusters, max_shift


def predict_clusters(x, clusters, k):
    predictions = []
    for i in range(x.shape[0]):
        distances = []
        for j in range(k):
            distances.append(distance(x[i], clusters[j]["center"]))
        predictions.append(int(np.argmin(distances)))
    return np.array(predictions)


def fit_kmeans(x, k, max_iter=100, tolerance=1e-4, seed=23):
    clusters = initialize_clusters(x, k, seed=seed)
    for iteration in range(max_iter):
        clusters = assign_clusters(x, clusters, k)
        clusters, shift = update_clusters(x, clusters, k, seed=seed + iteration)
        if shift <= tolerance:
            break
    labels = predict_clusters(x, clusters, k)
    return clusters, labels


def plot_clusters_2d(x, labels, clusters):
    pca = PCA(n_components=2, random_state=23)
    x_2d = pca.fit_transform(x)
    centers = np.array([clusters[i]["center"] for i in sorted(clusters.keys())])
    centers_2d = pca.transform(centers)

    plt.figure(figsize=(9, 6))
    plt.scatter(x_2d[:, 0], x_2d[:, 1], c=labels, cmap="viridis", s=14)
    plt.scatter(
        centers_2d[:, 0],
        centers_2d[:, 1],
        marker="^",
        c="red",
        s=140,
        label="Centroids",
    )
    plt.title("K-means Clusters on Spotify Dataset (PCA projection)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    csv_path = Path(__file__).resolve().parent / "Reference dataset" / "spotify_data clean.csv"
    data_frame, x, feature_columns = load_spotify_features(csv_path)

    k = 4
    clusters, labels = fit_kmeans(x, k=k, max_iter=100, tolerance=1e-4, seed=23)
    data_frame["cluster"] = labels

    print("K-means completed successfully")
    print(f"Rows clustered: {len(data_frame)}")
    print(f"Features used: {feature_columns}")
    print("Cluster counts:")
    print(data_frame["cluster"].value_counts().sort_index())

    plot_clusters_2d(x, labels, clusters)


if __name__ == "__main__":
    main()