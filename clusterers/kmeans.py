
import numpy as np
from sklearn.cluster import KMeans


class KMeansClustering:

    def __init__(self, n_clusters=7, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.model = None
        self.labels = None

    def fit(self, embeddings):
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )

        self.labels = self.model.fit_predict(embeddings)

        print("K-Means completed!")
        print(f"Number of clusters: {self.n_clusters}")
        print(f"Number of nodes: {len(self.labels)}")

        return self

    def get_labels(self):
        return self.labels

    def save_labels(self, path="kmeans_labels.npy"):
        if self.labels is None:
            raise ValueError("Must execute fit() before.")

        np.save(path, self.labels)
        print(f"Label saved in: {path}")
