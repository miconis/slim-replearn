import numpy as np
from clusterers.kmeans import KMeansClustering

embeddings = np.load("data/deepwalk_embeddings.npy")

# K-Means
clustering = KMeansClustering(n_clusters=7)
clustering.fit(embeddings)

# Salvataggio label
clustering.save_labels("data/deepwalk_kmeans_labels.npy")