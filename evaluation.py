import numpy as np
from evaluators.metrics import ClusteringMetrics
from dataset import CoraDataset

cora = CoraDataset()
cora.load()

embeddings = np.load("data/deepwalk_embeddings.npy")
predicted_labels = np.load("data/deepwalk_kmeans_labels.npy")
true_labels = cora.get_labels().numpy()
metrics = ClusteringMetrics()

metrics.evaluate(embeddings, predicted_labels, true_labels)
metrics.print_results()
