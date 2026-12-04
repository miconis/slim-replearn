
import numpy as np

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


class ClusteringMetrics:

    def __init__(self):
        self.results = {}

    def evaluate(self, embeddings, predicted_labels, true_labels=None):

        predicted_labels = np.asarray(predicted_labels)

        # Metriche interne: non richiedono le classi reali
        self.results = {
            "Silhouette Score": silhouette_score(
                embeddings, predicted_labels
            ),
            "Davies-Bouldin Index": davies_bouldin_score(
                embeddings, predicted_labels
            ),
            "Calinski-Harabasz Index": calinski_harabasz_score(
                embeddings, predicted_labels
            )
        }

        if true_labels is not None:
            true_labels = np.asarray(true_labels)

            self.results["Adjusted Rand Index"] = (
                adjusted_rand_score(true_labels, predicted_labels)
            )

            self.results["Normalized Mutual Information"] = (
                normalized_mutual_info_score(
                    true_labels, predicted_labels
                )
            )

        return self.results

    def print_results(self):

        print("\n===== CLUSTERING METRICS =====")

        for metric, value in self.results.items():
            print(f"{metric}: {value:.4f}")

    def save_results(self, path="data/clustering_metrics.txt"):

        with open(path, "w", encoding="utf-8") as file:
            file.write("===== CLUSTERING METRICS =====\n")

            for metric, value in self.results.items():
                file.write(f"{metric}: {value:.4f}\n")

        print(f"Metrics saved in: {path}")
