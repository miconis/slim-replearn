from dataset import CoraDataset
from baselines.deepwalk import DeepWalk


def main():

    dataset = CoraDataset()
    dataset.load()
    dataset.summary()

    graph = dataset.get_graph()
    features = dataset.get_features()
    labels = dataset.get_labels()

    print("NetworkX graph:", graph)
    print("Features shape:", features.shape)
    print("Labels shape:", labels.shape)

    deepwalk = DeepWalk(
        dimensions=128,
        walk_length=40,
        walks_per_node=10,
        window_size=5,
        epochs=5
    )

    # Training
    deepwalk.fit(graph)

    # Embeddings retrieval
    embeddings = deepwalk.get_embeddings()

    # Save
    deepwalk.save_embeddings()

    # Verify
    print("\n===== DEEPWALK RESULTS =====")
    print("Number of nodes:", graph.number_of_nodes())
    print("Embedding shape:", embeddings.shape)


if __name__ == "__main__":
    main()
