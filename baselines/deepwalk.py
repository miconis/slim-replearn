
import random
import numpy as np
from gensim.models import Word2Vec


class DeepWalk:

    def __init__(
        self,
        dimensions=128,
        walk_length=40,
        walks_per_node=10,
        window_size=5,
        epochs=5,
        workers=1,
        seed=42
    ):
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.walks_per_node = walks_per_node
        self.window_size = window_size
        self.epochs = epochs
        self.workers = workers
        self.seed = seed

        self.model = None
        self.embeddings = None
        self.node_ids = None

    def _random_walk(self, graph, start_node, rng):
        walk = [start_node]
        current_node = start_node

        for _ in range(self.walk_length - 1):
            neighbors = list(graph.neighbors(current_node))

            if not neighbors:
                break

            current_node = rng.choice(neighbors)
            walk.append(current_node)

        return walk

    def _generate_walks(self, graph):
        rng = random.Random(self.seed)
        walks = []

        nodes = list(graph.nodes())

        for _ in range(self.walks_per_node):
            rng.shuffle(nodes)

            for node in nodes:
                walk = self._random_walk(graph, node, rng)

                walks.append([str(n) for n in walk])

        return walks

    def fit(self, graph):
        print("Random walks generation...")

        walks = self._generate_walks(graph)

        print(f"Generated random walks: {len(walks)}")
        print("Word2Vec training...")

        self.model = Word2Vec(
            sentences=walks,
            vector_size=self.dimensions,
            window=self.window_size,
            min_count=0,
            sg=1,
            workers=self.workers,
            epochs=self.epochs,
            seed=self.seed
        )

        self.node_ids = sorted(graph.nodes())

        self.embeddings = np.array([
            self.model.wv[str(node)]
            for node in self.node_ids
        ])

        print("DeepWalk completed!")
        print(f"Embeddings size: {self.embeddings.shape}")

        return self

    def get_embeddings(self):
        return self.embeddings

    def get_node_embedding(self, node_id):
        return self.model.wv[str(node_id)]

    def save_embeddings(self, path="data/deepwalk_embeddings.npy"):
        np.save(path, self.embeddings)
        print(f"Embedding saved in {path}")
