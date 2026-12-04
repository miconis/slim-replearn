
from pathlib import Path

import torch
import networkx as nx

from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_networkx


class CoraDataset:

    def __init__(self, root="data"):
        self.root = Path(root)
        self.dataset_path = self.root / "Cora"

        self.dataset = None
        self.data = None
        self.graph = None

    def load(self):
        """
        Downloads Cora if it is not already available
        and loads it into memory.
        """

        self.dataset = Planetoid(
            root=str(self.root),
            name="Cora"
        )

        self.data = self.dataset[0]

        self.graph = to_networkx(
            self.data,
            to_undirected=True
        )

        return self

    def get_graph(self):
        return self.graph

    def get_features(self):
        return self.data.x

    def get_labels(self):
        return self.data.y

    def get_edge_index(self):
        return self.data.edge_index

    def get_num_nodes(self):
        return self.data.num_nodes

    def get_num_edges(self):
        return self.graph.number_of_edges()

    def get_num_features(self):
        return self.data.num_features

    def get_num_classes(self):
        return self.dataset.num_classes

    def summary(self):
        print("\n========== CORA DATASET ==========")
        print(f"Nodes:       {self.get_num_nodes()}")
        print(f"Edges:       {self.get_num_edges()}")
        print(f"Features:    {self.get_num_features()}")
        print(f"Classes:     {self.get_num_classes()}")
        print(f"Graph type:  Undirected")
        print("==================================\n")
