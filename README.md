# slim-replearn

DeepWalk:
1) performs Random Walks on the graph
2) Generates sequences of nodes
3) Applies Skip-Gram to learn representations

Slim RepLearn Idea:
1) For each node v, construct a document: D = {k1,k2,...,km} where ki is a keyword associated to the node
2) Use Doc2Vec to learn representations (or an algorithm that takes into account keywords frequency)

How to capture structural information of the graph with keywords:
1) Structural keywords: depending on the structure of the graph (node_degree, community, centrality, clustering)
2) Neighborhood keywords: depending on the neighbors
3) Attributes of the node (DeepWalk does not take advantage of this, it's a plus)

Baselines:
DeepWalk
node2vec
LINE
TF-IDF + SVD
GraRep
Doc2Vec (is necessary to compare the result of this varying the algorithm to generate keywords)

Datasets:
Cora
CiteSeer
PubMed
Karate Club

How to evaluate the quality of embeddings:
1) Use embeddings as input of a classifier (the classifier must be the same for every baseline)
2) Link prediction: remove some edges, generate embeddings, try to predict removed edges
3) Computational efficiency: measure timings

Ablation study: understand which keywords are most important (remove some class of keywords and check the result)

