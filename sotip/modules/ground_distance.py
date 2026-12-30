"""Cell-state ground distances used by SHN and optimal transport."""

import networkx as nx
import numpy as np
from scipy.spatial.distance import pdist, squareform


def get_cls_center(adata, cls_key, embed_key):
    """Compute Euclidean distances between state centroids in the embedding."""
    labels = adata.obs[cls_key]
    embedding = np.asarray(adata.obsm[embed_key])
    if labels.isna().any() or (labels.value_counts() == 0).any():
        raise ValueError("Each embedding state must be observed and non-missing")
    centers = np.zeros((len(labels.cat.categories), embedding.shape[1]))
    for index, category in enumerate(labels.cat.categories):
        centers[index] = np.mean(embedding[np.asarray(labels) == category], axis=0)
    return squareform(pdist(centers))


def _shortest_paths(weights, missing, adjacency=None):
    # A supported edge can have zero length when two positions coincide.
    graph = nx.from_numpy_array(weights if adjacency is None else adjacency)
    if adjacency is not None:
        for i, j in graph.edges:
            graph[i][j]["weight"] = weights[i, j]
    distances = np.full(weights.shape, missing, dtype=float)
    for source, paths in nx.all_pairs_dijkstra_path_length(graph):
        for target, length in paths.items():
            distances[source, target] = length
    np.fill_diagonal(distances, 0)
    return distances


def _guided_distance(paga, threshold):
    positions = squareform(pdist(paga["pos"]))
    connections = paga["connectivities"].toarray()
    np.fill_diagonal(connections, 0)
    adjacent = (connections > 0) & (connections >= threshold)
    # Restore only observed links. Keep all equal maxima to avoid order bias.
    for index in np.flatnonzero(~adjacent.any(axis=0)):
        links = connections[:, index]
        strongest = links.max()
        if strongest > 0:
            tied = links == strongest
            adjacent[index, tied] = adjacent[tied, index] = True

    distances = _shortest_paths(positions, np.inf, adjacent)
    unreachable = np.isinf(distances)
    if unreachable.any():
        # Retain the original cross-component cost when its scale is defined.
        largest = distances[~unreachable].max()
        if largest == 0:
            raise ValueError("Cannot scale disconnected PAGA distances without a positive path")
        distances[unreachable] = 2 * largest
    return distances


def get_ground_distance(adata, method="paga_guided_umap", cls_key=None, embed_key=None,
                        connect_threshold=0.5):
    """Store the cell-state cost matrix in uns['GD'] and return it."""
    if method == "paga_guided_umap":
        distances = _guided_distance(adata.uns["paga"], connect_threshold)
    elif method == "paga_graph":
        connections = adata.uns["paga"]["connectivities"].toarray()
        weights = np.divide(1.0, connections, out=np.zeros_like(connections, dtype=float),
                            where=connections > 0)
        np.fill_diagonal(weights, 0)
        distances = _shortest_paths(weights, np.inf)
    elif method == "paga":
        distances = 1 - adata.uns["paga"]["connectivities"].toarray()
        np.fill_diagonal(distances, 0)
    elif method == "euclidean":
        distances = squareform(pdist(adata.uns["paga"]["pos"]))
    elif method == "uniform":
        count = len(adata.obs[cls_key].cat.categories)
        distances = np.ones((count, count))
        np.fill_diagonal(distances, 0)
    elif method == "embed":
        if cls_key is None or embed_key is None:
            raise ValueError("embed requires cls_key and embed_key")
        distances = get_cls_center(adata, cls_key, embed_key)
    else:
        raise ValueError(f"Unknown ground distance method: {method}")
    adata.uns["GD"] = distances
    return distances
