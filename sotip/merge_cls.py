"""Hierarchical merging on the Scanpy PAGA connectivity matrix."""

import numpy as np
import scanpy as sc
from scipy.sparse import csr_matrix, issparse


def merge_cls(old_cls, cls_i, cls_j):
    old_cls[old_cls == cls_i] = cls_j
    return old_cls


def _partition_paga(adata, groups, neighbor_key):
    """Handle a partition with no cross-group edges before calling Scanpy."""
    key = adata.uns.get(neighbor_key, {}).get("distances_key", "distances")
    distances = adata.obsp.get(key)
    if issparse(distances):
        # Explicit zeros are edges too. Scanpy 1.11 cannot aggregate an empty
        # inter-group edge list for a completely disconnected partition.
        edges = distances.tocoo(copy=False)
        labels = adata.obs[groups].cat
        codes = labels.codes.to_numpy()
        if not np.any(codes[edges.row] != codes[edges.col]):
            n = len(labels.categories)
            adata.uns["paga"] = {
                "groups": groups,
                "connectivities": csr_matrix((n, n)),
                "connectivities_tree": csr_matrix((n, n)),
            }
            adata.uns[f"{groups}_sizes"] = np.bincount(codes, minlength=n)
            return
    sc.tl.paga(adata, groups=groups, neighbors_key=neighbor_key)


def merge_cls_paga(adata, cls_key="leiden_EMD", neighbor_key="neighbors_EMD",
                   thresh=0.5, min_cls=2, paga_plot=True):
    """Recompute PAGA after each merge, including the final partition."""
    merged_key = f"{cls_key}_merge"
    color_key = f"{merged_key}_colors"
    adata.uns.pop(color_key, None)
    adata.obs[merged_key] = adata.obs[cls_key].copy()
    history = []
    while True:
        _partition_paga(adata, merged_key, neighbor_key)
        if paga_plot:
            sc.pl.paga(adata, color=[merged_key], threshold=0)
        labels = adata.obs[merged_key].copy()
        categories = labels.cat.categories
        if len(categories) <= min_cls:
            break
        connections = adata.uns["paga"]["connectivities"].toarray()
        source, target = np.unravel_index(np.argmax(connections), connections.shape)
        if connections[source, target] < thresh:
            break
        if source == target:
            raise ValueError("PAGA has no distinct pair to merge")
        merged = merge_cls(labels, categories[source], categories[target])
        if paga_plot:
            del adata.uns[color_key][source]
        merged = merged.cat.remove_unused_categories()
        history.append(merged.copy())
        adata.obs[merged_key] = merged
    adata.uns["merge_cls_list"] = history
