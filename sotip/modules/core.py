"""Scanpy stages used in the upstream SpatialLIBD search."""

from contextlib import nullcontext

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from .ground_distance import get_ground_distance
from .heterogeneity import cal_ME_heterogeneity
from ..merge_cls import merge_cls_paga
from .microenvironment import MED


def expression_graph(adata, *, n_pcs, n_neighbors, resolution, pca_threads=None,
                     pca_dtype="float32"):
    """Run PCA, expression kNN, UMAP and Leiden on preprocessed expression."""
    if pca_dtype not in ("float32", "float64"):
        raise ValueError("pca_dtype must be float32 or float64")
    context = (nullcontext() if pca_threads is None
               else threadpool_limits(limits=pca_threads, user_api="blas"))
    with context:
        sc.pp.pca(adata, n_comps=n_pcs, dtype=pca_dtype)
    sc.pp.neighbors(adata, n_pcs=n_pcs, n_neighbors=n_neighbors)
    sc.tl.umap(adata)
    sc.tl.leiden(adata, resolution=resolution)


def prepare_microenvironments(adata, *, spatial_neighbors, cls_key="leiden",
                              spatial_var="spatial", connect_threshold=0.5):
    """Compute ME counts, PAGA positions, ground distance and SHN."""
    categories = np.asarray(adata.obs[cls_key].cat.categories)
    MED(adata, cls_key, spatial_neighbors, categories, spatial_var=spatial_var)
    sc.tl.paga(adata, groups=cls_key)
    existing = set(plt.get_fignums())
    try:
        sc.pl.paga_compare(adata, basis="X_umap", show=False)
    finally:
        for figure in set(plt.get_fignums()) - existing:
            plt.close(figure)
    method = "paga_guided_umap"
    get_ground_distance(adata, method=method, cls_key=cls_key, connect_threshold=connect_threshold)
    cal_ME_heterogeneity(adata, key_added=f"ME_heter_{cls_key}_{method}")


def _emd_graph(matrix, n_neighbors):
    """Use the original Scanpy implementation or its underlying UMAP operations."""
    n_obs = matrix.shape[0]
    if hasattr(sc.neighbors, "compute_neighbors_umap") and hasattr(
            sc.neighbors, "_compute_connectivities_umap"):
        indices, distances, _ = sc.neighbors.compute_neighbors_umap(
            matrix, n_neighbors=n_neighbors, metric="precomputed")
        return sc.neighbors._compute_connectivities_umap(
            indices, distances, n_obs, n_neighbors)

    from umap.umap_ import fuzzy_simplicial_set, nearest_neighbors

    indices, distances, _ = nearest_neighbors(
        matrix, n_neighbors, metric="precomputed", metric_kwds={}, angular=False,
        random_state=None)
    graph, _, _ = fuzzy_simplicial_set(
        coo_matrix((n_obs, 1)), n_neighbors, None, None,
        knn_indices=indices, knn_dists=distances)
    rows = np.repeat(np.arange(n_obs), n_neighbors)
    cols = indices.ravel()
    keep = (cols >= 0) & (cols != rows)
    sparse_distances = coo_matrix(
        (distances.ravel()[keep], (rows[keep], cols[keep])), shape=matrix.shape)
    sparse_distances.eliminate_zeros()
    return sparse_distances.tocsr(), graph.tocsr()


def spatial_domains(adata, *, n_neighbors, min_cls, resolution=1, thresh=0):
    """Replace the default graph with the EMD graph as in the search script."""
    if not isinstance(n_neighbors, (int, np.integer)) or not 2 <= n_neighbors <= adata.n_obs:
        raise ValueError("n_neighbors must be between 2 and the number of observations")
    if isinstance(min_cls, bool) or not isinstance(min_cls, (int, np.integer)) or not 1 <= min_cls <= adata.n_obs:
        raise ValueError("min_cls must be between 1 and the number of observations")
    matrix = adata.obsp.get("ME_EMD_mat", adata.obsm.get("X_ME_EMD_mat"))
    if matrix is None:
        raise ValueError("Provide pairwise distances in obsp['ME_EMD_mat']")
    matrix = np.asarray(matrix)
    if matrix.shape != (adata.n_obs, adata.n_obs):
        raise ValueError("The EMD matrix must be square and aligned with the observations")
    if matrix.dtype.kind not in "iuf" or not np.allclose(matrix.diagonal(), 0):
        raise ValueError("Expected real EMD distances with a zero diagonal")
    for start in range(0, adata.n_obs, 256):
        block = matrix[start:start + 256]
        if not np.isfinite(block).all() or np.any(block < 0) or not np.allclose(block, matrix.T[start:start + 256]):
            raise ValueError("EMD distances must be finite, nonnegative and symmetric")
    if "neighbors" not in adata.uns:
        raise ValueError("Build the expression graph before calling spatial_domains")
    distances, connectivities = _emd_graph(matrix, n_neighbors)
    adata.obsp["ME_EMD_mat"] = matrix
    adata.obsp["distances"], adata.obsp["connectivities"] = distances, connectivities
    # Both public graph keys now refer to the EMD graph, not expression kNN.
    graph = dict(adata.uns["neighbors"])
    graph["params"] = dict(n_neighbors=n_neighbors, method="umap", metric="precomputed")
    adata.uns["neighbors"] = graph
    adata.uns["neighbors_EMD"] = {**graph, "params": graph["params"].copy()}
    sc.tl.leiden(adata, neighbors_key="neighbors_EMD", key_added="leiden_EMD", resolution=resolution)
    sc.tl.paga(adata, groups="leiden_EMD", neighbors_key="neighbors_EMD")
    merge_cls_paga(adata, thresh=thresh, min_cls=min_cls, paga_plot=False)
