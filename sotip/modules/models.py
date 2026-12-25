"""Workflows composed of the individual SOTIP analysis stages."""

from .core import expression_graph, prepare_microenvironments, spatial_domains
from .transport import pairwise_emd


def spatial_domain_mapping(adata, *, n_pcs, expression_neighbors, expression_resolution,
                           spatial_neighbors, emd_neighbors, min_cls, workers=1,
                           pca_threads=None, connect_threshold=0.5, resolution=1, thresh=0,
                           pca_dtype="float32"):
    """Map spatial domains in one preprocessed section and return the updated AnnData.

    The expression graph is replaced by the EMD graph. Use adata.copy() to
    preserve the input. The dense distance matrix needs 8 * n_obs**2 bytes.
    The final labels are stored in obs["leiden_EMD_merge"].
    """
    expression_graph(adata, n_pcs=n_pcs, n_neighbors=expression_neighbors,
                     resolution=expression_resolution, pca_threads=pca_threads,
                     pca_dtype=pca_dtype)
    prepare_microenvironments(adata, spatial_neighbors=spatial_neighbors,
                              connect_threshold=connect_threshold)
    adata.obsp["ME_EMD_mat"] = pairwise_emd(
        adata.obsm["ME"], adata.uns["GD"], workers=workers)
    spatial_domains(adata, n_neighbors=emd_neighbors, min_cls=min_cls,
                    resolution=resolution, thresh=thresh)
    return adata
