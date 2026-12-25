"""Permutation scores and boundary statistics."""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import issparse
from scipy.stats import ttest_ind

from ..modules.heterogeneity import cal_ME_heterogeneity
from ..modules.microenvironment import MEidx2ME


def cal_permuted_ME_heterogeneity(adata, use_cls, ME_var_names_np_unique, copy=False,
                                  key_added="ME_heter", MEidx_key="MEidx_2x",
                                  permute_num=7, n_perms=100):
    target = adata.copy() if copy else adata
    neighborhoods = target.uns[MEidx_key]
    scores = np.zeros((target.n_obs, n_perms))
    for iteration in range(n_perms):
        sampled = np.array([np.random.choice(row, permute_num, replace=False)
                            for row in neighborhoods], dtype=int)
        target.obsm["ME_perm"] = MEidx2ME(sampled, target.obs[use_cls], ME_var_names_np_unique)
        cal_ME_heterogeneity(target, key_added="heter_perm", ME_key="ME_perm")
        scores[:, iteration] = target.obs["heter_perm"]
    target.obsm[key_added] = scores
    return target if copy else None


def prepare_boundary_id(adata):
    scores = np.asarray(adata.obs["ME_heter"])
    if not np.isfinite(scores).all() or scores.max() == scores.min():
        raise ValueError("Boundary scores require finite, nonconstant heterogeneity")
    scores = (scores - scores.min()) / (scores.max() - scores.min())
    distances = squareform(pdist(adata.obsm["spatial"]))
    maxima = []
    for row in distances:
        valid = np.isfinite(row) & (row > 0)
        if not valid.any():
            raise ValueError("Boundary scores require distinct spatial positions")
        maxima.append(np.max((1 / row[valid]) * scores[valid]))
    adata.obs["polarity_1_max_list"] = maxima


def test_polar(adata, gene):
    """Polarity t-test. Use polarization for the two-domain rank-sum analysis."""
    values = adata[:, gene].X
    expression = (values.toarray() if issparse(values) else np.asarray(values))[:, 0]
    polarity = adata.obs["polarity_1_max_list"]
    positive = polarity[expression > np.mean(expression)]
    logfc = np.log10(np.mean(positive) / np.mean(polarity))
    return -np.log10(ttest_ind(polarity, positive)[1]), logfc


def polarization(adata, domain_key, *, radius, spatial_key="spatial"):
    """Compare proximal and distal protein levels within each of two domains.

    Use one section per call. Distances are in the units of spatial_key.
    The boundary includes points exactly at the radius, as in the TNBC
    notebook. Apply Benjamini-Hochberg separately to each domain.
    """
    from numbers import Real

    import pandas as pd
    from scipy.spatial import cKDTree
    from scipy.stats import ranksums
    from statsmodels.stats.multitest import multipletests

    if not isinstance(radius, Real) or isinstance(radius, bool) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    labels = adata.obs[domain_key]
    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError("Provide exactly two domains with no missing labels")
    xy = np.asarray(adata.obsm[spatial_key], dtype=float)
    if xy.ndim != 2 or xy.shape[1] < 2 or not np.isfinite(xy).all():
        raise ValueError("Provide finite spatial coordinates")
    if adata.n_vars == 0 or not adata.var_names.is_unique:
        raise ValueError("Provide proteins with unique names")
    matrix = adata.X.tocsc() if issparse(adata.X) else np.asarray(adata.X)
    results = []
    for domain in labels.unique():
        selected = (labels == domain).to_numpy(dtype=bool)
        distance = cKDTree(xy[~selected]).query(xy[selected])[0]
        near = distance <= radius
        if near.all() or not near.any():
            raise ValueError(f"Domain {domain} needs both proximal and distal cells")
        pvalues = []
        for j in range(adata.n_vars):
            column = matrix[:, j:j + 1]
            values = (column.toarray() if issparse(column) else column).ravel()[selected]
            if not np.isfinite(values).all():
                raise ValueError("Protein levels must be finite")
            pvalues.append(ranksums(values[near], values[~near])[1])
        results.append(pd.DataFrame({
            "domain": domain, "protein": adata.var_names,
            "proximal": near.sum(), "distal": (~near).sum(),
            "pvalue": pvalues, "fdr": multipletests(pvalues, method="fdr_bh")[1],
        }))
    return pd.concat(results, ignore_index=True)
