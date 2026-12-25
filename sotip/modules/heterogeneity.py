"""Count-weighted spatial heterogeneity."""

import numpy as np


def cal_ME_heterogeneity(adata, copy=False, key_added="ME_heter", ME_key="ME"):
    """Accumulate the original count-weighted score in category order."""
    target = adata.copy() if copy else adata
    ground = np.asarray(target.uns["GD"])
    histograms = np.asarray(target.obsm[ME_key])
    if histograms.ndim != 2 or ground.shape != (histograms.shape[1], histograms.shape[1]):
        raise ValueError("The ground distance dimensions must match the histogram columns")
    for values in (histograms, ground):
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Counts and distances must be finite and nonnegative")
    scores = []
    for counts in histograms:
        score = 0
        for index, count in enumerate(counts):
            score += np.sum(ground[index] * counts * count)
        scores.append(score)
    target.obs[key_added] = scores
    return target if copy else None
