"""Two-group differential microenvironment summaries."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import entropy


def get_unique_dict(array):
    values, counts = np.unique(array, return_counts=True)
    return defaultdict(int, zip(values.tolist(), counts.tolist()))


def get_bernoulli_entropy(p):
    return entropy([p, 1 - p], base=2)


def get_EH_pd(adata, heter_obs, ME_cls_obs, batch_obs):
    """Compute raw and size-adjusted proportions for exactly two groups."""
    batches = adata.obs[batch_obs]
    groups = adata.obs[ME_cls_obs]
    heterogeneity = np.asarray(adata.obs[heter_obs])
    if heterogeneity.dtype.kind not in "iuf" or not np.isfinite(heterogeneity).all():
        raise ValueError("Heterogeneity must be a finite numeric score for each observation")
    if batches.isna().any() or groups.isna().any():
        raise ValueError("Batch and microenvironment labels must be complete")
    batches = batches.astype("category").cat.remove_unused_categories()
    groups = groups.astype("category").cat.remove_unused_categories()
    if len(batches.cat.categories) != 2:
        raise ValueError("get_EH_pd requires exactly two observed groups")
    first, second = batches.cat.categories

    def batch_counts(values):
        frequencies = get_unique_dict(values)
        return np.array([frequencies[first], frequencies[second]])

    batch_values = np.asarray(batches)
    totals = batch_counts(batch_values)
    records = []
    for category in groups.cat.categories:
        selected = np.asarray(groups == category)
        counts = batch_counts(batch_values[selected])
        adjusted = counts / totals
        proportions = counts / counts.sum()
        normalized = adjusted / adjusted.sum()
        records.append({
            "ME_cls_no": category,
            "heterogeneity": np.mean(heterogeneity[selected]),
            "entropy_norm": get_bernoulli_entropy(normalized[0]),
            "entropy": get_bernoulli_entropy(proportions[0]),
            "size": selected.sum(),
            "batch_0_p": proportions[0],
            "batch_1_p": proportions[1],
            "batch_0_p_norm": normalized[0],
            "batch_1_p_norm": normalized[1],
        })
    return pd.DataFrame(records)
