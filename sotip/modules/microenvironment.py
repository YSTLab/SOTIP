"""Spatial neighborhoods and cell-state histograms."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def MEidx2ME(I, cls_array, ME_var_names_np_unique):
    """Count states in neighborhood order, using the supplied column order."""
    labels = np.asarray(cls_array)
    I = np.asarray(I)
    if labels.ndim != 1 or pd.isna(labels).any():
        raise ValueError("Cell-state labels must not be missing")
    if (I.ndim != 2 or not I.size or I.dtype.kind not in "iu"
            or I.min() < 0 or I.max() >= len(labels)):
        raise ValueError("Expected a nonempty matrix of valid observation indices")
    columns = {label: index for index, label in enumerate(ME_var_names_np_unique)}
    if len(columns) != len(ME_var_names_np_unique) or not set(labels).issubset(columns):
        raise ValueError("Expected unique category names covering all observed cell states")
    counts = np.zeros((len(I), len(columns)))
    for row, neighbors in enumerate(I):
        states, frequencies = np.unique(labels[neighbors], return_counts=True)
        counts[row, [columns[state] for state in states]] = frequencies
    return counts


def MED(adata, use_cls, nn, ME_var_names_np_unique, copy=False, spatial_var="spatial",
        ME_key_added="ME", MEidx_key_added="MEidx"):
    """Query the same integer coordinates used to fit the spatial kNN model."""
    target = adata.copy() if copy else adata
    positions = np.asarray(target.obsm[spatial_var])
    if (positions.ndim != 2 or not positions.shape[1] or positions.dtype.kind not in "iuf"
            or not np.isfinite(positions).all() or np.any(positions < -(2**63))
            or np.any(positions >= 2**63)):
        raise ValueError("Expected a finite spatial coordinate matrix")
    if isinstance(nn, bool) or not isinstance(nn, (int, np.integer)) or not 1 <= nn <= target.n_obs:
        raise ValueError(f"Spatial neighbor count must be between 1 and {target.n_obs}")
    positions = positions.astype("int64")
    distances, indices = NearestNeighbors(n_neighbors=nn).fit(positions).kneighbors(positions)
    indices = np.take_along_axis(indices, distances.argsort(axis=1), axis=1)
    counts = MEidx2ME(indices, target.obs[use_cls], ME_var_names_np_unique)
    target.uns[MEidx_key_added] = indices
    target.obsm[ME_key_added] = counts
    return target if copy else counts


def MED_multi(adata, use_cls, nn, copy=False, spatial_var="spatial", batch_obs="batch"):
    """Keep neighborhoods within batches and use a single global category order."""
    target = adata.copy() if copy else adata
    batches = target.obs[batch_obs]
    if batches.isna().any():
        raise ValueError("Every observation needs a batch label")
    categories = np.asarray(target.obs[use_cls].cat.categories)
    counts = np.zeros((target.n_obs, len(categories)))
    for batch in np.unique(batches):
        rows = np.flatnonzero(batches == batch)
        counts[rows] = MED(target[rows].copy(), use_cls, nn, categories, spatial_var=spatial_var)
    target.obsm["ME"] = counts
    return target if copy else counts
