"""Exact all-pairs microenvironment distances."""

from functools import partial
from multiprocessing import Pool

import numpy as np
import pyemd

from .ground_distance import get_ground_distance
from .microenvironment import MED


_emd = partial(pyemd.emd, backend="cpp")


def _emd_row(index, frequencies, ground, first, last):
    # The original upper triangle calls EMD(i, j) only when i <= j.
    # Preserve argument order even if the solver rounds the reverse call differently.
    targets = np.flatnonzero(last >= first[index])
    row = np.empty(len(frequencies))
    source = frequencies[index]
    for target in targets:
        row[target] = _emd(source, frequencies[target], ground)
    return index, row


def _init_worker(*inputs):
    global _worker_inputs
    _worker_inputs = inputs


def _worker_row(index):
    return _emd_row(index, *_worker_inputs)


def _fill(matrix, rows, groups, codes):
    for group, distances in rows:
        for index in groups[group]:
            values = distances[codes[index:]]
            matrix[index, index:] = values
            matrix[index:, index] = values


def _validate_inputs(counts, ground):
    if np.iscomplexobj(counts) or np.iscomplexobj(ground):
        raise ValueError("Counts and distances must be real")
    counts = np.asarray(counts, dtype=np.float64, order="C")
    ground = np.asarray(ground, dtype=np.float64, order="C")
    if counts.ndim != 2 or not counts.size or ground.shape != (counts.shape[1], counts.shape[1]):
        raise ValueError("Expected nonempty counts (spots, states) and ground (states, states)")
    with np.errstate(over="ignore"):
        mass = counts.sum(axis=1)
    if not np.isfinite(mass).all() or (counts < 0).any() or (mass <= 0).any():
        raise ValueError("Each histogram must have finite nonnegative counts and positive mass")
    if not np.isfinite(ground).all() or (ground < 0).any():
        raise ValueError("Ground distances must be finite and nonnegative")
    if not np.allclose(ground, ground.T) or not np.allclose(ground.diagonal(), 0):
        raise ValueError("Ground distances must be symmetric with a zero diagonal")
    return counts, ground


def pairwise_emd(counts, ground, workers=1):
    """Compute each distinct ordered histogram pair once and restore spot order."""
    counts, ground = _validate_inputs(counts, ground)
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    matrix = np.zeros((len(counts), len(counts)))
    if not ground.any():
        return matrix
    frequencies = np.array([row / np.sum(row) for row in counts])
    unique, codes = np.unique(frequencies, axis=0, return_inverse=True)
    codes = codes.ravel()
    groups = [[] for _ in unique]
    for index, group in enumerate(codes):
        groups[group].append(index)
    first = np.array([group[0] for group in groups])
    last = np.array([group[-1] for group in groups])
    inputs = unique, ground, first, last
    indices = np.argsort(first)
    workers = min(int(workers), len(unique))
    if workers == 1:
        rows = (_emd_row(index, *inputs) for index in indices)
        _fill(matrix, rows, groups, codes)
    else:
        with Pool(workers, initializer=_init_worker, initargs=inputs) as pool:
            _fill(matrix, pool.imap_unordered(_worker_row, indices), groups, codes)
    return matrix


def _inputs(adata, method, neighbors, label_key, has_me, has_gd):
    if not has_gd:
        get_ground_distance(adata, method=method, cls_key=label_key)
    if not has_me:
        categories = np.asarray(adata.obs[label_key].cat.categories)
        MED(adata, label_key, neighbors, categories)
    return adata.obsm["ME"], adata.uns["GD"]


def MED_phEMD(adata, GD_method="euclidean", MED_knn=30, CT_obs="clusters",
              ifspatialplot=True, OT_method="pyemd", ME_precompyted=False, GD_precomputed=False):
    """Serial API, retaining the original spelling of ME_precompyted."""
    counts, ground = _inputs(adata, GD_method, MED_knn, CT_obs, ME_precompyted, GD_precomputed)
    if OT_method == "pyemd":
        matrix = pairwise_emd(counts, ground)
    elif OT_method == "POT":
        import ot

        counts, ground = _validate_inputs(counts, ground)
        frequencies = [row / np.sum(row) for row in counts]
        frequencies = [row / np.sum(row) for row in frequencies]
        matrix = np.zeros((len(counts), len(counts)))
        for index, first in enumerate(frequencies):
            for target in range(index, len(frequencies)):
                value = ot.emd2(first, frequencies[target], ground)
                matrix[index, target] = matrix[target, index] = value
    else:
        raise ValueError(f"Unknown OT method: {OT_method}")
    adata.obsm["X_ME_EMD_mat"] = matrix
    adata.obsp["ME_EMD_mat"] = matrix
    return adata


def MED_phEMD_mp(adata, GD_method="euclidean", MED_knn=30, CT_obs="clusters",
                 ifspatialplot=True, OT_method="pyemd", ME_precompyted=False,
                 GD_precomputed=False, mp=100):
    """Run exact pyemd with a pool; use MED_phEMD for POT."""
    if OT_method != "pyemd":
        raise ValueError("MED_phEMD_mp supports only pyemd; use MED_phEMD for POT")
    counts, ground = _inputs(adata, GD_method, MED_knn, CT_obs, ME_precompyted, GD_precomputed)
    adata.obsm["X_ME_EMD_mat"] = pairwise_emd(counts, ground, workers=mp)
    adata.obsp["ME_EMD_mat"] = adata.obsm["X_ME_EMD_mat"]
    return adata


MED_phEMD_mp_v2 = MED_phEMD_mp
