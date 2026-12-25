"""Visium input and notebook helpers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from scipy.sparse import issparse


def generate_spatial_mat(sz):
    return np.indices(sz[:2]).reshape(2, -1).T


def plot_matrix(mat):
    _, axis = plt.subplots(figsize=(10, 10))
    sns.heatmap(mat, annot=True, ax=axis)
    axis.set_aspect("equal", adjustable="box")


def plot_scanpy_spatial_equal(adata, color, size=10, figsize=(10, 10), marker="."):
    figure, axes = plt.subplots(1, len(color), figsize=figsize, squeeze=False)
    for axis, key in zip(axes[0], color):
        sc.pl.embedding(adata, basis="spatial", color=[key], show=False, size=size,
                        ax=axis, marker=marker)
        axis.set_aspect("equal", adjustable="box")
    figure.tight_layout()


def load_ST_file(file_fold, count_file="filtered_feature_bc_matrix.h5", load_images=True, file_Adj=None):
    adata = sc.read_visium(file_fold, load_images=load_images, count_file=count_file)
    adata.var_names_make_unique()
    if not load_images:
        path = file_Adj or Path(file_fold) / "spatial/tissue_positions_list.csv"
        columns = ["barcode", "in_tissue", "array_row", "array_col",
                   "pxl_col_in_fullres", "pxl_row_in_fullres"]
        positions = pd.read_csv(path, header=None, names=columns, index_col="barcode")
        adata.obs = adata.obs.join(positions, how="left")
        coordinates = ["pxl_row_in_fullres", "pxl_col_in_fullres"]
        adata.obsm["spatial"] = adata.obs[coordinates].to_numpy()
        adata.obs.drop(columns=coordinates, inplace=True)
    return adata


def heter_count_cls(adata):
    """Count represented states, not distinct values in the count histogram."""
    adata.obs["heter_nct"] = np.count_nonzero(adata.obsm["ME"] > 0, axis=1)


def _mask(adata, masked_obs, selected, categories, colors, mask_color):
    key = f"{masked_obs}_masked"
    values = np.where(selected, np.asarray(adata.obs[masked_obs], dtype=object), "-1")
    adata.obs[key] = pd.Categorical(values, categories=[*categories, "-1"])
    adata.uns[f"{key}_colors"] = [*colors, mask_color]


def mask_adata_by_obs(adata, mask_list, masked_obs):
    labels = adata.obs[masked_obs]
    categories = labels.cat.categories
    keep = categories.isin(mask_list)
    colors = np.asarray(adata.uns[f"{masked_obs}_colors"])[keep]
    _mask(adata, masked_obs, labels.isin(mask_list), categories[keep], colors, "k")


def mask_adata_by_list(adata, mask_list, masked_obs, mask_color="k"):
    selected = np.isin(np.arange(adata.n_obs), mask_list)
    _mask(adata, masked_obs, selected, adata.obs[masked_obs].cat.categories,
          adata.uns[f"{masked_obs}_colors"], mask_color)


def plot_ims(adata_pixel, protein, save=None, log=True, title=True, dpi=500):
    size = int(np.sqrt(adata_pixel.n_obs))
    values = adata_pixel[:, protein].X
    image = (values.toarray() if issparse(values) else np.asarray(values)).reshape(size, size)
    plt.imshow(np.log1p(image) if log else image)
    plt.axis("off")
    if title:
        plt.title(protein)
    if save:
        plt.savefig(save, bbox_inches="tight", dpi=dpi)


def search_res(adata, target_num, start=0.4, step=0.1, tol=5e-3, max_run=10):
    resolution = start
    sc.tl.leiden(adata, resolution=resolution)
    count = len(set(adata.obs["leiden"]))
    for _ in range(max_run + 2):
        if count == target_num:
            break
        direction = 1 if count < target_num else -1
        candidate = resolution + direction * step
        sc.tl.leiden(adata, resolution=candidate)
        new_count = len(set(adata.obs["leiden"]))
        if new_count == target_num:
            return candidate
        if (new_count < target_num) == (count < target_num):
            resolution, count = candidate, new_count
        else:
            step /= 2
    return resolution
