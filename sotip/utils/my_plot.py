"""Display defaults and microenvironment composition plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import palettable
import scanpy as sc
import seaborn as sns


SMALL_SIZE = 8
MEDIUM_SIZE = 10
BIGGER_SIZE = 12
cls_cmp = palettable.cartocolors.qualitative.Bold_10.mpl_colors


def set_plot_style():
    """Apply the original SOTIP notebook style explicitly."""
    sc.set_figure_params(vector_friendly=False, format="pdf", transparent=True, dpi=200)
    sns.set_style("white")
    plt.rc("font", size=SMALL_SIZE)
    plt.rc("axes", titlesize=SMALL_SIZE, labelsize=MEDIUM_SIZE)
    plt.rc("xtick", labelsize=SMALL_SIZE)
    plt.rc("ytick", labelsize=SMALL_SIZE)
    plt.rc("legend", fontsize=SMALL_SIZE)
    plt.rc("figure", titlesize=BIGGER_SIZE)


def plot_ME_cluster(adata, cls_idx, ME_cls_obs, cls_obs):
    counts = adata.obsm["ME"][np.asarray(adata.obs[ME_cls_obs] == cls_idx)]
    states = adata.obs[cls_obs].cat.categories
    frame = pd.DataFrame({"type": np.tile(states, len(counts)), "count": counts.ravel()})
    sns.set_style("white")
    _, axis = plt.subplots(figsize=(10, 3))
    sns.barplot(x="type", y="count", data=frame, palette=adata.uns[f"{cls_obs}_colors"], ax=axis)
    axis.tick_params(axis="x", labelrotation=45)
    axis.set_title(f"ME cluster {cls_idx}")


def plot_ME_cluster_stacked(adata, intest_ME, ct_cls_obs, ME_cls_obs, ct_color, width=0.5):
    states = adata.obs[ct_cls_obs].cat.categories
    counts = adata.obsm["ME"]
    groups = adata.obs[ME_cls_obs]
    means = np.array([counts[np.asarray(groups == group)].mean(axis=0) for group in intest_ME])
    _, axis = plt.subplots()
    bottom = np.zeros(len(intest_ME))
    for index, state in enumerate(states):
        axis.bar(intest_ME, means[:, index], width, label=state, bottom=bottom, color=ct_color[index])
        bottom += means[:, index]
    axis.set_ylabel("count")
    axis.set_title("ME stacked bar plot")
    for spine in axis.spines.values():
        spine.set_visible(False)
    plt.show()
