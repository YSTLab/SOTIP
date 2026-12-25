"""SOTIP spatial microenvironment analysis."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from sklearn.metrics import adjusted_rand_score

from .DMA import get_bernoulli_entropy, get_EH_pd, get_unique_dict
from .MED import (
    MED,
    MED_multi,
    MED_phEMD,
    MED_phEMD_mp,
    MED_phEMD_mp_v2,
    MEidx2ME,
    cal_ME_heterogeneity,
    cal_permuted_ME_heterogeneity,
    get_cls_center,
    get_ground_distance,
    plot_ME_cluster,
    plot_ME_cluster_stacked,
    prepare_boundary_id,
    test_polar,
)
from .merge_cls import merge_cls, merge_cls_paga
from .utils.my_plot import BIGGER_SIZE, MEDIUM_SIZE, SMALL_SIZE, cls_cmp, set_plot_style
from . import extra, modules, utils
from .extra.heterogeneity import polarization
from .modules import expression_graph, prepare_microenvironments, spatial_domains, spatial_domain_mapping
from .modules.transport import pairwise_emd
from .utils import (
    generate_spatial_mat,
    heter_count_cls,
    load_ST_file,
    mask_adata_by_list,
    mask_adata_by_obs,
    plot_ims,
    plot_matrix,
    plot_scanpy_spatial_equal,
    search_res,
)
from .utils.voronoi import (
    draw_voronoi_scatter,
    plot_voronoi,
    plot_voronoi_by_adata,
    voronoi_finite_polygons_2d,
)
