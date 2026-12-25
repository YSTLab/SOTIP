"""Compatibility imports for the original sotip.MED module."""

from .modules.ground_distance import get_cls_center, get_ground_distance
from .modules.heterogeneity import cal_ME_heterogeneity
from .extra import (
    cal_permuted_ME_heterogeneity,
    prepare_boundary_id,
    test_polar,
)
from .modules.microenvironment import MED, MED_multi, MEidx2ME
from .utils.my_plot import plot_ME_cluster, plot_ME_cluster_stacked
from .modules.transport import MED_phEMD, MED_phEMD_mp, MED_phEMD_mp_v2
