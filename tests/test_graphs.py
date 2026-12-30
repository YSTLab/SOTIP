"""Regression cases for spatial, state and microenvironment graphs."""

import unittest

import anndata as ad
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix

import sotip as st
from sotip.modules.core import _emd_graph
from sotip.modules.ground_distance import _guided_distance


def guided(x, edges, threshold=0.5):
    return _guided_distance({
        "pos": np.column_stack([x, np.zeros(len(x))]),
        "connectivities": csr_matrix(edges),
    }, threshold)


class GraphTests(unittest.TestCase):
    def test_spatial_units(self):
        a = ad.AnnData(np.ones((3, 1)))
        a.obs["state"] = pd.Categorical(list("ABC"))
        for scale in (1, 10):
            a.obsm["spatial"] = np.array([[0.9, 0], [1.1, 0], [0, 0]]) * scale
            st.MED(a, "state", 2, list("ABC"))
            assert_array_equal(a.obsm["ME"][0], [1, 1, 0])

    def test_isolate_is_independent_of_state_order(self):
        x = np.array([0, 2, 3])
        edges = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
        expected = np.array([[0, 2, 4], [2, 0, 4], [4, 4, 0]])
        for order in ([0, 1, 2], [1, 0, 2], [2, 0, 1]):
            for threshold in (0, 0.5):
                ix = np.ix_(order, order)
                assert_allclose(guided(x[order], edges[ix], threshold), expected[ix])

    def test_tied_positive_links_and_empty_graph(self):
        edges = [[0, 1, .2], [1, 0, .2], [.2, .2, 0]]
        assert_allclose(guided([0, 3, 1], edges), [[0, 3, 1], [3, 0, 2], [1, 2, 0]])
        with self.assertRaisesRegex(ValueError, "disconnected"):
            guided([0, 1], np.zeros((2, 2)))
        assert_array_equal(guided([0], [[0]]), [[0]])

    def test_zero_cost_neighbors(self):
        m = np.repeat(np.arange(2), 3)
        distances = np.abs(m[:, None] - m).astype(float)
        for k in (2, 3, 4):
            d, g = _emd_graph(distances, k)
            assert_array_equal(np.diff(d.indptr), np.full(6, k - 1))
            self.assertEqual(np.count_nonzero(d.data == 0), 6 * min(2, k - 1))
            for i in range(6):
                cols = d[i].indices
                self.assertNotIn(i, cols)
                self.assertTrue(np.all(g[i, cols].toarray() > 0))

    def test_disjoint_domains(self):
        a = ad.AnnData(np.ones((6, 1)))
        a.uns["neighbors"] = {
            "params": {"n_neighbors": 3, "method": "umap"},
            "connectivities_key": "connectivities", "distances_key": "distances",
        }
        a.obsp["ME_EMD_mat"] = st.pairwise_emd(
            [[1, 0]] * 3 + [[0, 1]] * 3, [[0, 1], [1, 0]]
        )
        st.spatial_domains(a, n_neighbors=3, min_cls=2)
        self.assertEqual(a.obs["leiden_EMD_merge"].nunique(), 2)
        self.assertEqual(a.uns["paga"]["connectivities"].nnz, 0)
        self.assertEqual(a.uns["paga"]["groups"], "leiden_EMD_merge")
        self.assertEqual(a.obsp["distances"].nnz, 12)
        with self.assertRaisesRegex(ValueError, "no distinct pair"):
            st.spatial_domains(a, n_neighbors=3, min_cls=1)
