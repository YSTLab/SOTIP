"""Voronoi visualization helpers for spatial annotations."""

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import seaborn as sns
from scipy.spatial import Voronoi


def voronoi_finite_polygons_2d(vor, radius=None):
    """Close infinite regions as in https://stackoverflow.com/a/20678647."""
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")
    regions = []
    vertices = vor.vertices.tolist()
    center = vor.points.mean(axis=0)
    if radius is None:
        radius = np.ptp(vor.points).max()
    ridges = {}
    for (left, right), (start, end) in zip(vor.ridge_points, vor.ridge_vertices):
        ridges.setdefault(left, []).append((right, start, end))
        ridges.setdefault(right, []).append((left, start, end))

    for point, region in enumerate(vor.point_region):
        original = vor.regions[region]
        if all(vertex >= 0 for vertex in original):
            regions.append(original)
            continue
        polygon = [vertex for vertex in original if vertex >= 0]
        for other, start, end in ridges[point]:
            if end < 0:
                start, end = end, start
            if start >= 0:
                continue
            tangent = vor.points[other] - vor.points[point]
            tangent /= np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            midpoint = vor.points[[point, other]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, normal)) * normal
            polygon.append(len(vertices))
            vertices.append((vor.vertices[end] + direction * radius).tolist())
        offsets = np.asarray([vertices[vertex] for vertex in polygon])
        offsets -= offsets.mean(axis=0)
        angles = np.arctan2(offsets[:, 1], offsets[:, 0])
        regions.append(np.asarray(polygon)[np.argsort(angles)].tolist())
    return regions, np.asarray(vertices)


def plot_voronoi(points, colors, invert_y=True, edge_color="facecolor",
                 line_width=0.1, alpha=1, size_max=np.inf):
    from shapely.geometry import MultiPoint, Polygon

    points = np.array(points, copy=True)
    if invert_y:
        points[:, 1] = max(points[:, 1]) - points[:, 1]
    regions, vertices = voronoi_finite_polygons_2d(Voronoi(points))
    mask = MultiPoint(points).convex_hull
    if not isinstance(alpha, list):
        alpha = [alpha] * len(points)
    areas = []
    for index, (region, opacity) in enumerate(zip(regions, alpha)):
        polygon = Polygon(vertices[region]).intersection(mask)
        areas.append(polygon.area)
        if polygon.area < size_max:
            color = colors[index]
            outline = color if edge_color == "facecolor" else edge_color
            plt.fill(*np.asarray(polygon.boundary.coords)[:-1].T, alpha=opacity,
                     edgecolor=outline, linewidth=line_width, facecolor=color)
    return areas


def draw_voronoi_scatter(spot, c, voronoi_palette=None, scatter_palette="voronoi",
                         X="X:X", Y="Y:Y", voronoi_hue="neighborhood10", scatter_hue="ClusterName",
                         figsize=(5, 5), voronoi_kwargs=None, scatter_kwargs=None):
    if voronoi_palette is None:
        voronoi_palette = sns.color_palette("bright")
    if scatter_palette == "voronoi":
        scatter_palette = voronoi_palette
        scatter_hue = voronoi_hue
    options = {"alpha": 0.3 if len(c) else 1, **(voronoi_kwargs or {})}
    plt.figure(figsize=figsize)
    colors = [voronoi_palette[index] for index in spot[voronoi_hue]]
    areas = plot_voronoi(spot[[X, Y]].values, colors, **options)
    if len(c):
        scatter = {"s": 50, "alpha": 1, "marker": ".", **(scatter_kwargs or {})}
        if "c" not in scatter:
            scatter["c"] = [scatter_palette[index] for index in c[scatter_hue]]
        plt.scatter(x=c[X], y=max(spot[Y]) - c[Y].values, **scatter)
    plt.axis("off")
    return areas


def plot_voronoi_by_adata(adata, cls_obs, spatial_obs):
    sc.pl.embedding(adata, basis=spatial_obs, color=cls_obs)
    colors = adata.uns[f"{cls_obs}_colors"]
    plot_voronoi(adata.obsm[spatial_obs], [colors[index] for index in adata.obs[cls_obs].cat.codes])
    plt.axis("off")
