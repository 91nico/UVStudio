"""UV-Inseln: Erkennung und Transformationen."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import UVLayout


def compute_islands(layout: UVLayout) -> UVLayout:
    m = len(layout.uv_faces)
    n_uv = len(layout.uv_coords)
    if m == 0:
        layout.island_of_face = np.zeros(0, np.int64)
        layout.island_count = 0
        return layout
    rows = np.repeat(np.arange(m), 3)
    cols = layout.uv_faces.reshape(-1) + m
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(m + n_uv, m + n_uv))
    _, labels = connected_components(g, directed=False)
    _, face_lab = np.unique(labels[:m], return_inverse=True)
    layout.island_of_face = face_lab.reshape(-1).astype(np.int64)
    layout.island_count = int(face_lab.max() + 1)
    return layout


def island_uv_indices(layout: UVLayout, island: int) -> np.ndarray:
    faces = np.nonzero(layout.island_of_face == island)[0]
    return np.unique(layout.uv_faces[faces].reshape(-1))


def islands_uv_index_lists(layout: UVLayout) -> list:
    """Liste der UV-Vertex-Indizes pro Insel (effizient für alle Inseln)."""
    uv_island = np.full(len(layout.uv_coords), -1, np.int64)
    uv_island[layout.uv_faces.reshape(-1)] = np.repeat(layout.island_of_face, 3)
    order = np.argsort(uv_island, kind="stable")
    sorted_isl = uv_island[order]
    valid = sorted_isl >= 0
    order, sorted_isl = order[valid], sorted_isl[valid]
    bounds = np.searchsorted(sorted_isl, np.arange(layout.island_count + 1))
    return [order[bounds[i]:bounds[i + 1]] for i in range(layout.island_count)]


def convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Monotone-Chain-Hülle, gibt Hüllpunkte gegen den Uhrzeigersinn zurück."""
    pts = np.unique(pts, axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(points):
        h = []
        for p in points:
            while len(h) >= 2:
                o, a = h[-2], h[-1]
                if (a[0] - o[0]) * (p[1] - o[1]) - (a[1] - o[1]) * (p[0] - o[0]) <= 0:
                    h.pop()
                else:
                    break
            h.append(p)
        return h

    lower = half(pts)
    upper = half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def min_area_rect_angle(pts: np.ndarray) -> float:
    """Rotationswinkel (rad), der die Punktwolke auf das kleinste achsparallele Rechteck dreht."""
    hull = convex_hull_2d(pts)
    if len(hull) < 3:
        if len(hull) == 2:
            d = hull[1] - hull[0]
            return -np.arctan2(d[1], d[0])
        return 0.0
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2))
    best, best_a = np.inf, 0.0
    for a in angles:
        c, s = np.cos(-a), np.sin(-a)
        r = hull @ np.array([[c, s], [-s, c]])
        w, h = r.max(0) - r.min(0)
        area = w * h
        if area < best - 1e-12:
            best, best_a = area, -a
    return float(best_a)


def rotate_points(pts: np.ndarray, angle: float, center: np.ndarray | None = None) -> np.ndarray:
    if center is None:
        center = (pts.max(0) + pts.min(0)) / 2
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    return (pts - center) @ rot.T + center


def island_areas(mesh_vertices: np.ndarray, mesh_faces: np.ndarray, layout: UVLayout):
    """(3D-Fläche, UV-Fläche) pro Insel."""
    v = mesh_vertices
    f = mesh_faces
    a3 = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    uv = layout.uv_coords[layout.uv_faces]
    d1 = uv[:, 1] - uv[:, 0]
    d2 = uv[:, 2] - uv[:, 0]
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    n = layout.island_count
    return (np.bincount(layout.island_of_face, a3, minlength=n),
            np.bincount(layout.island_of_face, a2, minlength=n))
