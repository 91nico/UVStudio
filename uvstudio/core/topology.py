"""Kanten-Topologie, Dihedralwinkel und Zusammenhangskomponenten."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Topology:
    edges: np.ndarray          # (E, 2) sortierte Vertex-Paare
    face_edges: np.ndarray     # (M, 3) Kantenindex für Kante (c, c+1) jedes Dreiecks
    edge_face_count: np.ndarray  # (E,)
    edge_f0: np.ndarray        # (E,) erstes angrenzendes Dreieck
    edge_f1: np.ndarray        # (E,) zweites angrenzendes Dreieck (-1 falls Rand/nonmanifold)
    dihedral: np.ndarray       # (E,) Winkel zwischen Flächennormalen in Grad (0 = flach)
    poly_internal: np.ndarray  # (E,) bool – Kante liegt innerhalb eines Quell-Polygons (Triangulierungsdiagonale)

    @property
    def boundary(self) -> np.ndarray:
        return self.edge_face_count == 1

    @property
    def manifold(self) -> np.ndarray:
        return self.edge_face_count == 2

    def edge_lookup(self) -> dict:
        return {(int(a), int(b)): i for i, (a, b) in enumerate(self.edges)}


def build_topology(vertices: np.ndarray, faces: np.ndarray,
                   poly_of_tri: np.ndarray | None = None) -> Topology:
    m = len(faces)
    he = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2)  # (3M,2)
    he_sorted = np.sort(he, axis=1)
    edges, inv, counts = np.unique(he_sorted, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    face_edges = inv.reshape(m, 3)
    face_of_he = np.repeat(np.arange(m), 3)

    order = np.argsort(inv, kind="stable")
    starts = np.zeros(len(edges) + 1, np.int64)
    starts[1:] = np.cumsum(counts)
    f0 = face_of_he[order[starts[:-1]]]
    f1 = np.full(len(edges), -1, np.int64)
    two = counts == 2
    f1[two] = face_of_he[order[starts[:-1][two] + 1]]

    # Flächennormalen
    v = vertices
    n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1
    n = n / ln
    dihedral = np.zeros(len(edges))
    if two.any():
        d = np.clip(np.einsum("ij,ij->i", n[f0[two]], n[f1[two]]), -1, 1)
        dihedral[two] = np.degrees(np.arccos(d))
    dihedral[~two] = 180.0

    poly_internal = np.zeros(len(edges), bool)
    if poly_of_tri is not None and two.any():
        poly_internal[two] = poly_of_tri[f0[two]] == poly_of_tri[f1[two]]

    return Topology(edges, face_edges, counts, f0, f1, dihedral, poly_internal)


def face_components(faces: np.ndarray, n_vertices: int) -> tuple[int, np.ndarray]:
    """Zusammenhangskomponenten über gemeinsame Vertices."""
    m = len(faces)
    if m == 0:
        return 0, np.zeros(0, np.int64)
    rows = np.repeat(np.arange(m), 3)
    cols = faces.reshape(-1) + m
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(m + n_vertices, m + n_vertices))
    n, labels = connected_components(g, directed=False)
    face_labels = labels[:m]
    _, face_labels = np.unique(face_labels, return_inverse=True)
    return int(face_labels.max() + 1), face_labels.reshape(-1)


def corner_index(face: int, corner: int) -> int:
    return face * 3 + corner


def split_vertices_along_edges(faces: np.ndarray, topo: Topology,
                               cut_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Schneidet das Netz entlang markierter Kanten auf.

    Ecken desselben Vertex werden zusammengeführt, wenn ihre Dreiecke über eine
    nicht geschnittene, mannigfaltige Kante benachbart sind. Ergebnis:
    (neue_faces (M,3), orig_vertex (V',)) – neue Vertex-IDs pro Fächer.
    """
    m = len(faces)
    n_corners = 3 * m
    keep = topo.manifold & ~cut_mask
    e_idx = np.nonzero(keep)[0]

    rows, cols = [], []
    if len(e_idx):
        f0 = topo.edge_f0[e_idx]
        f1 = topo.edge_f1[e_idx]
        a = topo.edges[e_idx, 0]
        b = topo.edges[e_idx, 1]
        for vert in (a, b):
            c0 = _corner_of(faces, f0, vert)
            c1 = _corner_of(faces, f1, vert)
            rows.append(f0 * 3 + c0)
            cols.append(f1 * 3 + c1)
    if rows:
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        g = coo_matrix((np.ones(len(r)), (r, c)), shape=(n_corners, n_corners))
        _, labels = connected_components(g, directed=False)
    else:
        labels = np.arange(n_corners)

    # Ecken verschiedener Original-Vertices dürfen nie zusammenfallen (sind sie auch nicht,
    # da nur Ecken desselben Vertex verbunden werden).
    uniq, new_ids = np.unique(labels, return_inverse=True)
    new_faces = new_ids.reshape(m, 3)
    orig = np.empty(len(uniq), np.int64)
    orig[new_ids] = faces.reshape(-1)
    return new_faces.astype(np.int64), orig


def _corner_of(faces: np.ndarray, f: np.ndarray, vert: np.ndarray) -> np.ndarray:
    tri = faces[f]
    return np.argmax(tri == vert[:, None], axis=1)
