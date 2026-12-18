"""Zentrale Mesh-Datenstruktur.

Intern wird immer mit einem verschweißten (welded) Dreiecksnetz gearbeitet.
Die ursprünglichen Polygone (Quads/N-Gons) werden mitgeführt, damit beim
Export nach Blender die Topologie erhalten bleibt.

Koordinatensystem intern: Y-up, rechtshändig (wie glTF / OpenGL).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class UVLayout:
    """UV-Koordinaten pro Dreiecksecke, indiziert über UV-Vertices.

    uv_faces[f, c]   -> Index in uv_coords für Ecke c von Dreieck f
    uv_coords[u]     -> (u, v) Koordinate
    uv_vert[u]       -> zugehöriger 3D-Vertex-Index
    """

    uv_faces: np.ndarray          # (M, 3) int64
    uv_coords: np.ndarray         # (U, 2) float64
    uv_vert: np.ndarray           # (U,)  int64
    island_of_face: np.ndarray = field(default=None)  # (M,) int64
    island_count: int = 0
    source: str = ""

    def copy(self) -> "UVLayout":
        return UVLayout(
            self.uv_faces.copy(),
            self.uv_coords.copy(),
            self.uv_vert.copy(),
            None if self.island_of_face is None else self.island_of_face.copy(),
            self.island_count,
            self.source,
        )

    def corner_uvs(self) -> np.ndarray:
        """(M, 3, 2) UV-Koordinaten pro Dreiecksecke."""
        return self.uv_coords[self.uv_faces]


@dataclass
class MeshData:
    name: str
    vertices: np.ndarray                    # (N, 3) float64
    faces: np.ndarray                       # (M, 3) int64, Dreiecke
    poly_of_tri: np.ndarray                 # (M,) int64 – Ursprungs-Polygon jedes Dreiecks
    poly_verts: np.ndarray                  # (L,) int64 – flache Vertex-Liste aller Polygone
    poly_start: np.ndarray                  # (P+1,) int64 – Offsets in poly_verts
    source_path: str = ""
    source_format: str = ""
    imported_seams: Optional[np.ndarray] = None   # (K, 2) Kanten aus der Quelldatei
    imported_uv: Optional[UVLayout] = None
    object_names: list = field(default_factory=list)

    # ------------------------------------------------------------------
    @property
    def vertex_count(self) -> int:
        return int(len(self.vertices))

    @property
    def triangle_count(self) -> int:
        return int(len(self.faces))

    @property
    def polygon_count(self) -> int:
        return int(len(self.poly_start) - 1)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def dimensions(self) -> np.ndarray:
        lo, hi = self.bounds()
        return hi - lo

    def face_normals(self) -> np.ndarray:
        v = self.vertices
        f = self.faces
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln == 0] = 1.0
        return n / ln

    def face_areas(self) -> np.ndarray:
        v = self.vertices
        f = self.faces
        return 0.5 * np.linalg.norm(
            np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1
        )


# ----------------------------------------------------------------------
def triangulate_polygons(poly_verts: np.ndarray, poly_start: np.ndarray,
                         vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangulierung (Fan für konvexe Polygone, Ear-Clipping für N-Gons > 4)."""
    sizes = np.diff(poly_start)
    tris = []
    owner = []

    # Schnellpfad: Dreiecke und Quads vektorisiert
    tri_idx = np.nonzero(sizes == 3)[0]
    if len(tri_idx):
        s = poly_start[tri_idx]
        tris.append(np.stack([poly_verts[s], poly_verts[s + 1], poly_verts[s + 2]], axis=1))
        owner.append(tri_idx)

    quad_idx = np.nonzero(sizes == 4)[0]
    if len(quad_idx):
        s = poly_start[quad_idx]
        a, b, c, d = (poly_verts[s + k] for k in range(4))
        # kürzere Diagonale wählen -> bessere Dreiecke
        dac = np.linalg.norm(vertices[a] - vertices[c], axis=1)
        dbd = np.linalg.norm(vertices[b] - vertices[d], axis=1)
        use_ac = dac <= dbd
        t1 = np.where(use_ac[:, None], np.stack([a, b, c], 1), np.stack([a, b, d], 1))
        t2 = np.where(use_ac[:, None], np.stack([a, c, d], 1), np.stack([b, c, d], 1))
        tris.append(t1)
        tris.append(t2)
        owner.append(quad_idx)
        owner.append(quad_idx)

    ngon_idx = np.nonzero(sizes > 4)[0]
    if len(ngon_idx):
        nt, no = [], []
        for p in ngon_idx:
            loop = poly_verts[poly_start[p]:poly_start[p + 1]]
            for t in _ear_clip(loop, vertices):
                nt.append(t)
                no.append(p)
        if nt:
            tris.append(np.asarray(nt, dtype=np.int64))
            owner.append(np.asarray(no, dtype=np.int64))

    if not tris:
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    faces = np.concatenate(tris).astype(np.int64)
    own = np.concatenate(owner).astype(np.int64)
    order = np.argsort(own, kind="stable")
    return faces[order], own[order]


def _ear_clip(loop: np.ndarray, vertices: np.ndarray) -> list:
    pts3 = vertices[loop]
    # Newell-Normale
    n = np.zeros(3)
    for i in range(len(pts3)):
        a, b = pts3[i], pts3[(i + 1) % len(pts3)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]),
                       (a[2] - b[2]) * (a[0] + b[0]),
                       (a[0] - b[0]) * (a[1] + b[1])])
    if np.linalg.norm(n) < 1e-20:
        return [(loop[0], loop[i], loop[i + 1]) for i in range(1, len(loop) - 1)]
    n /= np.linalg.norm(n)
    ax = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, ax); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    p2 = np.stack([pts3 @ u, pts3 @ v], 1)

    idx = list(range(len(loop)))
    out = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        found = False
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = p2[i0], p2[i1], p2[i2]
            if cross(a, b, c) <= 1e-14:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = p2[j]
                if cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0:
                    ok = False
                    break
            if ok:
                out.append((loop[i0], loop[i1], loop[i2]))
                idx.pop(k)
                found = True
                break
        if not found:
            break
    if len(idx) >= 3:
        for k in range(1, len(idx) - 1):
            out.append((loop[idx[0]], loop[idx[k]], loop[idx[k + 1]]))
    return out


def weld_vertices(vertices: np.ndarray, tol_rel: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Verschweißt positionsgleiche Vertices. Gibt (neue_vertices, remap) zurück."""
    if len(vertices) == 0:
        return vertices, np.zeros(0, np.int64)
    extent = float(np.max(vertices.max(0) - vertices.min(0))) or 1.0
    q = np.round(vertices / (extent * tol_rel)).astype(np.int64)
    _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    # Reihenfolge nach erstem Auftreten stabil halten
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    remap = rank[inverse]
    new_v = vertices[first[order]]
    return new_v, remap


def build_mesh(name: str, vertices: np.ndarray, poly_verts: np.ndarray,
               poly_start: np.ndarray, weld: bool = True, **kw) -> MeshData:
    vertices = np.asarray(vertices, dtype=np.float64)
    poly_verts = np.asarray(poly_verts, dtype=np.int64)
    poly_start = np.asarray(poly_start, dtype=np.int64)

    remap = None
    if weld:
        vertices, remap = weld_vertices(vertices)
        poly_verts = remap[poly_verts]

    # Degenerierte Polygone (doppelte Vertices nach dem Verschweißen) bereinigen
    sizes = np.diff(poly_start)
    new_pv, new_ps = [], [0]
    clean = True
    for p in range(len(sizes)):
        loop = poly_verts[poly_start[p]:poly_start[p + 1]]
        if len(np.unique(loop)) != len(loop):
            clean = False
            break
    if not clean:
        for p in range(len(sizes)):
            loop = list(poly_verts[poly_start[p]:poly_start[p + 1]])
            dedup = [loop[i] for i in range(len(loop)) if loop[i] != loop[i - 1]]
            if len(dedup) >= 3 and len(set(dedup)) == len(dedup):
                new_pv.extend(dedup)
                new_ps.append(len(new_pv))
        poly_verts = np.asarray(new_pv, np.int64)
        poly_start = np.asarray(new_ps, np.int64)

    faces, owner = triangulate_polygons(poly_verts, poly_start, vertices)

    # Flächenlose Dreiecke entfernen
    if len(faces):
        a = vertices[faces[:, 1]] - vertices[faces[:, 0]]
        b = vertices[faces[:, 2]] - vertices[faces[:, 0]]
        area = np.linalg.norm(np.cross(a, b), axis=1)
        keep = area > (area.max() * 1e-12 if area.max() > 0 else -1)
        faces, owner = faces[keep], owner[keep]

    # Unbenutzte Vertices entfernen
    used = np.zeros(len(vertices), bool)
    used[faces.reshape(-1)] = True
    used[poly_verts] = True
    if not used.all():
        new_index = np.cumsum(used) - 1
        vertices = vertices[used]
        faces = new_index[faces]
        poly_verts = new_index[poly_verts]
        if remap is not None:
            remap = np.where(used[remap], new_index[remap], -1)

    mesh = MeshData(name=name, vertices=vertices, faces=faces, poly_of_tri=owner,
                    poly_verts=poly_verts, poly_start=poly_start, **kw)
    mesh._weld_remap = remap  # type: ignore[attr-defined]
    return mesh
