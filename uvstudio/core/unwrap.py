"""Seam-Berechnung und UV-Entfaltung (xatlas oder Blender)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import xatlas

from .islands import compute_islands
from .mesh import MeshData, UVLayout
from .profiles import UnwrapProfile
from .topology import Topology, split_vertices_along_edges


@dataclass
class UnwrapSettings:
    backend: str = "xatlas"          # "xatlas" | "blender"
    resolution: int = 2048
    padding_px: int = 8
    rotate_islands: bool = True
    high_quality_pack: bool = False  # xatlas bruteForce (sehr langsam)
    strict_seams: bool = False       # xatlas darf keine zusätzlichen Seams setzen (sofern möglich)
    blender_method: str = ""         # leer = aus Profil


# ----------------------------------------------------------------------
# Seams
# ----------------------------------------------------------------------
def sharp_edge_seams(topo: Topology, angle_deg: float, protect_diagonals: bool = True) -> np.ndarray:
    mask = topo.manifold & (topo.dihedral >= angle_deg)
    if protect_diagonals:
        mask &= ~topo.poly_internal
    return mask


def seams_from_layout(topo: Topology, faces: np.ndarray, layout: UVLayout) -> np.ndarray:
    """Kanten, an denen die UV-Abbildung aufgeschnitten ist."""
    mask = np.zeros(len(topo.edges), bool)
    man = np.nonzero(topo.manifold)[0]
    if len(man) == 0:
        return mask
    f0 = topo.edge_f0[man]
    f1 = topo.edge_f1[man]
    for col in (0, 1):
        vert = topo.edges[man, col]
        c0 = np.argmax(faces[f0] == vert[:, None], axis=1)
        c1 = np.argmax(faces[f1] == vert[:, None], axis=1)
        u0 = layout.uv_faces[f0, c0]
        u1 = layout.uv_faces[f1, c1]
        mask[man] |= u0 != u1
    return mask


def _chart_options(profile: UnwrapProfile, strict: bool = False) -> xatlas.ChartOptions:
    co = xatlas.ChartOptions()
    co.max_cost = float(profile.max_cost) if not strict else 1e9
    co.normal_deviation_weight = float(profile.normal_deviation_weight)
    co.roundness_weight = float(profile.roundness_weight)
    co.straightness_weight = float(profile.straightness_weight)
    co.normal_seam_weight = float(profile.normal_seam_weight)
    co.texture_seam_weight = float(profile.texture_seam_weight)
    co.max_iterations = int(profile.max_iterations)
    co.fix_winding = True
    return co


def _run_xatlas(vertices: np.ndarray, faces: np.ndarray, chart_opts, pack_opts):
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices.astype(np.float32), faces.astype(np.uint32))
    atlas.generate(chart_opts, pack_opts)
    vmap, indices, uvs = atlas[0]
    return atlas, vmap.astype(np.int64), indices.astype(np.int64), uvs.astype(np.float64)


def _cut_and_run(mesh: MeshData, topo: Topology, seam_mask: np.ndarray,
                 chart_opts, pack_opts) -> tuple[UVLayout, object]:
    cut_faces, orig = split_vertices_along_edges(mesh.faces, topo, seam_mask)
    atlas, vmap, indices, uvs = _run_xatlas(mesh.vertices[orig], cut_faces, chart_opts, pack_opts)
    if len(indices) != len(mesh.faces):
        raise RuntimeError("xatlas hat die Dreiecksanzahl verändert – Mesh ist fehlerhaft.")
    # xatlas erhält die Dreiecksreihenfolge; Ecken prüfen
    uv_vert = orig[vmap]
    check = uv_vert[indices]
    if not np.array_equal(check, mesh.faces):
        # Eckenreihenfolge pro Dreieck angleichen (fix_winding kann rotieren/spiegeln)
        indices = _align_corners(indices, uv_vert, mesh.faces)
    # xatlas verbindet kolokale Vertices intern wieder; doppelte UV-Vertices mit identischer
    # Position werden daher verschmolzen, damit Inseln der echten UV-Topologie entsprechen.
    layout = layout_from_corner_uvs(mesh, uvs[indices], "xatlas")
    return layout, atlas


def _align_corners(indices, uv_vert, faces):
    out = np.empty_like(indices)
    verts = uv_vert[indices]
    for c in range(3):
        match = verts == faces[:, c:c + 1]
        col = np.argmax(match, axis=1)
        if not match[np.arange(len(faces)), col].all():
            raise RuntimeError("Zuordnung der xatlas-Ausgabe zum Mesh fehlgeschlagen.")
        out[:, c] = indices[np.arange(len(faces)), col]
    return out


def compute_auto_seams(mesh: MeshData, topo: Topology, profile: UnwrapProfile,
                       sharp_angle: float | None = None,
                       keep_mask: np.ndarray | None = None) -> np.ndarray:
    """Automatische Seams: harte Kanten (Profilwinkel) + xatlas-Chart-Grenzen."""
    angle = profile.sharp_angle if sharp_angle is None else sharp_angle
    base = sharp_edge_seams(topo, angle, profile.respect_poly_diagonals)
    if keep_mask is not None:
        base |= keep_mask
    po = xatlas.PackOptions()
    po.resolution = 256
    po.padding = 1
    po.bruteForce = False
    layout, _ = _cut_and_run(mesh, topo, base, _chart_options(profile), po)
    seams = seams_from_layout(topo, mesh.faces, layout) | base
    return seams


def unwrap_xatlas(mesh: MeshData, topo: Topology, seam_mask: np.ndarray,
                  profile: UnwrapProfile, settings: UnwrapSettings) -> tuple[UVLayout, dict]:
    t0 = time.perf_counter()
    po = xatlas.PackOptions()
    po.resolution = int(settings.resolution)
    po.padding = int(settings.padding_px)
    po.bruteForce = bool(settings.high_quality_pack)
    po.rotate_charts = bool(settings.rotate_islands)
    po.rotate_charts_to_axis = bool(profile.rotate_to_axis and settings.rotate_islands)
    po.bilinear = True
    po.blockAlign = False
    layout, atlas = _cut_and_run(mesh, topo, seam_mask, _chart_options(profile, settings.strict_seams), po)
    # xatlas liefert normierte UVs in [0,1]; Bildhöhe != Breite kann vorkommen -> auf Quadrat skalieren
    w, h = atlas.width, atlas.height
    if w and h and w != h:
        s = max(w, h)
        layout.uv_coords[:, 0] *= w / s
        layout.uv_coords[:, 1] *= h / s
    layout.source = "xatlas"
    info = {
        "backend": "xatlas",
        "time": time.perf_counter() - t0,
        "atlas_size": (int(w), int(h)),
        "utilization": _utilization(atlas),
        "charts": int(atlas.chart_count),
    }
    return layout, info


def _utilization(atlas) -> float:
    u = atlas.utilization
    try:
        return float(u)
    except TypeError:
        return float(u[0]) if len(u) else 0.0


def layout_from_corner_uvs(mesh: MeshData, corner_uv: np.ndarray, source: str) -> UVLayout:
    """Baut ein UVLayout aus UVs pro Dreiecksecke (z. B. aus Blender) – Ecken mit gleichem
    Vertex und gleicher UV werden zu einem UV-Vertex verschmolzen."""
    m = len(mesh.faces)
    verts = mesh.faces.reshape(-1)
    uv = corner_uv.reshape(-1, 2)
    q = np.round(uv * 1e6).astype(np.int64)
    key = np.stack([verts, q[:, 0], q[:, 1]], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    layout = UVLayout(uv_faces=inv.reshape(m, 3), uv_coords=uv[first].astype(np.float64),
                      uv_vert=verts[first].astype(np.int64), source=source)
    compute_islands(layout)
    return layout


def unwrap_blender(mesh: MeshData, topo: Topology, seam_mask: np.ndarray,
                   profile: UnwrapProfile, settings: UnwrapSettings, bridge) -> tuple[UVLayout, dict]:
    t0 = time.perf_counter()
    method = settings.blender_method or profile.blender_method
    seam_edges = topo.edges[seam_mask]
    corner_uv, used_method = bridge.unwrap(
        mesh.vertices, mesh.faces, seam_edges, method=method,
        margin=settings.padding_px / settings.resolution,
        rotate=settings.rotate_islands)
    layout = layout_from_corner_uvs(mesh, corner_uv, "blender")
    info = {"backend": f"Blender ({used_method})", "time": time.perf_counter() - t0,
            "charts": layout.island_count}
    return layout, info
