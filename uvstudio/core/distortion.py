"""Verzerrungsanalyse der UV-Abbildung.

Für jedes Dreieck wird die Jacobi-Matrix der Abbildung 3D -> UV berechnet
(nach globaler Skalennormierung). Die Singulärwerte s1 >= s2 beschreiben
Streckung/Stauchung:

* Flächenverzerrung  = s1 * s2          (1 = flächentreu)
* Winkelverzerrung   = s1 / s2          (1 = konform/winkeltreu)
* Stretch (Anzeige)  = max(|log2(s1*s2)|, log2(s1/s2))  -> 0 = perfekt
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import MeshData, UVLayout


@dataclass
class DistortionResult:
    stretch: np.ndarray        # (M,) Anzeige-Wert, 0 = verzerrungsfrei
    area_ratio: np.ndarray     # (M,) s1*s2
    angle_ratio: np.ndarray    # (M,) s1/s2
    flipped: np.ndarray        # (M,) bool – gespiegelte Dreiecke
    stats: dict


def compute_distortion(mesh: MeshData, layout: UVLayout) -> DistortionResult:
    v = mesh.vertices
    f = mesh.faces
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=1)
    l1[l1 == 0] = 1e-30
    x_axis = e1 / l1[:, None]
    n = np.cross(e1, e2)
    a3 = 0.5 * np.linalg.norm(n, axis=1)
    y_axis = np.cross(n, x_axis)
    ly = np.linalg.norm(y_axis, axis=1)
    ly[ly == 0] = 1e-30
    y_axis /= ly[:, None]
    # lokale 2D-Koordinaten des 3D-Dreiecks
    q1 = np.stack([l1, np.zeros_like(l1)], 1)
    q2 = np.stack([np.einsum("ij,ij->i", e2, x_axis), np.einsum("ij,ij->i", e2, y_axis)], 1)

    uv = layout.uv_coords[layout.uv_faces]
    u1 = uv[:, 1] - uv[:, 0]
    u2 = uv[:, 2] - uv[:, 0]
    a2s = 0.5 * (u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0])
    a2 = np.abs(a2s)

    total3 = a3.sum()
    total2 = a2.sum()
    scale = np.sqrt(total2 / total3) if total3 > 0 and total2 > 0 else 1.0

    # J * Q = U  ->  J = U * Q^-1
    Q = np.stack([q1, q2], axis=2)        # (M,2,2) Spalten = Kanten
    U = np.stack([u1, u2], axis=2) / scale
    det = Q[:, 0, 0] * Q[:, 1, 1] - Q[:, 0, 1] * Q[:, 1, 0]
    valid = np.abs(det) > 1e-30
    Qinv = np.zeros_like(Q)
    Qinv[valid, 0, 0] = Q[valid, 1, 1] / det[valid]
    Qinv[valid, 1, 1] = Q[valid, 0, 0] / det[valid]
    Qinv[valid, 0, 1] = -Q[valid, 0, 1] / det[valid]
    Qinv[valid, 1, 0] = -Q[valid, 1, 0] / det[valid]
    J = U @ Qinv
    s = np.linalg.svd(J, compute_uv=False)  # (M,2)
    s1 = np.maximum(s[:, 0], 1e-12)
    s2 = np.maximum(s[:, 1], 1e-12)
    area_ratio = s1 * s2
    angle_ratio = s1 / s2
    stretch = np.maximum(np.abs(np.log2(area_ratio)), np.log2(angle_ratio))
    stretch[~valid] = 0.0

    # Orientierung je Insel: Mehrheitsrichtung zählt als korrekt
    flipped = np.zeros(len(f), bool)
    if layout.island_of_face is not None and layout.island_count:
        sign_sum = np.bincount(layout.island_of_face, a2s, minlength=layout.island_count)
        island_sign = np.sign(sign_sum)
        island_sign[island_sign == 0] = 1
        flipped = (np.sign(a2s) * island_sign[layout.island_of_face]) < 0
        flipped &= a2 > 1e-14
        # Gespiegelte Dreiecke als maximal verzerrt anzeigen
        stretch[flipped] = 2.0

    w = a3 / total3 if total3 > 0 else np.full(len(f), 1.0 / max(len(f), 1))
    stats = {
        "stretch_mean": float(np.sum(w * stretch)),
        "angle_distortion": float(np.sum(w * (angle_ratio - 1.0))),
        "area_distortion": float(np.sum(w * np.abs(np.log2(area_ratio)))),
        "good_fraction": float(np.sum(w[stretch < 0.15])),
        "flipped_count": int(flipped.sum()),
        "uv_coverage": float(_uv_coverage(layout)),
        "island_count": int(layout.island_count),
    }
    return DistortionResult(stretch, area_ratio, angle_ratio, flipped, stats)


def _uv_coverage(layout: UVLayout) -> float:
    uv = layout.uv_coords[layout.uv_faces]
    d1 = uv[:, 1] - uv[:, 0]
    d2 = uv[:, 2] - uv[:, 0]
    return float(np.sum(0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])))


def stretch_colormap(values: np.ndarray) -> np.ndarray:
    """Blau (verzerrungsfrei) -> Cyan -> Grün -> Gelb -> Rot (stark verzerrt)."""
    t = np.clip(values / 1.0, 0.0, 1.0)
    stops = np.array([0.0, 0.15, 0.35, 0.6, 1.0])
    cols = np.array([
        [0.18, 0.36, 0.95],
        [0.15, 0.75, 0.90],
        [0.25, 0.80, 0.35],
        [0.98, 0.82, 0.20],
        [0.92, 0.20, 0.18],
    ])
    out = np.empty((len(t), 3))
    for k in range(3):
        out[:, k] = np.interp(t, stops, cols[:, k])
    return out
