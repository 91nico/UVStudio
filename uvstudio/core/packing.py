"""UV-Island-Packing.

1. Texeldichte angleichen (jede Insel erhält dieselbe UV-Fläche pro 3D-Fläche)
2. Inseln optional auf ihr minimales Rechteck ausrichten (Rotating Calipers)
3. Skyline-Bottom-Left-Packing mit Suche nach der besten Behälterbreite
4. Gleichmäßige Skalierung in den Bereich [0,1]² inkl. Pixel-Padding
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .islands import (convex_hull_2d, island_areas, islands_uv_index_lists,
                      min_area_rect_angle, rotate_points)
from .mesh import MeshData, UVLayout


@dataclass
class PackSettings:
    resolution: int = 2048
    padding_px: float = 8.0
    rotate: bool = True              # auf minimales Rechteck drehen
    allow_flip_90: bool = True       # zusätzlich 90°-Drehung für bessere Füllung
    normalize_density: bool = True
    margin_px: float = 4.0           # Rand zum UV-Bereich


def _skyline_pack(sizes: np.ndarray, bin_w: float, allow_rot: bool):
    """Platziert Rechtecke (w,h) bottom-left in einer Skyline. Gibt (positions, rotated, height) zurück."""
    n = len(sizes)
    order = np.argsort(-np.maximum(sizes[:, 0], sizes[:, 1]) * 1e6 - sizes[:, 1], kind="stable")
    sky = [[0.0, 0.0, bin_w]]  # Segmente: x, y, width
    pos = np.zeros((n, 2))
    rot = np.zeros(n, bool)
    top = 0.0

    def fit(seg_i, w):
        x = sky[seg_i][0]
        if x + w > bin_w + 1e-9:
            return None
        y = 0.0
        rem = w
        j = seg_i
        while rem > 1e-12:
            if j >= len(sky):
                return None
            y = max(y, sky[j][1])
            rem -= sky[j][2]
            j += 1
        return y

    for idx in order:
        w0, h0 = sizes[idx]
        cands = [(w0, h0, False)]
        if allow_rot and abs(w0 - h0) > 1e-12:
            cands.append((h0, w0, True))
        best = None
        for (w, h, r) in cands:
            if w > bin_w + 1e-9:
                continue
            for si in range(len(sky)):
                y = fit(si, w)
                if y is None:
                    continue
                score = (y + h, sky[si][0])
                if best is None or score < best[0]:
                    best = (score, si, y, w, h, r)
        if best is None:  # passt nicht in die Breite -> erzwingen
            w, h, r = cands[0]
            best = ((top + h, 0.0), 0, top, w, h, r)
            sky = [[0.0, top, bin_w]]
        _, si, y, w, h, r = best
        x = sky[si][0]
        pos[idx] = (x, y)
        rot[idx] = r
        top = max(top, y + h)
        # Skyline aktualisieren
        new_seg = [x, y + h, w]
        end = x + w
        new_sky = []
        for seg in sky:
            sx, sy, sw = seg
            se = sx + sw
            if se <= x + 1e-12 or sx >= end - 1e-12:
                new_sky.append(seg)
            else:
                if sx < x:
                    new_sky.append([sx, sy, x - sx])
                if se > end:
                    new_sky.append([end, sy, se - end])
        new_sky.append(new_seg)
        new_sky.sort(key=lambda s: s[0])
        # benachbarte gleich hohe Segmente zusammenfassen
        merged = []
        for seg in new_sky:
            if merged and abs(merged[-1][1] - seg[1]) < 1e-12 and \
                    abs(merged[-1][0] + merged[-1][2] - seg[0]) < 1e-12:
                merged[-1][2] += seg[2]
            else:
                merged.append(seg)
        sky = merged
    return pos, rot, top


def pack_islands(mesh: MeshData, layout: UVLayout, settings: PackSettings,
                 only_islands: np.ndarray | None = None) -> UVLayout:
    """Ordnet alle Inseln neu an. Gibt ein neues UVLayout zurück."""
    out = layout.copy()
    n = out.island_count
    if n == 0:
        return out
    groups = islands_uv_index_lists(out)
    coords = out.uv_coords

    # 1) Texeldichte angleichen
    if settings.normalize_density:
        a3, a2 = island_areas(mesh.vertices, mesh.faces, out)
        for i, idx in enumerate(groups):
            if len(idx) == 0 or a2[i] <= 1e-20 or a3[i] <= 1e-20:
                continue
            s = np.sqrt(a3[i] / a2[i])
            c = coords[idx].mean(0)
            coords[idx] = (coords[idx] - c) * s + c

    # 2) Ausrichten + Bounding Boxes
    sizes = np.zeros((n, 2))
    mins = np.zeros((n, 2))
    for i, idx in enumerate(groups):
        if len(idx) == 0:
            continue
        pts = coords[idx]
        if settings.rotate:
            ang = min_area_rect_angle(pts)
            if abs(ang) > 1e-9:
                pts = rotate_points(pts, ang)
            w, h = pts.max(0) - pts.min(0)
            if h > w:  # liegend orientieren
                pts = rotate_points(pts, np.pi / 2)
            coords[idx] = pts
        mins[i] = pts.min(0)
        sizes[i] = pts.max(0) - pts.min(0)

    total_area = float(np.sum(sizes[:, 0] * sizes[:, 1]))
    if total_area <= 0:
        return out

    # 3) Padding hängt von der Endskalierung ab -> zweimal iterieren
    usable = 1.0 - 2.0 * settings.margin_px / settings.resolution
    scale_guess = usable / np.sqrt(total_area / 0.75)
    best = None
    for _ in range(3):
        pad = settings.padding_px / settings.resolution / max(scale_guess, 1e-12)
        padded = sizes + pad
        pad_area = float(np.sum(padded[:, 0] * padded[:, 1]))
        max_w = float(padded[:, 0].max())
        best = None
        base = np.sqrt(pad_area)
        for f in (0.8, 0.9, 1.0, 1.08, 1.16, 1.25, 1.4):
            bin_w = max(base * f, max_w)
            pos, rot, height = _skyline_pack(padded, bin_w, settings.allow_flip_90)
            extent = max(bin_w, height)
            # tatsächliche Breite
            used_w = float(np.max(pos[:, 0] + np.where(rot, padded[:, 1], padded[:, 0])))
            extent = max(used_w, height)
            if best is None or extent < best[0]:
                best = (extent, pos, rot)
        scale_guess = usable / best[0]

    extent, pos, rot = best
    scale = usable / extent
    pad = settings.padding_px / settings.resolution / scale
    offset = settings.margin_px / settings.resolution

    for i, idx in enumerate(groups):
        if len(idx) == 0:
            continue
        pts = coords[idx] - mins[i]
        if rot[i]:
            # 90° drehen: (x,y) -> (h - y, x)
            h = sizes[i, 1]
            pts = np.stack([h - pts[:, 1], pts[:, 0]], 1)
        pts = (pts + pos[i] + pad / 2) * scale + offset
        coords[idx] = pts
    out.uv_coords = coords
    return out


def straighten_island(layout: UVLayout, island: int) -> None:
    idx = np.unique(layout.uv_faces[layout.island_of_face == island].reshape(-1))
    pts = layout.uv_coords[idx]
    ang = min_area_rect_angle(pts)
    layout.uv_coords[idx] = rotate_points(pts, ang)


def transform_island(layout: UVLayout, islands, translate=(0.0, 0.0), angle=0.0,
                     scale=1.0, center=None, mirror_u=False) -> None:
    mask = np.isin(layout.island_of_face, np.atleast_1d(islands))
    idx = np.unique(layout.uv_faces[mask].reshape(-1))
    if len(idx) == 0:
        return
    pts = layout.uv_coords[idx]
    if center is None:
        center = (pts.max(0) + pts.min(0)) / 2
    center = np.asarray(center, float)
    p = pts - center
    if mirror_u:
        p[:, 0] = -p[:, 0]
    if angle:
        c, s = np.cos(angle), np.sin(angle)
        p = p @ np.array([[c, -s], [s, c]]).T
    p = p * scale + center + np.asarray(translate, float)
    layout.uv_coords[idx] = p


def island_hull(layout: UVLayout, island: int) -> np.ndarray:
    idx = np.unique(layout.uv_faces[layout.island_of_face == island].reshape(-1))
    return convex_hull_2d(layout.uv_coords[idx])
