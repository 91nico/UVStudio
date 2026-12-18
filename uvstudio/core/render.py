"""Software-Renderer (Painter-Algorithmus mit PIL) für KI-Ansichten und Vorschaubilder."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .mesh import MeshData

# (Azimut, Elevation) in Grad – Y-up
DEFAULT_VIEWS = [(30, 20), (-30, 20), (90, 10), (0, 5), (150, 25)]


def _rot(az: float, el: float) -> np.ndarray:
    a, e = np.radians(az), np.radians(el)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ ry


def render_view(mesh: MeshData, az: float = 30, el: float = 20, size: int = 224,
                max_faces: int = 60000, bg=(255, 255, 255), color=(185, 185, 190)) -> Image.Image:
    v = mesh.vertices
    f = mesh.faces
    if len(f) > max_faces:  # gleichmäßig ausdünnen (nur für Erkennungsbilder)
        f = f[np.linspace(0, len(f) - 1, max_faces).astype(np.int64)]
    lo, hi = v.min(0), v.max(0)
    c = (lo + hi) / 2
    r = np.linalg.norm(hi - lo) / 2 or 1.0
    p = (v - c) / r @ _rot(az, el).T
    tri = p[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ln[ln == 0] = 1
    n /= ln[:, None]
    light = np.array([0.35, 0.55, 0.75])
    light /= np.linalg.norm(light)
    shade = np.abs(n @ light) * 0.75 + 0.25          # beidseitig beleuchtet
    shade *= 0.85 + 0.15 * np.abs(n[:, 2])
    depth = tri[:, :, 2].mean(1)
    order = np.argsort(depth)                         # hinten (-z) zuerst
    scale = size * 0.46
    xy = np.empty((len(f), 3, 2))
    xy[..., 0] = size / 2 + tri[..., 0] * scale
    xy[..., 1] = size / 2 - tri[..., 1] * scale
    ss = 2
    img = Image.new("RGB", (size * ss, size * ss), bg)
    dr = ImageDraw.Draw(img)
    col = np.clip(np.outer(shade, color), 0, 255).astype(np.int32)
    pts = xy * ss
    for i in order:
        t = pts[i]
        cc = tuple(col[i])
        dr.polygon([(t[0, 0], t[0, 1]), (t[1, 0], t[1, 1]), (t[2, 0], t[2, 1])], fill=cc, outline=cc)
    return img.resize((size, size), Image.LANCZOS)


def render_views(mesh: MeshData, size: int = 224, views=DEFAULT_VIEWS) -> list:
    return [render_view(mesh, az, el, size) for az, el in views]
