"""2D-UV-Editor: Anzeige und Bearbeitung von UV-Inseln."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..core.distortion import stretch_colormap
from ..core.packing import transform_island


class UVEditor(QWidget):
    islandSelected = Signal(int)
    editStarted = Signal()       # vor einer Änderung (für Undo-Snapshot)
    uvChanged = Signal()         # nach Abschluss einer Änderung

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(300, 240)
        self.mesh = None
        self.layout = None
        self.stretch = None
        self.fill_mode = 1          # 0 aus, 1 Inselfarben, 2 Stretch
        self.selected = -1
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self._cache = None
        self._drag = None
        self._last = QPointF()

    # ---------------- API ----------------
    def set_data(self, mesh, layout, stretch=None):
        self.mesh, self.layout, self.stretch = mesh, layout, stretch
        if layout is None:
            self.selected = -1
        self.invalidate()

    def invalidate(self):
        self._cache = None
        self.update()

    def set_selected(self, island):
        self.selected = island
        self.update()

    def fit(self):
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self.invalidate()

    # ---------------- Koordinaten ----------------
    def _frame(self):
        side = min(self.width(), self.height()) * 0.86 * self.zoom
        ox = (self.width() - side) / 2 + self.pan.x()
        oy = (self.height() - side) / 2 + self.pan.y()
        return side, ox, oy

    def to_screen(self, uv):
        side, ox, oy = self._frame()
        return np.stack([ox + uv[..., 0] * side, oy + (1 - uv[..., 1]) * side], -1)

    def to_uv(self, p: QPointF):
        side, ox, oy = self._frame()
        return np.array([(p.x() - ox) / side, 1 - (p.y() - oy) / side])

    # ---------------- Zeichnen ----------------
    def _build_cache(self):
        dpr = self.devicePixelRatioF()
        img = QImage(int(self.width() * dpr), int(self.height() * dpr), QImage.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        img.fill(QColor("#15171b"))
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing, False)
        side, ox, oy = self._frame()
        # Kachelraster
        n = 8
        cell = side / n
        for i in range(n):
            for j in range(n):
                p.fillRect(QRectF(ox + i * cell, oy + j * cell, cell + 0.5, cell + 0.5),
                           QColor("#1e2127") if (i + j) % 2 else QColor("#23262d"))
        p.setPen(QPen(QColor("#3a404a"), 1))
        p.drawRect(QRectF(ox, oy, side, side))
        if self.layout is not None:
            lay = self.layout
            tri = self.to_screen(lay.uv_coords[lay.uv_faces])  # (M,3,2)
            if self.fill_mode:
                if self.fill_mode == 2 and self.stretch is not None:
                    cols = (stretch_colormap(self.stretch) * 255).astype(int)
                else:
                    rng = np.random.default_rng(7)
                    pal = (rng.random((max(lay.island_count, 1), 3)) * 0.5 + 0.3) * 255
                    cols = pal[lay.island_of_face].astype(int)
                p.setPen(Qt.NoPen)
                # nach Farbe gruppieren spart Brush-Wechsel
                key = cols[:, 0] * 65536 + cols[:, 1] * 256 + cols[:, 2]
                order = np.argsort(key, kind="stable")
                last = None
                for fi in order:
                    k = key[fi]
                    if k != last:
                        c = cols[fi]
                        p.setBrush(QColor(int(c[0]), int(c[1]), int(c[2]), 150))
                        last = k
                    t = tri[fi]
                    p.drawPolygon(QPolygonF([QPointF(*t[0]), QPointF(*t[1]), QPointF(*t[2])]))
            # Kanten
            p.setRenderHint(QPainter.Antialiasing, True)
            e = np.concatenate([lay.uv_faces[:, [0, 1]], lay.uv_faces[:, [1, 2]], lay.uv_faces[:, [2, 0]]])
            e = np.unique(np.sort(e, 1), axis=0)
            pts = self.to_screen(lay.uv_coords[e])
            lines = [QLineF(a[0], a[1], b[0], b[1]) for a, b in pts]
            p.setPen(QPen(QColor(220, 225, 235, 110), 0.7))
            p.drawLines(lines)
        p.end()
        self._cache = img

    def paintEvent(self, _):
        if self._cache is None or self._cache.width() != int(self.width() * self.devicePixelRatioF()):
            self._build_cache()
        p = QPainter(self)
        p.drawImage(0, 0, self._cache)
        p.setRenderHint(QPainter.Antialiasing, True)
        if self.layout is not None and self.selected >= 0:
            lay = self.layout
            faces = np.nonzero(lay.island_of_face == self.selected)[0]
            tri = self.to_screen(lay.uv_coords[lay.uv_faces[faces]])
            p.setPen(QPen(QColor("#4f8cff"), 1.0))
            p.setBrush(QColor(79, 140, 255, 90))
            for t in tri:
                p.drawPolygon(QPolygonF([QPointF(*t[0]), QPointF(*t[1]), QPointF(*t[2])]))
        p.setPen(QColor("#8a919c"))
        if self.layout is None:
            p.drawText(self.rect(), Qt.AlignCenter, "Noch keine UV-Map – Modell laden und entfalten")
        else:
            p.drawText(10, self.height() - 10,
                       "LMB: Insel wählen/ziehen · Alt+Ziehen: drehen · Strg+Ziehen: skalieren · "
                       "R: 90° · M: spiegeln · Mausrad: Zoom · MMB: Pan")
        p.end()

    # ---------------- Interaktion ----------------
    def _island_at(self, pos):
        lay = self.layout
        if lay is None:
            return -1
        q = self.to_uv(pos)
        t = lay.uv_coords[lay.uv_faces]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]

        def cr(o, x, y):
            return (x[:, 0] - o[:, 0]) * (y[1] - o[:, 1]) - (x[:, 1] - o[:, 1]) * (y[0] - o[:, 0])

        d1, d2, d3 = cr(a, b, q), cr(b, c, q), cr(c, a, q)
        inside = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
        hit = np.nonzero(inside)[0]
        return int(lay.island_of_face[hit[0]]) if len(hit) else -1

    def mousePressEvent(self, e):
        self._last = e.position()
        if e.button() == Qt.LeftButton and self.layout is not None:
            isl = self._island_at(e.position())
            if isl != self.selected:
                self.selected = isl
                self.islandSelected.emit(isl)
                self.update()
            if isl >= 0:
                mods = e.modifiers()
                kind = "rotate" if mods & Qt.AltModifier else "scale" if mods & Qt.ControlModifier else "move"
                idx = np.unique(self.layout.uv_faces[self.layout.island_of_face == isl].reshape(-1))
                pts = self.layout.uv_coords[idx]
                self._drag = {"kind": kind, "center": (pts.max(0) + pts.min(0)) / 2,
                              "start": self.to_uv(e.position()), "started": False}

    def mouseMoveEvent(self, e):
        pos = e.position()
        if e.buttons() & Qt.MiddleButton or (e.buttons() & Qt.LeftButton and self._drag is None
                                             and e.modifiers() & Qt.ShiftModifier):
            self.pan += pos - self._last
            self._last = pos
            self.invalidate()
            return
        if self._drag and e.buttons() & Qt.LeftButton:
            d = self._drag
            if not d["started"]:
                self.editStarted.emit()
                d["started"] = True
            cur, prev = self.to_uv(pos), self.to_uv(self._last)
            if d["kind"] == "move":
                transform_island(self.layout, self.selected, translate=cur - prev)
            elif d["kind"] == "rotate":
                c = d["center"]
                a = math.atan2(*(cur - c)[::-1]) - math.atan2(*(prev - c)[::-1])
                transform_island(self.layout, self.selected, angle=a, center=c)
            else:
                f = math.exp((pos.y() - self._last.y()) * -0.01)
                transform_island(self.layout, self.selected, scale=f, center=d["center"])
            self._last = pos
            self.invalidate()

    def mouseReleaseEvent(self, e):
        if self._drag and self._drag["started"]:
            self.uvChanged.emit()
        self._drag = None

    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        c = e.position() - QPointF(self.width() / 2, self.height() / 2)
        self.pan = c + (self.pan - c) * f
        self.zoom *= f
        self.invalidate()

    def keyPressEvent(self, e):
        if self.layout is None or self.selected < 0:
            return super().keyPressEvent(e)
        if e.key() == Qt.Key_R:
            self.editStarted.emit()
            transform_island(self.layout, self.selected, angle=math.pi / 2)
        elif e.key() == Qt.Key_M:
            self.editStarted.emit()
            transform_island(self.layout, self.selected, mirror_u=True)
        else:
            return super().keyPressEvent(e)
        self.invalidate()
        self.uvChanged.emit()

    def resizeEvent(self, e):
        self._cache = None
        super().resizeEvent(e)

    def export_png(self, path, size=2048):
        """UV-Layout als PNG (transparenter Hintergrund, weiße Kanten)."""
        img = QImage(size, size, QImage.Format_ARGB32)
        img.fill(Qt.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing, True)
        lay = self.layout
        e = np.concatenate([lay.uv_faces[:, [0, 1]], lay.uv_faces[:, [1, 2]], lay.uv_faces[:, [2, 0]]])
        e = np.unique(np.sort(e, 1), axis=0)
        uv = lay.uv_coords[e]
        pts = np.stack([uv[..., 0] * size, (1 - uv[..., 1]) * size], -1)
        p.setPen(QPen(QColor(255, 255, 255), max(1.0, size / 2048)))
        p.drawLines([QLineF(a[0], a[1], b[0], b[1]) for a, b in pts])
        p.end()
        return img.save(path)
