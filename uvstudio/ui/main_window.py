"""Hauptfenster von UV Studio."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QProgressBar, QSplitter, QToolBar, QVBoxLayout, QWidget)

from .. import __app_name__, __version__
from ..core.distortion import compute_distortion, stretch_colormap
from ..core.packing import PackSettings, pack_islands, straighten_island
from ..core.profiles import DEFAULT_PROFILE, PROFILES
from ..core.topology import build_topology
from ..core.unwrap import (UnwrapSettings, compute_auto_seams, seams_from_layout,
                           unwrap_blender, unwrap_xatlas)
from .inspector import Inspector
from .uv_editor import UVEditor
from .viewport import Viewport
from .workers import run_async

try:
    from ..core import io as mesh_io
except Exception as _e:  # noqa: BLE001
    mesh_io = None
try:
    from ..core.blender import BlenderBridge
except Exception:  # noqa: BLE001
    BlenderBridge = None
try:
    from ..ai import classifier
except Exception:  # noqa: BLE001
    classifier = None

SUPPORTED = (".fbx", ".obj", ".glb", ".gltf")


class _Snapshot(QUndoCommand):
    def __init__(self, win, before, after, text):
        super().__init__(text)
        self.win, self.before, self.after = win, before, after
        self._first = True

    def redo(self):
        if self._first:
            self._first = False
            return
        self.win._restore(self.after)

    def undo(self):
        self.win._restore(self.before)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{__app_name__} {__version__}")
        self.resize(1560, 920)
        self.setAcceptDrops(True)
        self.settings = QSettings()
        self.bridge = BlenderBridge(self.settings.value("blender_path", "") or None) if BlenderBridge else None
        self.mesh = self.topo = self.layout = self.dist = None
        self.seams = None
        self.info = None
        self.profile_key = DEFAULT_PROFILE
        self.undo = QUndoStack(self)
        self._pending_before = None
        self._busy = 0

        self.viewport = Viewport()
        self.uv = UVEditor()
        self.inspector = Inspector()
        self.drop_hint = QLabel("Modell hierher ziehen\n.fbx · .obj · .glb")
        self.drop_hint.setAlignment(Qt.AlignCenter)
        self.drop_hint.setStyleSheet("color:#8a919c; font-size:15pt; border:2px dashed #30353d; border-radius:16px;")

        left = QWidget()
        lv = QVBoxLayout(left); lv.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._panel("3D-Vorschau", self.viewport))
        split.addWidget(self._panel("UV-Editor", self.uv))
        split.setSizes([700, 560])
        lv.addWidget(self.drop_hint)
        lv.addWidget(split)
        split.hide()
        self.split = split
        main = QSplitter(Qt.Horizontal)
        main.addWidget(left)
        main.addWidget(self.inspector)
        main.setStretchFactor(0, 1)
        main.setSizes([1220, 340])
        self.setCentralWidget(main)

        self._build_actions()
        self._build_status()
        self._connect()
        self._apply_profile(DEFAULT_PROFILE, set_angle=True)
        self._set_enabled()
        self.viewport.glError.connect(lambda m: QMessageBox.critical(self, "OpenGL", m))

    # ------------------------------------------------------------------ UI
    def _panel(self, title, w):
        box = QWidget()
        v = QVBoxLayout(box); v.setContentsMargins(4, 4, 4, 4); v.setSpacing(2)
        l = QLabel(title.upper()); l.setObjectName("muted"); l.setStyleSheet("font-weight:600; padding:2px 4px;")
        v.addWidget(l); v.addWidget(w, 1)
        return box

    def _build_actions(self):
        mb = self.menuBar()
        m = mb.addMenu("&Datei")
        self.act_open = QAction("Öffnen …", self, shortcut=QKeySequence.Open, triggered=self.open_dialog)
        self.act_export = QAction("Exportieren …", self, shortcut="Ctrl+E", triggered=self.export_dialog)
        m.addAction(self.act_open)
        self.recent_menu = m.addMenu("Zuletzt geöffnet")
        self._update_recent()
        m.addAction(self.act_export)
        m.addSeparator()
        m.addAction(QAction("Blender-Pfad festlegen …", self, triggered=self.choose_blender))
        m.addSeparator()
        m.addAction(QAction("Beenden", self, shortcut="Ctrl+Q", triggered=self.close))
        m = mb.addMenu("&Bearbeiten")
        u = self.undo.createUndoAction(self, "Rückgängig"); u.setShortcut(QKeySequence.Undo)
        r = self.undo.createRedoAction(self, "Wiederholen"); r.setShortcut(QKeySequence.Redo)
        m.addAction(u); m.addAction(r)
        m = mb.addMenu("&Ansicht")
        tb = QToolBar("Ansicht"); tb.setMovable(False)
        self.addToolBar(tb)
        tb.addAction(self.act_open)
        tb.addSeparator()
        grp = QActionGroup(self)
        self.mode_actions = []
        for i, name in enumerate(Viewport.MODES):
            a = QAction(name, self, checkable=True)
            a.setShortcut(f"F{i+1}")
            a.triggered.connect(lambda _=False, i=i: self.viewport.set_mode(i))
            grp.addAction(a); tb.addAction(a); m.addAction(a)
            self.mode_actions.append(a)
        self.mode_actions[0].setChecked(True)
        tb.addSeparator()
        self.act_wire = QAction("Drahtgitter", self, checkable=True, shortcut="W",
                                toggled=lambda v: (setattr(self.viewport, "wireframe", v), self.viewport.update()))
        self.act_seams = QAction("Seams anzeigen", self, checkable=True, checked=True,
                                 toggled=lambda v: (setattr(self.viewport, "show_seams", v), self.viewport.update()))
        tb.addAction(self.act_wire); tb.addAction(self.act_seams); m.addAction(self.act_wire); m.addAction(self.act_seams)
        tb.addSeparator()
        tb.addWidget(QLabel(" UV-Füllung: "))
        self.uv_fill_actions = []
        g2 = QActionGroup(self)
        for i, name in enumerate(["Aus", "Inseln", "Stretch"]):
            a = QAction(name, self, checkable=True)
            a.triggered.connect(lambda _=False, i=i: (setattr(self.uv, "fill_mode", i), self.uv.invalidate()))
            g2.addAction(a); tb.addAction(a)
        g2.actions()[1].setChecked(True)
        m.addSeparator()
        m.addAction(QAction("Modell einpassen", self, shortcut="F", triggered=self.viewport.frame))
        h = mb.addMenu("&Hilfe")
        h.addAction(QAction("Über UV Studio", self, triggered=self.about))

    def _build_status(self):
        sb = self.statusBar()
        self.status_lbl = QLabel("Bereit")
        self.progress = QProgressBar(); self.progress.setRange(0, 0); self.progress.setFixedWidth(140); self.progress.hide()
        bl = "Blender: nicht gefunden"
        if self.bridge and self.bridge.available:
            bl = f"Blender: {Path(self.bridge.path).parent.name}"
        self.blender_lbl = QLabel(bl); self.blender_lbl.setObjectName("muted")
        sb.addWidget(self.status_lbl, 1)
        sb.addPermanentWidget(self.progress)
        sb.addPermanentWidget(self.blender_lbl)

    def _connect(self):
        i = self.inspector
        i.btn_seams.clicked.connect(self.auto_seams)
        i.btn_unwrap.clicked.connect(self.unwrap)
        i.btn_pack.clicked.connect(self.repack)
        i.btn_straighten.clicked.connect(self.straighten)
        i.btn_fit.clicked.connect(self.uv.fit)
        i.btn_clear_seams.clicked.connect(self.clear_seams)
        i.btn_seam_tool.toggled.connect(lambda v: setattr(self.viewport, "seam_tool", v))
        i.btn_export.clicked.connect(self.export_dialog)
        i.btn_export_png.clicked.connect(self.export_png)
        i.btn_open_blender.clicked.connect(self.open_in_blender)
        i.btn_classify.clicked.connect(self.classify)
        i.cmb_profile.currentIndexChanged.connect(
            lambda _: self._apply_profile(i.cmb_profile.currentData(), set_angle=True))
        self.viewport.facePicked.connect(self._face_picked)
        self.viewport.edgePicked.connect(self._edge_picked)
        self.uv.islandSelected.connect(self._island_selected)
        self.uv.editStarted.connect(self._begin_edit)
        self.uv.uvChanged.connect(lambda: self._end_edit("UV bearbeiten"))

    def _set_enabled(self):
        has = self.mesh is not None
        has_uv = self.layout is not None
        i = self.inspector
        for w in (i.btn_seams, i.btn_unwrap, i.btn_clear_seams, i.btn_seam_tool, i.btn_classify):
            w.setEnabled(has and not self._busy)
        for w in (i.btn_pack, i.btn_straighten, i.btn_export, i.btn_export_png, i.btn_open_blender):
            w.setEnabled(has_uv and not self._busy)
        blender_ok = bool(self.bridge and self.bridge.available)
        i.btn_open_blender.setEnabled(has_uv and blender_ok and not self._busy)
        i.cmb_backend.model().item(1).setEnabled(blender_ok)
        self.act_export.setEnabled(has_uv)

    def _busy_start(self, text):
        self._busy += 1
        self.status_lbl.setText(text)
        self.progress.show()
        self._set_enabled()

    def _busy_end(self, text="Bereit"):
        self._busy = max(0, self._busy - 1)
        if not self._busy:
            self.progress.hide()
        self.status_lbl.setText(text)
        self._set_enabled()

    def _error(self, title, msg):
        self._busy_end("Fehler")
        box = QMessageBox(QMessageBox.Critical, title, msg.split("\n\n")[0], parent=self)
        box.setDetailedText(msg)
        box.exec()

    # ------------------------------------------------------------------ Laden
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.toLocalFile().lower().endswith(SUPPORTED) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(SUPPORTED):
                self.load(p)
                break

    def open_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "3D-Modell öffnen", self.settings.value("last_dir", ""),
                                           "3D-Modelle (*.fbx *.obj *.glb *.gltf)")
        if p:
            self.load(p)

    def _update_recent(self):
        self.recent_menu.clear()
        for p in (self.settings.value("recent", []) or [])[:8]:
            self.recent_menu.addAction(p, lambda p=p: self.load(p))

    def load(self, path):
        if mesh_io is None:
            QMessageBox.critical(self, "Import", "Importmodul nicht verfügbar.")
            return
        if self._busy:
            return
        self.settings.setValue("last_dir", str(Path(path).parent))
        rec = [p for p in (self.settings.value("recent", []) or []) if p != path]
        self.settings.setValue("recent", [path] + rec[:7])
        self._update_recent()
        self._busy_start(f"Importiere {Path(path).name} …")

        def work():
            mesh = mesh_io.load_mesh(path, self.bridge)
            topo = build_topology(mesh.vertices, mesh.faces, mesh.poly_of_tri)
            return mesh, topo

        run_async(work, self._loaded, lambda m: self._error("Import fehlgeschlagen", m))

    def _loaded(self, res):
        self.mesh, self.topo = res
        self.undo.clear()
        self.layout = self.dist = self.info = None
        self.seams = np.zeros(len(self.topo.edges), bool)
        if self.mesh.imported_seams is not None and len(self.mesh.imported_seams):
            lut = self.topo.edge_lookup()
            for a, b in np.sort(self.mesh.imported_seams, 1):
                k = lut.get((int(a), int(b)))
                if k is not None:
                    self.seams[k] = True
        self.drop_hint.hide(); self.split.show()
        self.viewport.set_mesh(self.mesh)
        if self.mesh.imported_uv is not None:
            self.layout = self.mesh.imported_uv
            self.layout.source = "import"
        self._refresh()
        m = self.mesh
        d = m.dimensions()
        self.inspector.lbl_name.setText(m.name)
        self.inspector.lbl_stats.setText(f"{m.vertex_count:,} Vertices · {m.polygon_count:,} Polygone · "
                                         f"{m.triangle_count:,} Dreiecke".replace(",", "."))
        self.inspector.lbl_dims.setText(f"Abmessungen: {d[0]:.3g} × {d[1]:.3g} × {d[2]:.3g}")
        self._busy_end(f"{m.name} geladen")
        self.classify()

    # ------------------------------------------------------------------ KI
    def classify(self):
        if self.mesh is None:
            return
        if classifier is None or not hasattr(classifier, "classify"):
            self.inspector.set_ai([], "KI-Modul nicht verfügbar – Profil manuell wählen.")
            if self.layout is None:
                self.auto_seams()
            return
        self._busy_start("KI analysiert das Objekt …")
        run_async(classifier.classify, self._classified, self._classify_failed, self.mesh)

    def _classified(self, r):
        top = r.get("top", [])
        prof = r.get("profile", DEFAULT_PROFILE)
        note = r.get("note", "")
        if top:
            note = (f"Erkannt: <b>{top[0][1]}</b> ({top[0][2]*100:.0f}%) → Profil "
                    f"„{PROFILES[prof].title}“. " + note)
        self.inspector.lbl_ai.setTextFormat(Qt.RichText)
        self.inspector.set_ai(top, note)
        self._apply_profile(prof, set_angle=True)
        self._busy_end("KI-Analyse abgeschlossen")
        if self.layout is None:
            self.auto_seams()

    def _classify_failed(self, msg):
        self._busy_end("KI-Analyse nicht möglich")
        self.inspector.set_ai([], "KI-Analyse nicht möglich: " + msg.split("\n")[0] +
                              " – Profil kann manuell gewählt werden.")
        if self.layout is None:
            self.auto_seams()

    def _apply_profile(self, key, set_angle=False):
        if key not in PROFILES:
            return
        self.profile_key = key
        cmb = self.inspector.cmb_profile
        idx = cmb.findData(key)
        if idx >= 0 and cmb.currentIndex() != idx:
            cmb.blockSignals(True); cmb.setCurrentIndex(idx); cmb.blockSignals(False)
        p = PROFILES[key]
        self.inspector.lbl_profile.setText(p.description)
        if set_angle:
            self.inspector.sld_angle.setValue(int(p.sharp_angle))

    # ------------------------------------------------------------------ Seams / Unwrap
    def _snapshot(self):
        return (None if self.layout is None else self.layout.copy(),
                None if self.seams is None else self.seams.copy())

    def _restore(self, snap):
        lay, seams = snap
        self.layout = None if lay is None else lay.copy()
        self.seams = None if seams is None else seams.copy()
        self._refresh()

    def _commit(self, before, text):
        self.undo.push(_Snapshot(self, before, self._snapshot(), text))

    def _begin_edit(self):
        if self._pending_before is None:
            self._pending_before = self._snapshot()

    def _end_edit(self, text):
        before = self._pending_before or self._snapshot()
        self._pending_before = None
        self._update_quality()
        self.viewport.set_uv(self.layout, self._colors())
        self._commit(before, text)

    def auto_seams(self):
        if self.mesh is None or self._busy:
            return
        p = PROFILES[self.profile_key]
        angle = float(self.inspector.sld_angle.value())
        keep = self.seams.copy() if self.inspector.chk_keep_seams.isChecked() and self.layout is None else None
        before = self._snapshot()
        self._busy_start("Berechne Seams …")

        def done(mask):
            self.seams = mask
            self._refresh()
            self._commit(before, "Auto-Seams")
            self._busy_end(f"{int(mask.sum())} Seams gesetzt")
            if self.layout is None or self.layout.source == "import":
                self.unwrap()

        run_async(compute_auto_seams, done, lambda m: self._error("Seams", m),
                  self.mesh, self.topo, p, angle, keep)

    def unwrap(self):
        if self.mesh is None or self._busy:
            return
        i = self.inspector
        s = UnwrapSettings(backend=i.cmb_backend.currentData(), resolution=i.cmb_res.currentData(),
                           padding_px=i.spn_pad.value(), rotate_islands=i.chk_rotate.isChecked(),
                           high_quality_pack=i.chk_hq.isChecked(), strict_seams=i.chk_strict.isChecked(),
                           blender_method=i.cmb_method.currentData())
        p = PROFILES[self.profile_key]
        seams = self.seams.copy()
        before = self._snapshot()
        self._busy_start("Entfalte UVs …")

        def work():
            if s.backend == "blender":
                lay, info = unwrap_blender(self.mesh, self.topo, seams, p, s, self.bridge)
            else:
                lay, info = unwrap_xatlas(self.mesh, self.topo, seams, p, s)
            final = seams_from_layout(self.topo, self.mesh.faces, lay) | seams
            return lay, info, final

        def done(r):
            self.layout, self.info, self.seams = r
            self._refresh()
            if self.mode_actions[0].isChecked():
                self.mode_actions[1].trigger()
            self._commit(before, "Entfalten")
            self._busy_end(f"Entfaltet: {self.layout.island_count} Inseln")

        run_async(work, done, lambda m: self._error("Entfalten fehlgeschlagen", m))

    def repack(self):
        if self.layout is None:
            return
        i = self.inspector
        ps = PackSettings(resolution=i.cmb_res.currentData(), padding_px=i.spn_pad.value(),
                          rotate=i.chk_rotate.isChecked())
        before = self._snapshot()
        self._busy_start("Ordne Inseln an …")

        def done(lay):
            lay.source = self.layout.source
            self.layout = lay
            self._refresh()
            self._commit(before, "Inseln anordnen")
            self._busy_end("Inseln angeordnet")

        run_async(pack_islands, done, lambda m: self._error("Packing", m), self.mesh, self.layout, ps)

    def straighten(self):
        if self.layout is None or self.uv.selected < 0:
            self.status_lbl.setText("Zuerst eine Insel im UV-Editor auswählen")
            return
        before = self._snapshot()
        straighten_island(self.layout, self.uv.selected)
        self._refresh()
        self._commit(before, "Insel ausrichten")

    def clear_seams(self):
        if self.seams is None:
            return
        before = self._snapshot()
        self.seams[:] = False
        self._refresh()
        self._commit(before, "Seams löschen")

    def _edge_picked(self, a, b):
        k = self.topo.edge_lookup().get((min(a, b), max(a, b)))
        if k is None:
            return
        before = self._snapshot()
        self.seams[k] = not self.seams[k]
        self._refresh(uv=False)
        self._commit(before, "Seam umschalten")
        self.status_lbl.setText(f"Seam {'gesetzt' if self.seams[k] else 'entfernt'} – erneut entfalten, um zu übernehmen")

    def _face_picked(self, f):
        isl = -1 if (f < 0 or self.layout is None) else int(self.layout.island_of_face[f])
        self._island_selected(isl)
        self.uv.set_selected(isl)

    def _island_selected(self, isl):
        self.viewport.selected_island = isl
        self.viewport.update()

    # ------------------------------------------------------------------ Anzeige
    def _colors(self):
        return None if self.dist is None else stretch_colormap(self.dist.stretch)

    def _update_quality(self):
        if self.layout is not None:
            self.dist = compute_distortion(self.mesh, self.layout)
            self.inspector.set_quality(self.dist.stats, self.info)
            self.uv.stretch = self.dist.stretch
        else:
            self.dist = None
            self.inspector.set_quality(None)

    def _refresh(self, uv=True):
        if self.mesh is None:
            return
        self.viewport.set_seams(self.topo.edges[self.seams] if self.seams is not None else None)
        self.inspector.lbl_seams.setText(f"{int(self.seams.sum()) if self.seams is not None else 0} Seam-Kanten")
        if uv:
            self._update_quality()
            if self.layout is not None:
                self.viewport.set_uv(self.layout, self._colors())
            self.uv.set_data(self.mesh, self.layout, None if self.dist is None else self.dist.stretch)
        self._set_enabled()

    # ------------------------------------------------------------------ Export
    def export_dialog(self):
        if self.layout is None or mesh_io is None:
            return
        filters = ["Wavefront OBJ (*.obj)", "glTF Binary (*.glb)"]
        if self.bridge and self.bridge.available:
            filters = ["FBX (*.fbx)"] + filters
        base = str(Path(self.settings.value("last_dir", "")) / f"{self.mesh.name}_uv")
        p, flt = QFileDialog.getSaveFileName(self, "Exportieren", base, ";;".join(filters))
        if not p:
            return
        if not Path(p).suffix:
            p += flt.split("*")[1].rstrip(")")
        self._export(p)

    def _export(self, path, then=None):
        seam_edges = self.topo.edges[self.seams]
        self._busy_start(f"Exportiere {Path(path).name} …")

        def done(_):
            self._busy_end(f"Exportiert: {path}")
            if then:
                then(path)

        run_async(mesh_io.export_mesh, done, lambda m: self._error("Export fehlgeschlagen", m),
                  self.mesh, self.layout, seam_edges, path, self.bridge)

    def open_in_blender(self):
        if not (self.bridge and self.bridge.available) or self.layout is None:
            return
        out = os.path.join(tempfile.gettempdir(), "UVStudio", f"{self.mesh.name}_uv.fbx")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        self._export(out, then=self._launch_blender)

    def _launch_blender(self, fbx_path):
        import subprocess
        expr = ("import bpy;bpy.ops.wm.read_factory_settings(use_empty=True);"
                f"bpy.ops.import_scene.fbx(filepath=r'{fbx_path}')")
        subprocess.Popen([self.bridge.path, "--python-expr", expr])
        self.status_lbl.setText("Blender wird gestartet …")

    def export_png(self):
        if self.layout is None:
            return
        p, _ = QFileDialog.getSaveFileName(self, "UV-Layout speichern", f"{self.mesh.name}_uv.png", "PNG (*.png)")
        if p:
            ok = self.uv.export_png(p, int(self.inspector.cmb_res.currentData()))
            self.status_lbl.setText(f"UV-Layout gespeichert: {p}" if ok else "Speichern fehlgeschlagen")

    def choose_blender(self):
        p, _ = QFileDialog.getOpenFileName(self, "blender.exe auswählen", "C:/Program Files/Blender Foundation",
                                           "Blender (blender.exe blender)")
        if p and BlenderBridge:
            self.settings.setValue("blender_path", p)
            self.bridge = BlenderBridge(p)
            self.blender_lbl.setText(f"Blender: {Path(p).parent.name}" if self.bridge.available else "Blender: ungültig")
            self._set_enabled()

    def about(self):
        QMessageBox.about(self, "Über UV Studio",
                          f"<h3>{__app_name__} {__version__}</h3>"
                          "KI-gestütztes UV-Unwrapping.<br>xatlas · Blender · CLIP (ONNX Runtime) · Qt")


def _autotest(win, path):
    QTimer.singleShot(200, lambda: win.load(path))
