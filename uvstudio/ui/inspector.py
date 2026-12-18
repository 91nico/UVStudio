"""Rechte Seitenleiste mit allen Arbeitsschritten."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox,
                               QVBoxLayout, QWidget)

from ..core.profiles import PROFILES


def _btn(text, primary=False, checkable=False):
    b = QPushButton(text)
    if primary:
        b.setObjectName("primary")
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    return b


class Inspector(QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setMinimumWidth(320)
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(10, 4, 10, 10)
        lay.setSpacing(6)

        # Modell
        g = QGroupBox("Modell")
        f = QFormLayout(g)
        self.lbl_name = QLabel("–"); self.lbl_name.setObjectName("title")
        self.lbl_stats = QLabel("–"); self.lbl_stats.setObjectName("muted")
        self.lbl_dims = QLabel("–"); self.lbl_dims.setObjectName("muted")
        f.addRow(self.lbl_name)
        f.addRow(self.lbl_stats)
        f.addRow(self.lbl_dims)
        lay.addWidget(g)

        # KI
        g = QGroupBox("KI-Objekterkennung")
        v = QVBoxLayout(g)
        self.ai_bars = []
        for _ in range(5):
            row = QHBoxLayout()
            l = QLabel("–"); l.setMinimumWidth(140)
            b = QProgressBar(); b.setRange(0, 1000); b.setTextVisible(False); b.setFixedHeight(8)
            p = QLabel(""); p.setObjectName("muted"); p.setMinimumWidth(40); p.setAlignment(Qt.AlignRight)
            row.addWidget(l); row.addWidget(b, 1); row.addWidget(p)
            v.addLayout(row)
            self.ai_bars.append((l, b, p))
        self.lbl_ai = QLabel("Modell laden, um die Erkennung zu starten."); self.lbl_ai.setObjectName("muted")
        self.lbl_ai.setWordWrap(True)
        v.addWidget(self.lbl_ai)
        row = QHBoxLayout()
        row.addWidget(QLabel("Profil"))
        self.cmb_profile = QComboBox()
        for k, p in PROFILES.items():
            self.cmb_profile.addItem(p.title, k)
        row.addWidget(self.cmb_profile, 1)
        v.addLayout(row)
        self.lbl_profile = QLabel(""); self.lbl_profile.setObjectName("muted"); self.lbl_profile.setWordWrap(True)
        v.addWidget(self.lbl_profile)
        self.btn_classify = _btn("Erneut analysieren")
        v.addWidget(self.btn_classify)
        lay.addWidget(g)

        # Seams
        g = QGroupBox("Seams")
        v = QVBoxLayout(g)
        row = QHBoxLayout()
        row.addWidget(QLabel("Kantenwinkel"))
        self.sld_angle = QSlider(Qt.Horizontal); self.sld_angle.setRange(5, 120)
        self.lbl_angle = QLabel("40°"); self.lbl_angle.setMinimumWidth(34)
        self.sld_angle.valueChanged.connect(lambda x: self.lbl_angle.setText(f"{x}°"))
        row.addWidget(self.sld_angle, 1); row.addWidget(self.lbl_angle)
        v.addLayout(row)
        self.chk_keep_seams = QCheckBox("Importierte/manuelle Seams beibehalten"); self.chk_keep_seams.setChecked(True)
        v.addWidget(self.chk_keep_seams)
        self.btn_seams = _btn("Auto-Seams berechnen", primary=True)
        v.addWidget(self.btn_seams)
        row = QHBoxLayout()
        self.btn_seam_tool = _btn("Seam-Werkzeug", checkable=True)
        self.btn_seam_tool.setToolTip("Im 3D-Viewport auf eine Kante klicken, um einen Seam zu setzen/entfernen")
        self.btn_clear_seams = _btn("Alle löschen")
        row.addWidget(self.btn_seam_tool); row.addWidget(self.btn_clear_seams)
        v.addLayout(row)
        self.lbl_seams = QLabel("0 Seams"); self.lbl_seams.setObjectName("muted")
        v.addWidget(self.lbl_seams)
        lay.addWidget(g)

        # Unwrap
        g = QGroupBox("Entfalten")
        f = QFormLayout(g)
        self.cmb_backend = QComboBox()
        self.cmb_backend.addItem("xatlas (integriert)", "xatlas")
        self.cmb_backend.addItem("Blender", "blender")
        f.addRow("Engine", self.cmb_backend)
        self.cmb_method = QComboBox()
        for t, k in [("Aus Profil", ""), ("Angle Based", "ANGLE_BASED"), ("Conformal", "CONFORMAL"),
                     ("Minimum Stretch", "MINIMUM_STRETCH")]:
            self.cmb_method.addItem(t, k)
        f.addRow("Methode", self.cmb_method)
        self.cmb_res = QComboBox()
        for r in (512, 1024, 2048, 4096, 8192):
            self.cmb_res.addItem(f"{r} px", r)
        self.cmb_res.setCurrentIndex(2)
        f.addRow("Textur", self.cmb_res)
        self.spn_pad = QSpinBox(); self.spn_pad.setRange(0, 64); self.spn_pad.setValue(8); self.spn_pad.setSuffix(" px")
        f.addRow("Padding", self.spn_pad)
        self.chk_rotate = QCheckBox("Inseln drehen"); self.chk_rotate.setChecked(True)
        f.addRow(self.chk_rotate)
        self.chk_hq = QCheckBox("Dichtes Packing (langsamer)")
        f.addRow(self.chk_hq)
        self.chk_strict = QCheckBox("Seams strikt einhalten")
        f.addRow(self.chk_strict)
        self.btn_unwrap = _btn("UV entfalten", primary=True)
        f.addRow(self.btn_unwrap)
        lay.addWidget(g)

        # Packing / Inseln
        g = QGroupBox("Inseln anordnen")
        v = QVBoxLayout(g)
        self.btn_pack = _btn("Automatisch anordnen")
        row = QHBoxLayout()
        self.btn_straighten = _btn("Ausrichten")
        self.btn_straighten.setToolTip("Gewählte Insel auf minimales Rechteck drehen")
        self.btn_fit = _btn("Ansicht einpassen")
        row.addWidget(self.btn_straighten); row.addWidget(self.btn_fit)
        v.addWidget(self.btn_pack)
        v.addLayout(row)
        lay.addWidget(g)

        # Qualität
        g = QGroupBox("Qualität")
        self.lbl_quality = QLabel("–"); self.lbl_quality.setWordWrap(True)
        self.lbl_quality.setTextFormat(Qt.RichText)
        QVBoxLayout(g).addWidget(self.lbl_quality)
        lay.addWidget(g)

        # Export
        g = QGroupBox("Export")
        v = QVBoxLayout(g)
        self.btn_export = _btn("Exportieren …", primary=True)
        self.btn_open_blender = _btn("In Blender öffnen")
        self.btn_export_png = _btn("UV-Layout als PNG …")
        v.addWidget(self.btn_export); v.addWidget(self.btn_open_blender); v.addWidget(self.btn_export_png)
        lay.addWidget(g)
        lay.addStretch(1)
        self.setWidget(root)

    def set_ai(self, top, note=""):
        for i, (l, b, p) in enumerate(self.ai_bars):
            if i < len(top):
                _, label, prob = top[i]
                l.setText(label); b.setValue(int(prob * 1000)); p.setText(f"{prob*100:.0f}%")
            else:
                l.setText("–"); b.setValue(0); p.setText("")
        self.lbl_ai.setText(note)

    def set_quality(self, stats, info=None):
        if not stats:
            self.lbl_quality.setText("–")
            return
        good = stats["good_fraction"] * 100
        col = "#3fcf6f" if good > 85 else "#f2c94c" if good > 60 else "#eb5757"
        txt = (f"<b style='color:{col}'>{good:.1f}%</b> der Fläche nahezu verzerrungsfrei<br>"
               f"Ø Stretch: {stats['stretch_mean']:.3f} · Winkel: {stats['angle_distortion']:.3f}<br>"
               f"Flächenverzerrung: {stats['area_distortion']:.3f}<br>"
               f"Inseln: {stats['island_count']} · UV-Abdeckung: {stats['uv_coverage']*100:.1f}%<br>"
               f"Gespiegelte Dreiecke: {stats['flipped_count']}")
        if info:
            txt += f"<br><span style='color:#8a919c'>{info.get('backend','')} · {info.get('time',0):.2f}s</span>"
        self.lbl_quality.setText(txt)
