"""Brücke zu einer lokalen Blender-Installation (Hintergrundmodus, Python-API)."""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent.parent / "blender_scripts"
if getattr(sys, "frozen", False):  # PyInstaller
    SCRIPT_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "uvstudio" / "blender_scripts"


class BlenderError(RuntimeError):
    pass


def _version_key(path: str):
    m = re.search(r"(\d+)\.(\d+)", path)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def find_blender(configured: str | None = None) -> str | None:
    if configured and os.path.isfile(configured):
        return configured
    env = os.environ.get("BLENDER_PATH")
    if env and os.path.isfile(env):
        return env
    cands = []
    if os.name == "nt":
        for root in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                     os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                     os.path.expandvars(r"%LOCALAPPDATA%\Programs")):
            cands += glob.glob(os.path.join(root, "Blender Foundation", "Blender*", "blender.exe"))
        cands.sort(key=_version_key, reverse=True)
        cands += [r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
                  r"C:\Program Files\Steam\steamapps\common\Blender\blender.exe"]
    else:
        cands += ["/Applications/Blender.app/Contents/MacOS/Blender", "/usr/bin/blender",
                  "/snap/bin/blender"]
    for c in cands:
        if os.path.isfile(c):
            return c
    return shutil.which("blender")


class BlenderBridge:
    def __init__(self, blender_path: str | None = None, timeout: int = 600):
        self.path = find_blender(blender_path)
        self.timeout = timeout
        self._version: str | None = None

    @property
    def available(self) -> bool:
        return bool(self.path) and os.path.isfile(self.path)

    def version(self) -> str:
        if self._version is None and self.available:
            try:
                out = subprocess.run([self.path, "-b", "--version"], capture_output=True, text=True,
                                     timeout=60, creationflags=_NOWINDOW).stdout
                m = re.search(r"Blender\s+([\d.]+)", out)
                self._version = m.group(1) if m else "?"
            except Exception:
                self._version = "?"
        return self._version or ""

    # ------------------------------------------------------------------
    def run_script(self, script: str, args: list, blend_file: str | None = None) -> str:
        if not self.available:
            raise BlenderError("Blender wurde nicht gefunden. Bitte Pfad in den Einstellungen setzen.")
        cmd = [self.path, "-b"]
        if blend_file:
            cmd.append(blend_file)
        else:
            cmd.append("--factory-startup")
        cmd += ["--python-exit-code", "1", "--python", str(SCRIPT_DIR / script), "--"] + [str(a) for a in args]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout,
                              creationflags=_NOWINDOW, encoding="utf-8", errors="replace")
        log = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0 or "UVSTUDIO_OK" not in log:
            tail = "\n".join(log.strip().splitlines()[-25:])
            raise BlenderError(f"Blender-Skript {script} fehlgeschlagen:\n{tail}")
        return log

    def import_file(self, path: str) -> dict:
        with tempfile.TemporaryDirectory(prefix="uvstudio_") as td:
            out = os.path.join(td, "mesh.npz")
            self.run_script("bl_import.py", [out, path])
            with np.load(out, allow_pickle=False) as d:
                return {k: d[k] for k in d.files}

    def unwrap(self, vertices, faces, seam_edges, method="ANGLE_BASED", margin=0.004, rotate=True):
        with tempfile.TemporaryDirectory(prefix="uvstudio_") as td:
            inp = os.path.join(td, "in.npz")
            out = os.path.join(td, "out.npz")
            np.savez(inp, vertices=np.asarray(vertices, np.float64), faces=np.asarray(faces, np.int64),
                     seams=np.asarray(seam_edges, np.int64).reshape(-1, 2),
                     method=np.array(method), margin=np.array(float(margin)), rotate=np.array(bool(rotate)))
            self.run_script("bl_unwrap.py", [inp, out])
            with np.load(out) as d:
                uv = d["corner_uv"].reshape(-1, 3, 2)
                used = str(d["method"])
        if not np.isfinite(uv).all() or np.ptp(uv.reshape(-1, 2), axis=0).max() < 1e-9:
            raise BlenderError("Blender konnte das Mesh nicht entfalten – vermutlich fehlen Seams "
                               "(geschlossene Oberfläche). Bitte zuerst Auto-Seams berechnen.")
        return uv, used

    def export(self, out_path: str, name: str, vertices, poly_verts, poly_start, loop_uv, seam_edges):
        with tempfile.TemporaryDirectory(prefix="uvstudio_") as td:
            inp = os.path.join(td, "export.npz")
            np.savez(inp, vertices=np.asarray(vertices, np.float64),
                     poly_verts=np.asarray(poly_verts, np.int64), poly_start=np.asarray(poly_start, np.int64),
                     loop_uv=np.asarray(loop_uv, np.float64),
                     seams=np.asarray(seam_edges, np.int64).reshape(-1, 2), name=np.array(name))
            self.run_script("bl_export.py", [inp, os.path.abspath(out_path)])



_NOWINDOW = 0x08000000 if os.name == "nt" else 0
