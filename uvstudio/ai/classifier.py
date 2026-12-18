"""KI-Objekterkennung: CLIP (ViT-B/32) Zero-Shot über ONNX Runtime, komplett lokal.

Das Modell wird beim ersten Einsatz einmalig von Hugging Face geladen
(Xenova/clip-vit-base-patch32, ~150 MB, quantisiert) und danach offline genutzt.
Das Mesh wird aus mehreren Blickwinkeln gerendert; die gemittelten Bild-
Embeddings werden mit Text-Embeddings der Objektklassen verglichen.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..core.mesh import MeshData
from ..core.profiles import CATEGORIES, PROFILES, PROMPT_TEMPLATES, DEFAULT_PROFILE
from ..core.render import render_views
from ..core.topology import build_topology, face_components

REPO = "Xenova/clip-vit-base-patch32"
FILES_Q = {"vision": "onnx/vision_model_quantized.onnx", "text": "onnx/text_model_quantized.onnx"}
FILES_FP = {"vision": "onnx/vision_model.onnx", "text": "onnx/text_model.onnx"}
TOKENIZER = "tokenizer.json"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def default_model_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".local", "share")
    return Path(base) / "UVStudio" / "models" / "clip-vit-base-patch32"


class ObjectClassifier:
    def __init__(self, model_dir: str | os.PathLike | None = None, quantized: bool = True):
        self.model_dir = Path(model_dir) if model_dir else default_model_dir()
        self.files = FILES_Q if quantized else FILES_FP
        self._vision = self._text = self._tok = None
        self._text_emb = None

    # ------------------------------------------------------------------
    def model_present(self) -> bool:
        return all((self.model_dir / f).is_file() for f in (*self.files.values(), TOKENIZER))

    def ensure_model(self, progress=None) -> None:
        if self.model_present():
            return
        from huggingface_hub import hf_hub_download
        self.model_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate((TOKENIZER, *self.files.values())):
            if progress:
                progress(f"KI-Modell wird geladen ({i + 1}/3): {f}")
            if not (self.model_dir / f).is_file():
                hf_hub_download(REPO, f, local_dir=str(self.model_dir))

    def _load(self):
        if self._vision is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self._vision = ort.InferenceSession(str(self.model_dir / self.files["vision"]), opts, providers=prov)
        self._text = ort.InferenceSession(str(self.model_dir / self.files["text"]), opts, providers=prov)
        self._tok = Tokenizer.from_file(str(self.model_dir / TOKENIZER))

    @staticmethod
    def _pick_output(sess, prefer: str):
        names = [o.name for o in sess.get_outputs()]
        for n in names:
            if prefer in n:
                return n
        return names[0]

    # ------------------------------------------------------------------
    def _encode_text(self, prompt: str) -> np.ndarray:
        ids = np.array([self._tok.encode(prompt).ids[:77]], np.int64)
        feeds = {}
        for inp in self._text.get_inputs():
            if "mask" in inp.name:
                feeds[inp.name] = np.ones_like(ids)
            else:
                feeds[inp.name] = ids
        out = self._text.run([self._pick_output(self._text, "text_embeds")], feeds)[0]
        e = out.reshape(-1)[: out.shape[-1]] if out.ndim > 1 else out
        return e / (np.linalg.norm(e) + 1e-12)

    def _text_embeddings(self) -> np.ndarray:
        if self._text_emb is not None:
            return self._text_emb
        key = hashlib.sha1(json.dumps([[c.key, c.prompts] for c in CATEGORIES] + PROMPT_TEMPLATES
                                      + list(self.files.values())).encode()).hexdigest()[:12]
        cache = self.model_dir / f"text_emb_{key}.npy"
        if cache.is_file():
            self._text_emb = np.load(cache)
            return self._text_emb
        embs = []
        for cat in CATEGORIES:
            vecs = [self._encode_text(t.format(p)) for p in cat.prompts for t in PROMPT_TEMPLATES]
            m = np.mean(vecs, 0)
            embs.append(m / (np.linalg.norm(m) + 1e-12))
        self._text_emb = np.stack(embs).astype(np.float32)
        np.save(cache, self._text_emb)
        return self._text_emb

    def _encode_images(self, images) -> np.ndarray:
        batch = []
        for im in images:
            a = np.asarray(im.convert("RGB").resize((224, 224)), np.float32) / 255.0
            batch.append(((a - MEAN) / STD).transpose(2, 0, 1))
        x = np.stack(batch).astype(np.float32)
        name = self._vision.get_inputs()[0].name
        out = self._vision.run([self._pick_output(self._vision, "image_embeds")], {name: x})[0]
        out = out.reshape(len(images), -1)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)

    # ------------------------------------------------------------------
    def classify(self, mesh: MeshData, progress=None, top_k: int = 5) -> dict:
        geo = geometry_features(mesh)
        self.ensure_model(progress)
        if progress:
            progress("KI-Analyse: Ansichten werden gerendert …")
        self._load()
        text = self._text_embeddings()
        img = self._encode_images(render_views(mesh))
        img_mean = img.mean(0)
        img_mean /= np.linalg.norm(img_mean) + 1e-12
        logits = 100.0 * (text @ img_mean)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        order = np.argsort(-p)
        top = [(CATEGORIES[i].key, CATEGORIES[i].label_de, float(p[i])) for i in order[:top_k]]

        # Profil: Wahrscheinlichkeiten je Profil aufsummieren, Geometrie als schwacher Prior
        prof = {}
        for i, c in enumerate(CATEGORIES):
            prof[c.profile] = prof.get(c.profile, 0.0) + float(p[i])
        hint = geo["profile_hint"]
        prof[hint] = prof.get(hint, 0.0) + 0.15
        profile = max(prof, key=prof.get)
        return {"top": top, "profile": profile, "profile_scores": prof, "geometry": geo,
                "source": "CLIP ViT-B/32 (lokal, ONNX)"}


def geometry_features(mesh: MeshData) -> dict:
    """Messbare Formmerkmale, die die KI-Entscheidung ergänzen."""
    topo = build_topology(mesh.vertices, mesh.faces, mesh.poly_of_tri)
    area = mesh.face_areas()
    man = topo.manifold & ~topo.poly_internal
    sharp = float(np.mean(topo.dihedral[man] > 40)) if man.any() else 0.0
    flat = float(np.mean(topo.dihedral[man] < 2)) if man.any() else 0.0
    comps, _ = face_components(mesh.faces, mesh.vertex_count)
    d = np.sort(mesh.dimensions())[::-1]
    elong = float(d[0] / max(d[2], 1e-9))
    v, e, f = mesh.vertex_count, len(topo.edges), mesh.triangle_count
    genus = (2 * comps - (v - e + f)) / 2 if not topo.boundary.any() else None
    if flat > 0.6 and sharp > 0.15:
        hint = "architectural"
    elif sharp > 0.08:
        hint = "hard_surface"
    elif sharp < 0.01 and flat < 0.2:
        hint = "organic"
    else:
        hint = DEFAULT_PROFILE
    return {"sharp_edge_ratio": sharp, "flat_edge_ratio": flat, "components": int(comps),
            "elongation": elong, "boundary_edges": int(topo.boundary.sum()),
            "genus": None if genus is None else int(round(genus)),
            "surface_area": float(area.sum()), "profile_hint": hint,
            "profile_hint_title": PROFILES[hint].title}


_INSTANCE = None


def classify(mesh: MeshData, progress=None) -> dict:
    """Modulweiter Einstieg für die UI (Singleton, Modell wird nur einmal geladen)."""
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = ObjectClassifier()
    return _INSTANCE.classify(mesh, progress)
