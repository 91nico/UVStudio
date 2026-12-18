"""Import/Export von 3D-Modellen."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .mesh import MeshData, UVLayout, build_mesh

IMPORT_FORMATS = (".obj", ".fbx", ".glb", ".gltf", ".ply", ".stl")
EXPORT_FORMATS = (".obj", ".glb", ".fbx")


class ImportError_(RuntimeError):
    pass


# ----------------------------------------------------------------------
# Import
# ----------------------------------------------------------------------
def load_mesh(path: str, bridge=None) -> MeshData:
    path = str(path)
    ext = Path(path).suffix.lower()
    name = Path(path).stem
    if ext not in IMPORT_FORMATS:
        raise ImportError_(f"Format {ext} wird nicht unterstützt.")
    if ext == ".fbx":
        try:
            return _load_fbx_ufbx(path)
        except ModuleNotFoundError:
            if bridge is None or not bridge.available:
                raise ImportError_("FBX-Import benötigt das Paket 'ufbx' (pip install ufbx) oder Blender.")
            return _load_via_blender(path, bridge)
    if ext == ".obj":
        return _load_obj(path)
    return _load_trimesh(path)


def _ufbx_extract(path: str, out_npz: str) -> None:
    """Läuft in einem eigenen Prozess (die ufbx-Bindings stürzen beim Aufräumen ab).
    Schreibt die Geometrie als npz und beendet den Prozess hart."""
    import ufbx
    scene = ufbx.load_file(path, target_axes=ufbx.axes_right_handed_y_up, target_unit_meters=1.0,
                           space_conversion=ufbx.SpaceConversion.MODIFY_GEOMETRY)
    V, PV, PS, LUV, names = [], [], [0], [], []
    off, has_uv = 0, True
    for node in scene.nodes:
        mesh = node.mesh
        if mesh is None or mesh.num_faces == 0:
            continue
        pos = np.array(mesh.vertices, np.float64).reshape(-1, 3)
        M = node.geometry_to_world
        A = np.array([[M.c0.x, M.c1.x, M.c2.x], [M.c0.y, M.c1.y, M.c2.y], [M.c0.z, M.c1.z, M.c2.z]])
        pos = pos @ A.T + np.array([M.c3.x, M.c3.y, M.c3.z])
        vidx = np.array(mesh.vertex_indices, np.int64)
        uv = mesh.vertex_uv
        uv_ok = bool(uv.exists)
        if uv_ok:
            uv_vals = np.array(uv.values, np.float64).reshape(-1, 2)
            uv_idx = np.array(uv.indices, np.int64)
        for f in mesh.faces:
            n = f.num_indices
            if n < 3:
                continue
            rng = np.arange(f.index_begin, f.index_begin + n)
            PV.append(vidx[rng] + off)
            PS.append(PS[-1] + n)
            if uv_ok:
                LUV.append(uv_vals[uv_idx[rng]])
        has_uv &= uv_ok
        V.append(pos)
        names.append(str(node.name))
        off += len(pos)
    data = {"ok": np.array(1)}
    if V:
        data.update(vertices=np.concatenate(V), poly_verts=np.concatenate(PV),
                    poly_start=np.asarray(PS, np.int64), names=np.array("\n".join(names)))
        if has_uv and LUV:
            data["loop_uv"] = np.concatenate(LUV)
    np.savez(out_npz, **data)
    os._exit(0)


def _load_fbx_ufbx(path: str) -> MeshData:
    """FBX direkt über ufbx (ohne Blender), isoliert in einem Hilfsprozess."""
    import importlib.util
    import multiprocessing as mp
    import tempfile
    if importlib.util.find_spec("ufbx") is None:
        raise ModuleNotFoundError("ufbx")
    with tempfile.TemporaryDirectory(prefix="uvstudio_fbx_") as td:
        out = os.path.join(td, "fbx.npz")
        ctx = mp.get_context("spawn")
        proc = ctx.Process(target=_ufbx_extract, args=(os.path.abspath(path), out), daemon=True)
        proc.start()
        proc.join(300)
        if proc.is_alive():
            proc.kill()
            raise ImportError_("FBX-Import: Zeitüberschreitung.")
        if not os.path.isfile(out):
            raise ImportError_(f"FBX-Datei konnte nicht gelesen werden (Code {proc.exitcode}).")
        with np.load(out, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
    if "vertices" not in data:
        raise ImportError_("Die FBX-Datei enthält keine Meshes.")
    mesh = build_mesh(Path(path).stem, data["vertices"], data["poly_verts"], data["poly_start"],
                      source_path=path, source_format=".fbx",
                      object_names=str(data["names"]).split("\n"))
    if "loop_uv" in data and mesh.polygon_count == len(data["poly_start"]) - 1:
        mesh.imported_uv = _layout_from_loop_uv(mesh, data["loop_uv"])
    return mesh


def _load_via_blender(path: str, bridge) -> MeshData:
    d = bridge.import_file(path)
    names = str(d.get("names", "")).split("\n")
    mesh = build_mesh(Path(path).stem, d["vertices"], d["poly_verts"], d["poly_start"],
                      source_path=path, source_format=Path(path).suffix.lower(), object_names=names)
    if "loop_uv" in d and mesh.polygon_count == len(d["poly_start"]) - 1:
        mesh.imported_uv = _layout_from_loop_uv(mesh, d["loop_uv"])
    return mesh


def _load_obj(path: str) -> MeshData:
    verts, uvs, pv, pvt, ps = [], [], [], [], [0]
    objects = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.split()
            if not parts:
                continue
            tag = parts[0]
            if tag == "v":
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "vt":
                uvs.append((float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.0))
            elif tag == "f":
                loop_v, loop_t = [], []
                for tok in parts[1:]:
                    sp = tok.split("/")
                    vi = int(sp[0])
                    vi = vi - 1 if vi > 0 else len(verts) + vi
                    loop_v.append(vi)
                    if len(sp) > 1 and sp[1]:
                        ti = int(sp[1])
                        loop_t.append(ti - 1 if ti > 0 else len(uvs) + ti)
                    else:
                        loop_t.append(-1)
                if len(loop_v) >= 3:
                    pv.extend(loop_v)
                    pvt.extend(loop_t)
                    ps.append(len(pv))
            elif tag in ("o", "g") and len(parts) > 1:
                objects.append(" ".join(parts[1:]))
    if not pv:
        raise ImportError_("Die OBJ-Datei enthält keine Flächen.")
    mesh = build_mesh(Path(path).stem, np.asarray(verts), np.asarray(pv), np.asarray(ps),
                      source_path=path, source_format=".obj", object_names=objects)
    pvt = np.asarray(pvt)
    if uvs and (pvt >= 0).all() and mesh.polygon_count == len(ps) - 1:
        mesh.imported_uv = _layout_from_loop_uv(mesh, np.asarray(uvs)[pvt])
    return mesh


def _load_trimesh(path: str) -> MeshData:
    import trimesh
    scene = trimesh.load(path, force="scene", process=False)
    meshes = []
    for node in scene.graph.nodes_geometry:
        tf, geom_name = scene.graph[node]
        g = scene.geometry[geom_name]
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        g = g.copy()
        g.apply_transform(tf)
        meshes.append((node, g))
    if not meshes:
        raise ImportError_("Keine Dreiecksgeometrie in der Datei gefunden.")
    V, F, LUV, off, has_uv = [], [], [], 0, True
    for _, g in meshes:
        V.append(np.asarray(g.vertices, np.float64))
        F.append(np.asarray(g.faces, np.int64) + off)
        uv = getattr(g.visual, "uv", None)
        if uv is not None and len(uv) == len(g.vertices):
            LUV.append(np.asarray(uv, np.float64)[g.faces].reshape(-1, 2))
        else:
            has_uv = False
        off += len(g.vertices)
    F = np.concatenate(F)
    pv = F.reshape(-1)
    ps = np.arange(0, len(pv) + 1, 3)
    mesh = build_mesh(Path(path).stem, np.concatenate(V), pv, ps, source_path=path,
                      source_format=Path(path).suffix.lower(), object_names=[n for n, _ in meshes])
    if has_uv and LUV and mesh.polygon_count == len(ps) - 1:
        mesh.imported_uv = _layout_from_loop_uv(mesh, np.concatenate(LUV))
    return mesh


def _layout_from_loop_uv(mesh: MeshData, loop_uv: np.ndarray) -> UVLayout | None:
    """UV pro Polygon-Loop -> UVLayout auf den Dreiecken."""
    from .unwrap import layout_from_corner_uvs
    try:
        n_loops = len(mesh.poly_verts)
        if len(loop_uv) != n_loops:
            return None
        poly_of_loop = np.repeat(np.arange(mesh.polygon_count), np.diff(mesh.poly_start))
        nv = mesh.vertex_count
        keys = poly_of_loop * nv + mesh.poly_verts
        order = np.argsort(keys)
        tri_keys = mesh.poly_of_tri[:, None] * nv + mesh.faces
        pos = np.searchsorted(keys[order], tri_keys)
        loops = order[np.clip(pos, 0, n_loops - 1)]
        corner = loop_uv[loops]
        if np.ptp(corner.reshape(-1, 2), axis=0).max() < 1e-9:
            return None
        lay = layout_from_corner_uvs(mesh, corner, "import")
        return lay
    except Exception:
        return None


# ----------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------
def export_polygons(mesh: MeshData, layout: UVLayout):
    """Rekonstruiert Polygone mit UVs pro Loop. Polygone, die von einer UV-Naht durchschnitten
    werden, werden als Dreiecke ausgegeben. Gibt (poly_verts, poly_start, loop_uv_index) zurück."""
    nv = mesh.vertex_count
    tri_poly = np.repeat(mesh.poly_of_tri, 3)
    tri_vert = mesh.faces.reshape(-1)
    tri_uv = layout.uv_faces.reshape(-1)
    key = tri_poly * nv + tri_vert
    trip = np.unique(np.stack([key, tri_uv], 1), axis=0)
    k_unique, counts = np.unique(trip[:, 0], return_counts=True)
    bad_keys = k_unique[counts > 1]
    bad_polys = np.unique(bad_keys // nv)
    covered = np.zeros(mesh.polygon_count, bool)
    covered[mesh.poly_of_tri] = True
    good = covered.copy()
    good[bad_polys] = False

    ks, idx = np.unique(trip[:, 0], return_index=True)
    lookup_keys = ks
    lookup_uv = trip[idx, 1]

    pv, ps, luv = [], [0], []
    sizes = np.diff(mesh.poly_start)
    good_idx = np.nonzero(good)[0]
    if len(good_idx):
        loops = np.concatenate([np.arange(mesh.poly_start[p], mesh.poly_start[p + 1]) for p in good_idx])
        lp = np.repeat(good_idx, sizes[good_idx])
        lv = mesh.poly_verts[loops]
        pos = np.searchsorted(lookup_keys, lp * nv + lv)
        pv.append(lv)
        luv.append(lookup_uv[pos])
        ps_good = np.cumsum(sizes[good_idx])
    else:
        ps_good = np.zeros(0, np.int64)
    bad_tris = np.nonzero(~good[mesh.poly_of_tri] & covered[mesh.poly_of_tri])[0]
    if len(bad_tris):
        pv.append(mesh.faces[bad_tris].reshape(-1))
        luv.append(layout.uv_faces[bad_tris].reshape(-1))
    pv = np.concatenate(pv) if pv else np.zeros(0, np.int64)
    luv = np.concatenate(luv) if luv else np.zeros(0, np.int64)
    starts = [0] + ps_good.tolist()
    base = starts[-1]
    starts += (base + 3 * np.arange(1, len(bad_tris) + 1)).tolist()
    return pv.astype(np.int64), np.asarray(starts, np.int64), luv.astype(np.int64)


def export_mesh(mesh: MeshData, layout: UVLayout, seam_edges: np.ndarray, path: str, bridge=None):
    ext = Path(path).suffix.lower()
    if ext == ".obj":
        return _export_obj(mesh, layout, path)
    if ext in (".glb", ".gltf"):
        return _export_glb(mesh, layout, path)
    if ext == ".fbx":
        if bridge is None or not bridge.available:
            raise RuntimeError("Für den FBX-Export wird Blender benötigt (Pfad unter Einstellungen). "
                               "Alternativ als .obj oder .glb exportieren – beide importiert Blender direkt.")
        pv, ps, luv = export_polygons(mesh, layout)
        bridge.export(path, mesh.name, mesh.vertices, pv, ps, layout.uv_coords[luv], seam_edges)
        return path
    raise RuntimeError(f"Exportformat {ext} wird nicht unterstützt.")


def _export_obj(mesh: MeshData, layout: UVLayout, path: str):
    pv, ps, luv = export_polygons(mesh, layout)
    lines = [f"# UV Studio export\no {mesh.name}\n"]
    lines.append("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in mesh.vertices))
    lines.append("".join(f"vt {u:.6f} {v:.6f}\n" for u, v in layout.uv_coords))
    lines.append("s 1\n")
    out = []
    for i in range(len(ps) - 1):
        a, b = ps[i], ps[i + 1]
        out.append("f " + " ".join(f"{v + 1}/{t + 1}" for v, t in zip(pv[a:b], luv[a:b])) + "\n")
    lines.append("".join(out))
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    return path


def _export_glb(mesh: MeshData, layout: UVLayout, path: str):
    import trimesh
    from trimesh.visual import TextureVisuals
    v = mesh.vertices[layout.uv_vert]
    tm = trimesh.Trimesh(vertices=v, faces=layout.uv_faces, process=False,
                         visual=TextureVisuals(uv=layout.uv_coords))
    tm.export(path)
    return path


def export_uv_png(layout: UVLayout, path: str, size: int = 2048, fill: bool = True,
                  line_color=(255, 255, 255, 255), background=(0, 0, 0, 0)):
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (size, size), background)
    dr = ImageDraw.Draw(img)
    uv = layout.uv_coords[layout.uv_faces] * np.array([size - 1, size - 1])
    uv[..., 1] = (size - 1) - uv[..., 1]
    if fill and layout.island_of_face is not None:
        rng = np.random.default_rng(7)
        pal = (rng.uniform(0.35, 0.85, (max(layout.island_count, 1), 3)) * 255).astype(int)
        for f, tri in enumerate(uv):
            c = pal[layout.island_of_face[f]]
            dr.polygon([tuple(p) for p in tri], fill=(int(c[0]), int(c[1]), int(c[2]), 90))
    e = np.sort(np.stack([layout.uv_faces, np.roll(layout.uv_faces, -1, 1)], 2).reshape(-1, 2), 1)
    e = np.unique(e, axis=0)
    pts = layout.uv_coords[e] * (size - 1)
    pts[..., 1] = (size - 1) - pts[..., 1]
    for (x0, y0), (x1, y1) in pts:
        dr.line((x0, y0, x1, y1), fill=line_color, width=1)
    img.save(path)
    return path
