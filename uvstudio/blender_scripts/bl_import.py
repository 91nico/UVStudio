# Läuft innerhalb von Blender:  blender -b [datei.blend] --python bl_import.py -- out.npz [importdatei]
import sys
import os
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
out_path = argv[0]
src = argv[1] if len(argv) > 1 else ""

if src:
    ext = os.path.splitext(src)[1].lower()
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=src)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=src)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=src)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=src)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=src)
    else:
        raise RuntimeError("Nicht unterstütztes Format: " + ext)

depsgraph = bpy.context.evaluated_depsgraph_get()
verts, pverts, pstart, seams, names, loop_uv = [], [], [0], [], [], []
has_uv = True
offset = 0
for ob in bpy.context.scene.objects:
    if ob.type != "MESH" or ob.hide_render:
        continue
    ev = ob.evaluated_get(depsgraph)
    me = ev.to_mesh()
    mw = ob.matrix_world
    n = len(me.vertices)
    co = np.empty(n * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(mw, dtype=np.float64)
    co = co @ m[:3, :3].T + m[:3, 3]
    # Blender Z-up -> intern Y-up: (x, z, -y)
    verts.append(np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1))
    lv = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", lv)
    tot = np.empty(len(me.polygons), np.int64)
    me.polygons.foreach_get("loop_total", tot)
    pverts.append(lv + offset)
    pstart.extend((pstart[-1] + np.cumsum(tot)).tolist())
    for e in me.edges:
        if e.use_seam:
            seams.append((e.vertices[0] + offset, e.vertices[1] + offset))
    if me.uv_layers.active is not None:
        uv = np.empty(len(me.loops) * 2, np.float64)
        me.uv_layers.active.data.foreach_get("uv", uv)
        loop_uv.append(uv.reshape(-1, 2))
    else:
        has_uv = False
    names.append(ob.name)
    offset += n
    ev.to_mesh_clear()

if not verts:
    raise RuntimeError("Keine Mesh-Objekte in der Datei gefunden.")

data = dict(vertices=np.concatenate(verts), poly_verts=np.concatenate(pverts),
            poly_start=np.asarray(pstart, np.int64),
            seams=np.asarray(seams, np.int64).reshape(-1, 2), names=np.array("\n".join(names)))
if has_uv and loop_uv:
    data["loop_uv"] = np.concatenate(loop_uv)
np.savez(out_path, **data)
print("UVSTUDIO_OK")
