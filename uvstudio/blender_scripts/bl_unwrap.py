# blender -b --factory-startup --python bl_unwrap.py -- in.npz out.npz
import sys
import bpy
import bmesh
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
d = np.load(argv[0])
V, F, S = d["vertices"], d["faces"], d["seams"]
method = str(d["method"])
margin = float(d["margin"])
rotate = bool(d["rotate"])

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
me = bpy.data.meshes.new("uv")
me.from_pydata([tuple(v) for v in V.tolist()], [], [tuple(f) for f in F.tolist()])
me.update()
ob = bpy.data.objects.new("uv", me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.select_set(True)

seamset = {tuple(sorted(e)) for e in S.tolist()}
for e in me.edges:
    e.use_seam = tuple(sorted(e.vertices)) in seamset
me.uv_layers.new(name="UVMap")

bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
used = method
try:
    bpy.ops.uv.unwrap(method=method, margin=margin)
except TypeError:
    used = "ANGLE_BASED"
    bpy.ops.uv.unwrap(method=used, margin=margin)
try:
    bpy.ops.uv.select_all(action="SELECT")
except Exception:
    pass
try:
    bpy.ops.uv.pack_islands(rotate=rotate, margin=margin)
except Exception as ex:  # ältere Versionen/Kontext
    print("pack_islands übersprungen:", ex)
bpy.ops.object.mode_set(mode="OBJECT")

# Loops -> Dreiecksecken (Reihenfolge wie Eingabe, from_pydata erhält sie)
uv = np.empty(len(me.loops) * 2, np.float64)
me.uv_layers["UVMap"].data.foreach_get("uv", uv)
lv = np.empty(len(me.loops), np.int64)
me.loops.foreach_get("vertex_index", lv)
uv = uv.reshape(-1, 3, 2)
lv = lv.reshape(-1, 3)
out = np.empty_like(uv)
for c in range(3):
    col = np.argmax(lv == F[:, c:c + 1], axis=1)
    out[:, c] = uv[np.arange(len(F)), col]
np.savez(argv[1], corner_uv=out, method=np.array(used))
print("UVSTUDIO_OK")
