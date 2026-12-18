# blender -b --factory-startup --python bl_export.py -- in.npz out.(blend|fbx|obj|glb)
import os
import sys
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
d = np.load(argv[0])
out = argv[1]
V = d["vertices"]
PV, PS = d["poly_verts"], d["poly_start"]
UV = d["loop_uv"]
S = d["seams"]
name = str(d["name"]) or "UVStudio"

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for m in list(bpy.data.meshes):
    bpy.data.meshes.remove(m)

# intern Y-up -> Blender Z-up: (x, -z, y)
Vb = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
polys = [PV[PS[i]:PS[i + 1]].tolist() for i in range(len(PS) - 1)]
me = bpy.data.meshes.new(name)
me.from_pydata(Vb.tolist(), [], polys)
me.update()
uvl = me.uv_layers.new(name="UVMap")
uvl.data.foreach_set("uv", UV.reshape(-1).astype(np.float32))
seamset = {tuple(sorted(e)) for e in S.tolist()}
for e in me.edges:
    e.use_seam = tuple(sorted(e.vertices)) in seamset
for p in me.polygons:
    p.use_smooth = True
ob = bpy.data.objects.new(name, me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.select_set(True)

# Checker-Material zur Kontrolle
mat = bpy.data.materials.new(name + "_UVCheck")
try:
    mat.use_nodes = True
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexChecker")
    tex.inputs["Scale"].default_value = 16.0
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
except Exception:
    pass
me.materials.append(mat)

ext = os.path.splitext(out)[1].lower()
if ext == ".blend":
    bpy.ops.wm.save_as_mainfile(filepath=out, check_existing=False)
elif ext == ".fbx":
    bpy.ops.export_scene.fbx(filepath=out, use_selection=True)
elif ext == ".obj":
    bpy.ops.wm.obj_export(filepath=out, export_selected_objects=True)
elif ext in (".glb", ".gltf"):
    bpy.ops.export_scene.gltf(filepath=out, use_selection=True)
else:
    raise RuntimeError("Unbekanntes Exportformat " + ext)
print("UVSTUDIO_OK")
