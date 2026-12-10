# -*- coding: utf-8 -*-
# Stylized character inspired by the reference: elf girl, long white hair,
# white qipao dress, jade/gold ornaments.
# Built procedurally with bpy. Front of the character faces -Y.

import bpy
import bmesh
import math
import os
import traceback
from mathutils import Vector, Matrix, Euler

OUT_DIR = r"C:\Users\ghofu\Documents\blender_elf"
BLEND_PATH = os.path.join(OUT_DIR, "elf_character.blend")
RENDER_PATH = os.path.join(OUT_DIR, "elf_preview.png")

TAU = math.pi * 2.0


# --------------------------------------------------------------------------
# scene helpers
# --------------------------------------------------------------------------
def wipe_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                 bpy.data.lights, bpy.data.cameras):
        for block in list(coll):
            if block.users == 0:
                coll.remove(block)


def make_mat(name, color, rough=0.5, metal=0.0, coat=0.0, spec=0.5, ior=1.45):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")

    def setin(key, val):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = val

    setin("Base Color", (color[0], color[1], color[2], 1.0))
    setin("Roughness", rough)
    setin("Metallic", metal)
    setin("IOR", ior)
    setin("Specular IOR Level", spec)
    setin("Coat Weight", coat)
    setin("Coat Roughness", 0.12)
    m.diffuse_color = (color[0], color[1], color[2], 1.0)
    m.roughness = rough
    m.metallic = metal
    return m


def mesh_obj(name, verts, faces, material=None, smooth=True,
             subsurf=0, solidify=0.0, closed_for_normals=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.validate(clean_customdata=False)
    me.update()

    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()

    if smooth:
        for p in me.polygons:
            p.use_smooth = True

    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if material is not None:
        me.materials.append(material)
    if solidify:
        md = ob.modifiers.new("Solidify", "SOLIDIFY")
        md.thickness = solidify
        md.offset = 0.0
    if subsurf:
        md = ob.modifiers.new("Subsurf", "SUBSURF")
        md.levels = subsurf
        md.render_levels = subsurf
    return ob


def transform_verts(verts, translate=(0, 0, 0), scale=(1, 1, 1), rot=(0, 0, 0)):
    M = (Matrix.Translation(Vector(translate))
         @ Euler(rot, "XYZ").to_matrix().to_4x4()
         @ Matrix.Diagonal(Vector((scale[0], scale[1], scale[2], 1.0))))
    return [M @ Vector(v) for v in verts]


# --------------------------------------------------------------------------
# primitive builders
# --------------------------------------------------------------------------
def ring_full(z, rx, ry, n=40, cx=0.0, cy=0.0):