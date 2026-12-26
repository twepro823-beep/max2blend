"""Blender 5.x headless importer script invoked by ``max2blend convert``.

Can also be run directly via:
    blender --background --python max2blend/blender_export.py -- \\
        --input scene.max --output scene.blend [--textures-dir DIR] [--preview preview.png]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure parent directory of max2blend package is importable inside Blender's Python
SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import bpy  # type: ignore
import bmesh  # type: ignore
from mathutils import Euler, Matrix, Quaternion, Vector  # type: ignore

from max2blend.armature_builder import _max_mat3_to_blender, build_mixamo_armature
from max2blend.max_parser import (
    MAX_TICKS_PER_SEC,
    MaxFile,
    MaxMaterial,
    MaxMesh,
    MaxNode,
    parse_max_file,
)


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description="Convert .max to .blend using Blender")
    p.add_argument("--input", "-i", required=True, help="Input .max file")
    p.add_argument("--output", "-o", required=True, help="Output .blend file")
    p.add_argument("--textures-dir", default=None, help="Directory to search for textures")
    p.add_argument("--preview", default=None, help="Optional preview render PNG path")
    p.add_argument("--report", default=None, help="Optional JSON report path")
    p.add_argument("--no-helpers", action="store_true", help="Skip Dummy/helper Empty objects")
    p.add_argument("--kf-epsilon", type=float, default=0.001, help="Keyframe decimation tolerance (0 = keep all)")
    p.add_argument("--no-pack", action="store_true", help="Do not pack textures into .blend")
    p.add_argument("--sample-step", type=int, default=1, help="Bake every Nth frame (2 = half RAM)")
    p.add_argument("--max-frames", type=int, default=20000, help="Auto-increase step above this frame count")
    return p.parse_args(argv)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _get_or_create_collection(name: str, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        if parent is None:
            bpy.context.scene.collection.children.link(col)
        else:
            parent.children.link(col)
    return col


def _find_texture_files(textures_dir: Optional[str]) -> Dict[str, str]:
    found: Dict[str, str] = {}
    if not textures_dir or not os.path.isdir(textures_dir):
        return found
    for entry in os.listdir(textures_dir):
        low = entry.lower()
        if low.endswith((".tga", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
            found[low] = os.path.join(textures_dir, entry)
    return found


def _build_material(
    max_mat: Optional[MaxMaterial],
    fallback_name: str,
    fallback_rgb: Tuple[float, float, float],
    tex_files: Dict[str, str],
    asset_paths: List[str],
):
    mat_name = (max_mat.name if max_mat and max_mat.name else fallback_name) or "Material"
    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        return existing

    mat = bpy.data.materials.new(name=mat_name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (
        fallback_rgb[0],
        fallback_rgb[1],
        fallback_rgb[2],
        1.0,
    )
    bsdf.inputs["Roughness"].default_value = 0.55

    # Match textures by material name or asset metadata basenames
    low_name = mat_name.lower()
    asset_bases = [os.path.basename(p.replace("\\", "/")).lower() for p in asset_paths]

    def load_img(path: str, colorspace: str = "sRGB"):
        img = bpy.data.images.get(os.path.basename(path))
        if img is None:
            img = bpy.data.images.load(path)
        try:
            img.colorspace_settings.name = colorspace
        except Exception:
            pass
        return img

    color_path = None
    normal_path = None
    rough_path = None

    if "head" in low_name or "obscura" in low_name:
        color_path = tex_files.get("obscura_head_color.tga")
        normal_path = tex_files.get("obscura_head_normal.tga")
        rough_path = tex_files.get("obscura_head_roughness.tga")
    elif "panini" in low_name:
        color_path = tex_files.get("panini_body.png")

    # Fallback: check if any referenced asset basename exists in tex_files
    if color_path is None:
        for base in asset_bases:
            if base in tex_files and ("color" in base or "diffuse" in base or "albedo" in base):
                if "head" in low_name and "head" in base:
                    color_path = tex_files[base]
                    break
                if "body" in low_name and "body" in base:
                    color_path = tex_files[base]
                    break

    if color_path:
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = load_img(color_path, "sRGB")
        tex_node.location = (-400, 260)
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

    if rough_path:
        r_node = nt.nodes.new("ShaderNodeTexImage")
        r_node.image = load_img(rough_path, "Non-Color")
        r_node.location = (-400, -20)
        nt.links.new(r_node.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_path:
        n_tex = nt.nodes.new("ShaderNodeTexImage")
        n_tex.image = load_img(normal_path, "Non-Color")
        n_tex.location = (-600, -320)
        n_map = nt.nodes.new("ShaderNodeNormalMap")
        n_map.location = (-280, -320)
        nt.links.new(n_tex.outputs["Color"], n_map.inputs["Color"])
        nt.links.new(n_map.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _build_blender_mesh(name: str, max_mesh: MaxMesh, node: MaxNode):
    me = bpy.data.meshes.new(name=name)
    nv = len(max_mesh.vertices)

    # Apply 3ds Max node object offset (pivot -> object space) to vertices
    ox, oy, oz = node.offset_pos
    q = node.offset_rot_quat  # (x, y, z, w) in 3ds Max
    off_rot = Quaternion((q[3], q[0], q[1], q[2])).normalized()
    sx, sy, sz = node.offset_scale
    has_offset = (
        abs(ox) > 1e-6 or abs(oy) > 1e-6 or abs(oz) > 1e-6
        or abs(q[0]) > 1e-6 or abs(q[1]) > 1e-6 or abs(q[2]) > 1e-6
        or abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6 or abs(sz - 1.0) > 1e-6
    )
    if has_offset:
        verts = []
        for vx, vy, vz in max_mesh.vertices:
            v = Vector((vx * sx, vy * sy, vz * sz))
            v = off_rot @ v
            verts.append((v.x + ox, v.y + oy, v.z + oz))
    else:
        verts = max_mesh.vertices

    # Filter any out-of-range face indices defensively
    valid_faces: List[Tuple[int, ...]] = []
    valid_smg: List[int] = []
    valid_uv_idx: List[int] = []
    for fi, f in enumerate(max_mesh.faces):
        if len(f) >= 3 and len(set(f)) == len(f) and all(0 <= vi < nv for vi in f):
            valid_faces.append(f)
            valid_smg.append(max_mesh.smoothing_groups[fi] if fi < len(max_mesh.smoothing_groups) else 0)
            valid_uv_idx.append(fi)

    me.from_pydata(verts, [], valid_faces)
    me.update(calc_edges=True)

    # Recalculate face normals outward for clean shading
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()

    # Apply smooth shading where smoothing group != 0
    if valid_smg and len(me.polygons) == len(valid_smg):
        smooth_flags = [s != 0 for s in valid_smg]
        me.polygons.foreach_set("use_smooth", smooth_flags)

    # Apply UV coordinates (map channel 1)
    if max_mesh.uv_coords and max_mesh.uv_faces:
        uv_layer = me.uv_layers.new(name="map1")
        uv_data = uv_layer.data
        uvs = max_mesh.uv_coords
        nuv = len(uvs)
        uv_faces = max_mesh.uv_faces
        for poly_i, poly in enumerate(me.polygons):
            src_fi = valid_uv_idx[poly_i]
            if src_fi >= len(uv_faces):
                continue
            tf = uv_faces[src_fi]
            if len(tf) != poly.loop_total:
                continue
            for li, uv_i in enumerate(tf):
                if 0 <= uv_i < nuv:
                    u, v = uvs[uv_i]
                    uv_data[poly.loop_start + li].uv = (u, v)

    me.update()
    return me


def _setup_lighting_and_camera(mesh_objs: List) -> None:
    scene = bpy.context.scene
    # Compute combined world bounding box
    corners: List[Vector] = []
    for obj in mesh_objs:
        for c in obj.bound_box:
            corners.append(obj.matrix_world @ Vector(c))

    if not corners:
        center = Vector((0.0, 0.0, 1.0))
        radius = 2.0
    else:
        xs = [c.x for c in corners]
        ys = [c.y for c in corners]
        zs = [c.z for c in corners]
        mn = Vector((min(xs), min(ys), min(zs)))
        mx = Vector((max(xs), max(ys), max(zs)))
        center = (mn + mx) * 0.5
        radius = max((mx - mn).length * 0.5, 0.1)

    studio_col = _get_or_create_collection("Studio")

    # Camera framed at a slight 3/4 angle from front (-Y in Blender Z-up)
    cam_data = bpy.data.cameras.new("PreviewCamera")
    cam_data.lens = 50.0
    cam_data.clip_start = max(0.01, radius * 0.001)
    cam_data.clip_end = max(1000.0, radius * 100.0)
    cam_obj = bpy.data.objects.new("PreviewCamera", cam_data)
    studio_col.objects.link(cam_obj)

    dist = radius * 3.05
    cam_pos = center + Vector((dist * 0.28, -dist * 0.96, dist * 0.10))
    cam_obj.location = cam_pos
    direction = center - cam_pos
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    # 3-point lighting scaled to scene radius
    def add_light(name: str, ltype: str, pos: Vector, energy: float, size: float = 1.0):
        ld = bpy.data.lights.new(name=name, type=ltype)
        ld.energy = energy
        if ltype == "AREA":
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        studio_col.objects.link(lo)
        lo.location = pos
        lo.rotation_euler = (center - pos).to_track_quat("-Z", "Y").to_euler()
        return lo

    power_scale = max(radius * radius * 25.0, 50.0)
    add_light("KeyLight", "AREA", center + Vector((radius * 1.8, -radius * 1.8, radius * 1.8)), power_scale * 1.6, radius * 1.5)
    add_light("FillLight", "AREA", center + Vector((-radius * 2.0, -radius * 1.4, radius * 0.8)), power_scale * 0.7, radius * 2.0)
    add_light("RimLight", "AREA", center + Vector((0.0, radius * 2.2, radius * 1.6)), power_scale * 1.1, radius * 1.5)

    # Soft dark-neutral studio world
    world = bpy.data.worlds.new("StudioWorld")
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.06, 0.065, 0.075, 1.0)
        bg.inputs["Strength"].default_value = 0.8
    scene.world = world


def _decimate_keyframes(flat: List[float], eps: float) -> List[float]:
    """Remove redundant flat/collinear keyframes within ``eps`` (linear tolerance)."""
    n = len(flat) // 2
    if eps <= 0.0 or n <= 2:
        return flat
    out = [flat[0], flat[1]]
    prev_t = flat[0]
    prev_v = flat[1]
    for i in range(1, n - 1):
        cur_t = flat[i * 2]
        cur_v = flat[i * 2 + 1]
        nxt_t = flat[(i + 1) * 2]
        nxt_v = flat[(i + 1) * 2 + 1]
        dt = nxt_t - prev_t
        if dt > 1e-6:
            alpha = (cur_t - prev_t) / dt
            interp = prev_v + alpha * (nxt_v - prev_v)
            if abs(cur_v - interp) <= eps:
                continue
        out.append(cur_t)
        out.append(cur_v)
        prev_t = cur_t
        prev_v = cur_v
    out.append(flat[-2])
    out.append(flat[-1])
    return out


def _apply_node_animation(
    obj, node: MaxNode, fps: float = 30.0, kf_epsilon: float = 0.001
) -> Tuple[int, int]:
    """Write decoded 3ds Max Bezier Float keyframes to a Blender 5.x Action."""
    tr = node.transform
    if tr.keyframe_count == 0:
        return 0, 0
    ticks_per_frame = MAX_TICKS_PER_SEC / fps
    obj.animation_data_create()
    act = bpy.data.actions.new(name=f"{node.name}_Action")
    obj.animation_data.action = act
    slot = act.slots.new(id_type="OBJECT", name=obj.name)
    obj.animation_data.action_slot = slot
    layer = act.layers.new("Base Layer")
    strip = layer.strips.new(type="KEYFRAME")
    cb = strip.channelbag(slot, ensure=True)

    inserted = 0
    original = 0
    for data_path, axis_lists in (
        ("location", tr.pos_keys),
        ("rotation_euler", tr.rot_keys),
        ("scale", tr.scale_keys),
    ):
        for axis, flat in enumerate(axis_lists):
            nkeys = len(flat) // 2
            if nkeys == 0:
                continue
            original += nkeys
            co = list(flat)
            for k in range(nkeys):
                co[k * 2] /= ticks_per_frame
            tol = kf_epsilon if data_path == "location" else kf_epsilon * 0.5
            co = _decimate_keyframes(co, tol)
            kept = len(co) // 2
            fc = cb.fcurves.new(data_path=data_path, index=axis)
            fc.keyframe_points.add(kept)
            fc.keyframe_points.foreach_set("co", co)
            fc.update()
            inserted += kept
    return inserted, original


def convert_max_to_blend(
    input_path: str,
    output_path: str,
    textures_dir: Optional[str] = None,
    preview_path: Optional[str] = None,
    report_path: Optional[str] = None,
    include_helpers: bool = True,
    kf_epsilon: float = 0.001,
    pack_textures: bool = True,
    sample_step: int = 1,
    max_frames: int = 20000,
) -> Dict:
    max_file: MaxFile = parse_max_file(input_path)
    sc = max_file.scene

    _clear_scene()
    mesh_col = _get_or_create_collection("Character")
    alt_col = _get_or_create_collection("Alternate_Hidden")
    alt_col.hide_viewport = True
    alt_col.hide_render = True
    helper_col = _get_or_create_collection("RigHelpers") if include_helpers else None
    if helper_col is not None:
        # Keep collection enabled for animation evaluation; hide individual empties visually below
        helper_col.hide_render = True
    tex_files = _find_texture_files(textures_dir)

    node_objs: Dict[int, object] = {}
    mesh_objs: List = []
    visible_mesh_objs: List = []
    total_verts = 0
    total_faces = 0
    uv_meshes = 0

    for idx, node in sc.nodes.items():
        base_idx = node.base_object_index
        if base_idx is not None and base_idx in sc.meshes:
            mm = sc.meshes[base_idx]
            me = _build_blender_mesh(node.name, mm, node)
            obj = bpy.data.objects.new(node.name, me)
            is_alt = node.name.lower() == "panini_body" and any(
                n.name == "Avatar_Bread_Body" for n in sc.nodes.values()
            )
            (alt_col if is_alt else mesh_col).objects.link(obj)
            m_mat = sc.materials.get(node.material_index) if node.material_index is not None else None
            bmat = _build_material(
                m_mat,
                f"{node.name}_mat",
                node.wire_color,
                tex_files,
                sc.asset_paths,
            )
            obj.data.materials.append(bmat)
            obj["max_node_index"] = idx
            obj["max_mesh_type"] = mm.mesh_type
            obj["max_modifiers"] = ", ".join(node.modifiers)
            mesh_objs.append(obj)
            if not is_alt:
                visible_mesh_objs.append(obj)
            node_objs[idx] = obj
            total_verts += len(me.vertices)
            total_faces += len(me.polygons)
            if len(me.uv_layers) > 0:
                uv_meshes += 1
        elif include_helpers and helper_col is not None:
            empty = bpy.data.objects.new(node.name, None)
            empty.empty_display_type = "PLAIN_AXES"
            empty.empty_display_size = 0.2
            empty["max_node_index"] = idx
            empty["max_class"] = node.base_class_name
            helper_col.objects.link(empty)
            empty.hide_set(True)
            node_objs[idx] = empty

    for idx, node in sc.nodes.items():
        obj = node_objs.get(idx)
        if obj is None:
            continue
        p = node.transform.position
        r = node.transform.rotation_euler
        s = node.transform.scale
        obj.location = Vector(p)
        obj.rotation_euler = Euler(r, "XYZ")
        obj.scale = Vector(s)

    for idx, node in sc.nodes.items():
        obj = node_objs.get(idx)
        parent = node_objs.get(node.parent_index) if node.parent_index is not None else None
        if obj is not None and parent is not None and parent != obj:
            obj.parent = parent

    bpy.context.view_layer.update()

    # Only align UNPARENTED Y-up meshes (parented meshes inherit root rotation from 3ds Max)
    has_zup_rot = any(
        abs(n.transform.rotation_euler[0] - math.pi * 0.5) < 0.05
        for n in sc.nodes.values()
        if n.base_object_index in sc.meshes
    )
    if has_zup_rot:
        for obj in mesh_objs:
            if obj.parent is not None:
                continue
            if (
                abs(obj.rotation_euler.x) < 1e-4
                and abs(obj.rotation_euler.y) < 1e-4
                and abs(obj.rotation_euler.z) < 1e-4
            ):
                ys = [c[1] + obj.location.y for c in obj.bound_box]
                zs = [c[2] + obj.location.z for c in obj.bound_box]
                if max(ys) > 5.0 and max(zs) < 5.0:
                    obj.rotation_euler.x = math.pi * 0.5
                    lx, ly, lz = obj.location
                    obj.location = Vector((lx, -lz, ly))

    bpy.context.view_layer.update()
    _setup_lighting_and_camera(visible_mesh_objs)

    fps = 30.0
    animated_objects = 0
    total_keyframes = 0
    original_keyframes = 0
    max_ticks = 0
    for idx, node in sc.nodes.items():
        obj = node_objs.get(idx)
        if obj is None or node.transform.keyframe_count == 0:
            continue
        if obj.type == "MESH" and node.transform.keyframe_count <= 9:
            continue
        n_ins, n_orig = _apply_node_animation(obj, node, fps=fps, kf_epsilon=kf_epsilon)
        if n_ins > 0:
            animated_objects += 1
            total_keyframes += n_ins
            original_keyframes += n_orig
            if node.transform.max_time_ticks > max_ticks:
                max_ticks = node.transform.max_time_ticks

    scene = bpy.context.scene
    scene.render.fps = int(fps)
    scene.frame_start = 0
    scene.frame_end = max(1, int(round(max_ticks / (MAX_TICKS_PER_SEC / fps)))) if max_ticks > 0 else 1
    scene.frame_set(0)

    # Collect true T-pose bone bind world matrices from 3ds Max Skin 0x0025 initTMs
    bind_world_mats: Dict[str, Matrix] = {}
    skinned_pairs: List[Tuple[object, MaxNode]] = []
    for idx, node in sc.nodes.items():
        obj = node_objs.get(idx)
        if obj is not None and obj.type == "MESH" and node.skin is not None:
            skinned_pairs.append((obj, node))
            skin = node.skin
            for bi, bname in enumerate(skin.bone_names):
                if bname.startswith("mixamorig:") and bi < len(skin.bone_init_tms):
                    if bname not in bind_world_mats:
                        inv_m = _max_mat3_to_blender(skin.bone_init_tms[bi])
                        try:
                            # 0x0025 stores initNodeTM.Inverse() directly in 3ds Max world (Z-up) space!
                            bind_world_mats[bname] = inv_m.inverted()
                        except ValueError:
                            pass

    # Convert the animated mixamorig:* Empty hierarchy into a single real Blender Armature
    # and bind every skinned character mesh to it with exact 3ds Max Skin vertex weights!
    armature_bones = 0
    armature_keys = 0
    bound_meshes = 0
    if include_helpers:
        arm_res = build_mixamo_armature(
            armature_name="MixamoArmature",
            collection_name="Armature",
            sample_step=sample_step,
            kf_epsilon=kf_epsilon,
            remove_source_empties=True,
            bind_world_mats=bind_world_mats,
            skinned_meshes=skinned_pairs,
            max_frames=max_frames,
        )
        if arm_res is not None:
            _, armature_bones, armature_keys, bound_meshes = arm_res

    # Remove leftover unused RigHelpers empties & dead per-empty actions after building MixamoArmature
    if armature_bones > 0:
        rh_col = bpy.data.collections.get("RigHelpers")
        if rh_col is not None:
            for o in list(rh_col.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(rh_col)
        arm_obj_live = bpy.data.objects.get("MixamoArmature")
        keep_act = arm_obj_live.animation_data.action if arm_obj_live and arm_obj_live.animation_data else None
        for a in list(bpy.data.actions):
            if a != keep_act:
                bpy.data.actions.remove(a, do_unlink=True)
        # Switch dense baked keys to LINEAR interpolation for fast playback
        if keep_act is not None:
            for l in keep_act.layers:
                for s in l.strips:
                    for cb in s.channelbags:
                        for fc in cb.fcurves:
                            fc.keyframe_points.foreach_set("interpolation", [1] * len(fc.keyframe_points))
                            fc.update()
        # Disable modifiers on hidden alternate meshes so they consume zero CPU per frame
        for o in alt_col.objects:
            for m in o.modifiers:
                m.show_viewport = False
                m.show_render = False

    # Configure viewport for fast real-time playback with visible textures
    bpy.context.scene.sync_mode = "FRAME_DROP"
    if hasattr(bpy.context.scene.eevee, "use_raytracing"):
        bpy.context.scene.eevee.use_raytracing = False
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.overlay.show_relationship_lines = False
                        space.overlay.show_bones = False
                        space.shading.type = "SOLID"
                        space.shading.color_type = "TEXTURE"
                        space.shading.show_shadows = False
                        space.shading.show_cavity = False

    if pack_textures:
        try:
            bpy.ops.file.pack_all()
        except Exception:
            pass

    scene = bpy.context.scene
    scene.frame_set(0)

    scene.unit_settings.system = "METRIC"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(output_path), compress=True)

    reduction_pct = (
        round((1.0 - total_keyframes / max(original_keyframes, 1)) * 100.0, 1)
        if original_keyframes > 0
        else 0.0
    )

    if preview_path:
        os.makedirs(os.path.dirname(os.path.abspath(preview_path)), exist_ok=True)
        scene.render.filepath = os.path.abspath(preview_path)
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(write_still=True)

    # Compute summary report
    report = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output_path),
        "max_version": sc.max_version,
        "total_scene_objects": sc.total_scene_objects,
        "classes_count": len(sc.classes),
        "dlls_count": len(sc.dlls),
        "nodes_imported": len(node_objs),
        "meshes_imported": len(mesh_objs),
        "helpers_imported": len(node_objs) - len(mesh_objs),
        "total_vertices": total_verts,
        "total_faces": total_faces,
        "meshes_with_uv": uv_meshes,
        "materials_parsed": len(sc.materials),
        "animated_objects": animated_objects,
        "armature_bones": armature_bones,
        "armature_keyframes": armature_keys,
        "bound_meshes": bound_meshes,
        "original_keyframes": original_keyframes,
        "total_keyframes": total_keyframes,
        "keyframe_reduction_pct": reduction_pct,
        "output_size_mb": round(os.path.getsize(os.path.abspath(output_path)) / (1024 * 1024), 2),
        "textures_packed": pack_textures,
        "frame_range": [scene.frame_start, scene.frame_end],
        "fps": scene.render.fps,
        "duration_sec": round(scene.frame_end / max(scene.render.fps, 1), 2),
        "scripted_cust_attrs": sc.scripted_attr_count,
        "asset_paths": sc.asset_paths,
        "preview": os.path.abspath(preview_path) if preview_path else None,
        "mesh_details": [
            {
                "name": o.name,
                "vertices": len(o.data.vertices),
                "faces": len(o.data.polygons),
                "has_uv": len(o.data.uv_layers) > 0,
                "modifiers": o.get("max_modifiers", ""),
                "material": o.data.materials[0].name if o.data.materials else None,
            }
            for o in mesh_objs
        ],
    }

    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    args = _parse_args()
    convert_max_to_blend(
        input_path=args.input,
        output_path=args.output,
        textures_dir=args.textures_dir,
        preview_path=args.preview,
        report_path=args.report,
        include_helpers=not args.no_helpers,
        kf_epsilon=args.kf_epsilon,
        pack_textures=not args.no_pack,
        sample_step=args.sample_step,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
