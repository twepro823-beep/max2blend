"""Blender 5.x headless exporter for Autodesk Maya ASCII (``.ma``) scenes.

Converts parsed ``MayaScene`` (joints, meshes, UVs, skinClusters, baked
``animCurveT*`` keyframes, and materials) into an optimized, self-contained
``.blend`` file with a clean ``MixamoArmature`` (or ``MayaArmature``) rig.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import bpy  # type: ignore
import bmesh  # type: ignore
from mathutils import Euler, Matrix, Quaternion, Vector  # type: ignore

from max2blend.maya_parser import MayaMesh, MayaNode, MayaScene, parse_maya_ascii

_ATTR_MAP = {
    "tx": ("location", 0), "translateX": ("location", 0),
    "ty": ("location", 1), "translateY": ("location", 1),
    "tz": ("location", 2), "translateZ": ("location", 2),
    "rx": ("rotation_euler", 0), "rotateX": ("rotation_euler", 0),
    "ry": ("rotation_euler", 1), "rotateY": ("rotation_euler", 1),
    "rz": ("rotation_euler", 2), "rotateZ": ("rotation_euler", 2),
    "sx": ("scale", 0), "scaleX": ("scale", 0),
    "sy": ("scale", 1), "scaleY": ("scale", 1),
    "sz": ("scale", 2), "scaleZ": ("scale", 2),
}


def _decimate_flat(flat: List[float], eps: float) -> List[float]:
    n = len(flat) // 2
    if eps <= 0.0 or n <= 2:
        return flat
    out = [flat[0], flat[1]]
    pt, pv = flat[0], flat[1]
    for i in range(1, n - 1):
        ct, cv = flat[i * 2], flat[i * 2 + 1]
        nt, nv = flat[(i + 1) * 2], flat[(i + 1) * 2 + 1]
        dt = nt - pt
        if dt > 1e-6:
            ip = pv + ((ct - pt) / dt) * (nv - pv)
            if abs(cv - ip) <= eps:
                continue
        out.append(ct)
        out.append(cv)
        pt, pv = ct, cv
    out.append(flat[-2])
    out.append(flat[-1])
    return out


def _is_chain_visible(node_name: Optional[str], nodes: Dict[str, MayaNode]) -> bool:
    cur = node_name
    seen = set()
    while cur and cur not in seen:
        seen.add(cur)
        n = nodes.get(cur)
        if n is None:
            break
        if not n.visible:
            return False
        cur = n.parent
    return True


def _maya_mat4_to_blender(vals: Tuple[float, ...]) -> Matrix:
    """Convert Maya 16-float row-major matrix to Blender 4x4 column-major Matrix."""
    return Matrix((
        (vals[0], vals[4], vals[8], vals[12]),
        (vals[1], vals[5], vals[9], vals[13]),
        (vals[2], vals[6], vals[10], vals[14]),
        (vals[3], vals[7], vals[11], vals[15]),
    ))


def _find_texture_files(textures_dir: Optional[str]) -> Dict[str, str]:
    found: Dict[str, str] = {}
    if not textures_dir or not os.path.isdir(textures_dir):
        return found
    for entry in os.listdir(textures_dir):
        low = entry.lower()
        if low.endswith((".tga", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
            found[low] = os.path.join(textures_dir, entry)
    return found


def _build_material(mat_name: str, sc: MayaScene, tex_files: Dict[str, str]):
    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        return existing
    mat = bpy.data.materials.new(name=mat_name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    mm = sc.materials.get(mat_name)
    if mm is not None:
        bsdf.inputs["Base Color"].default_value = (*mm.color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55

    low = mat_name.lower()
    color_path = None
    normal_path = None
    rough_path = None

    if mm and mm.texture_path:
        base = os.path.basename(mm.texture_path.replace("\\", "/")).lower()
        color_path = tex_files.get(base)
    if color_path is None and ("head" in low or "obscura" in low):
        color_path = tex_files.get("obscura_head_color.tga")
        normal_path = tex_files.get("obscura_head_normal.tga")
        rough_path = tex_files.get("obscura_head_roughness.tga")

    def load_img(path: str, cs: str):
        img = bpy.data.images.get(os.path.basename(path))
        if img is None:
            img = bpy.data.images.load(path)
        try:
            img.colorspace_settings.name = cs
        except Exception:
            pass
        return img

    if color_path:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = load_img(color_path, "sRGB")
        nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
    if rough_path:
        rn = nt.nodes.new("ShaderNodeTexImage")
        rn.image = load_img(rough_path, "Non-Color")
        nt.links.new(rn.outputs["Color"], bsdf.inputs["Roughness"])
    if normal_path:
        ntn = nt.nodes.new("ShaderNodeTexImage")
        ntn.image = load_img(normal_path, "Non-Color")
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(ntn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_mesh_obj(display_name: str, mm: MayaMesh, col, yup_to_zup: Matrix):
    me = bpy.data.meshes.new(name=display_name)
    nv = len(mm.vertices)
    # Rotate Maya Y-up vertex coordinates into Blender Z-up
    verts = []
    for vx, vy, vz in mm.vertices:
        verts.append((vx, -vz, vy))

    valid_faces = []
    valid_uv_idx = []
    for fi, f in enumerate(mm.faces):
        if len(f) >= 3 and len(set(f)) == len(f) and all(0 <= vi < nv for vi in f):
            valid_faces.append(f)
            valid_uv_idx.append(fi)

    me.from_pydata(verts, [], valid_faces)
    me.update(calc_edges=True)

    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()

    if len(me.polygons) > 0:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))

    if mm.uv_coords and mm.uv_faces:
        uv_layer = me.uv_layers.new(name="map1")
        uv_data = uv_layer.data
        nuv = len(mm.uv_coords)
        for pi, poly in enumerate(me.polygons):
            src_fi = valid_uv_idx[pi]
            if src_fi >= len(mm.uv_faces):
                continue
            tf = mm.uv_faces[src_fi]
            if len(tf) != poly.loop_total:
                continue
            for li, uvi in enumerate(tf):
                if 0 <= uvi < nuv:
                    uv_data[poly.loop_start + li].uv = mm.uv_coords[uvi]
    me.update()
    obj = bpy.data.objects.new(display_name, me)
    col.objects.link(obj)
    return obj


def convert_maya_to_blend(
    input_path: str,
    output_path: str,
    textures_dir: Optional[str] = None,
    preview_path: Optional[str] = None,
    report_path: Optional[str] = None,
    kf_epsilon: float = 0.001,
    pack_textures: bool = True,
    include_facial_rig: bool = False,
    sample_step: int = 1,
    max_frames: int = 20000,
) -> Dict:
    # Pass 1: fast metadata + skin + anim pass (skip parsing 400+ hidden blendShape meshes)
    sc = parse_maya_ascii(input_path, parse_geometry=False, parse_anim=True, parse_skin=True)

    # Identify the REAL visible character meshes: those connected to a skinCluster & visible parent
    target_shapes = set()
    shape_to_geom: Dict[str, str] = {}
    for sk in sc.skin_clusters.values():
        tshape = sk.target_shape
        if not tshape:
            continue
        tm = sc.meshes.get(tshape)
        if tm is None:
            continue
        if not _is_chain_visible(tm.parent, sc.nodes):
            continue
        # Find the matching *ShapeOrig mesh holding the rest-pose vertices
        orig_name = tshape + "Orig"
        if orig_name in sc.meshes:
            target_shapes.add(orig_name)
            shape_to_geom[tshape] = orig_name
        else:
            target_shapes.add(tshape)
            shape_to_geom[tshape] = tshape

    # Pass 2: stream geometry ONLY for the real visible character meshes!
    sc_geom = parse_maya_ascii(
        input_path,
        parse_geometry=True,
        parse_anim=False,
        parse_skin=False,
        only_meshes=target_shapes,
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(round(sc.fps))
    char_col = bpy.data.collections.new("Character")
    scene.collection.children.link(char_col)
    bread_col = bpy.data.collections.new("Outfit_Bread")
    bread_col.hide_viewport = True; bread_col.hide_render = True
    scene.collection.children.link(bread_col)
    road_col = bpy.data.collections.new("Outfit_Road_Hidden")
    road_col.hide_viewport = True; road_col.hide_render = True
    scene.collection.children.link(road_col)
    alt_head_col = bpy.data.collections.new("Alternate_Heads")
    alt_head_col.hide_viewport = True; alt_head_col.hide_render = True
    scene.collection.children.link(alt_head_col)
    arm_col = bpy.data.collections.new("Armature")
    scene.collection.children.link(arm_col)
    tex_files = _find_texture_files(textures_dir)
    yup_to_zup = Matrix.Rotation(math.pi * 0.5, 4, "X")

    # Build meshes and organize distinct outfits into separate collections
    mesh_objs: Dict[str, object] = {}
    visible_mesh_objs: List = []
    total_verts = 0
    total_faces = 0
    for tshape, gname in sorted(shape_to_geom.items()):
        gm = sc_geom.meshes.get(gname)
        tm = sc.meshes.get(tshape)
        if gm is None or len(gm.vertices) == 0 or len(gm.faces) == 0:
            continue
        disp_name = tm.parent if (tm and tm.parent) else tshape
        low = disp_name.lower()
        if "pipelinefiletest_" in low:
            target_col = alt_head_col
        elif low.startswith("avatar_road_"):
            target_col = road_col
        elif low.startswith("avatar_bread_") and "hair" not in low:
            target_col = bread_col
        else:
            # Holiday Santa outfit (e0b0ff_*), hair, and ProjectObscura head/eyes/teeth/tongue
            target_col = char_col
        obj = _build_mesh_obj(disp_name, gm, target_col, yup_to_zup)
        # Material from target shape
        mat_name = (tm.material_name if tm else None) or f"{disp_name}_mat"
        obj.data.materials.append(_build_material(mat_name, sc, tex_files))
        mesh_objs[tshape] = obj
        if target_col is char_col:
            visible_mesh_objs.append(obj)
        total_verts += len(obj.data.vertices)
        total_faces += len(obj.data.polygons)

    # Free raw geometry pass immediately before baking animation!
    del sc_geom
    gc.collect()

    # Build real Armature from Mixamo body joints (+ optional facial rig joints via --facial-rig)
    joint_nodes = {n: j for n, j in sc.nodes.items() if j.node_type == "joint"}
    mix_joints = {n: j for n, j in joint_nodes.items() if n.startswith("mixamorig:")}
    if include_facial_rig:
        facial_joints = {
            n: j
            for n, j in joint_nodes.items()
            if not n.startswith("PipelineFileTest_")
            and (n.startswith("_panini_lnx_head") or n.startswith("avatar_"))
        }
        active_joints = {**mix_joints, **facial_joints} if mix_joints else joint_nodes
    else:
        active_joints = mix_joints if mix_joints else joint_nodes

    # Map anim curves onto target joints
    joint_curves: Dict[str, Dict[Tuple[str, int], List[float]]] = {}
    f_min = 0.0
    f_max = 1.0
    for ac in sc.anim_curves.values():
        if not ac.target_node or ac.target_node not in active_joints:
            continue
        mapping = _ATTR_MAP.get(ac.target_attr or "")
        if mapping is None or not ac.ktv:
            continue
        dp, ax = mapping
        ktv = list(ac.ktv)
        # Maya animCurveTA stores angles in degrees; Blender uses radians!
        if dp == "rotation_euler":
            for k in range(1, len(ktv), 2):
                ktv[k] = math.radians(ktv[k])
        joint_curves.setdefault(ac.target_node, {})[(dp, ax)] = ktv
        if ktv[-2] > f_max:
            f_max = ktv[-2]

    # Build temporary Maya DAG Empty hierarchy (include ancestor transform nodes like transform1!)
    tmp_col = bpy.data.collections.new("_TmpJoints")
    scene.collection.children.link(tmp_col)
    tmp_empties: Dict[str, object] = {}
    root_empty = bpy.data.objects.new("_MayaYupRoot", None)
    root_empty.rotation_euler = Euler((math.pi * 0.5, 0.0, 0.0), "XYZ")
    tmp_col.objects.link(root_empty)

    # Collect active joints AND any ancestor transform nodes needed for accurate world matrices
    eval_nodes: Dict[str, MayaNode] = dict(active_joints)
    queue = list(active_joints.keys())
    while queue:
        nm = queue.pop()
        nd = sc.nodes.get(nm)
        if nd and nd.parent and nd.parent not in eval_nodes and nd.parent in sc.nodes:
            eval_nodes[nd.parent] = sc.nodes[nd.parent]
            queue.append(nd.parent)

    for name, j in eval_nodes.items():
        e = bpy.data.objects.new(f"_tmp_{name}", None)
        loc = Vector(j.translate)
        # Maya joint rotation = jointOrient * rotate (XYZ Euler)
        jo = Euler([math.radians(a) for a in j.joint_orient_deg], "XYZ").to_matrix()
        rt = Euler([math.radians(a) for a in j.rotate_deg], "XYZ").to_matrix()
        rot_eul = (jo @ rt).to_euler("XYZ")
        # LiveConstraint .ma files save .t=(0,0,0) on point/parent-constrained joints,
        # wiping out their bind offset; fall back to local bind-pose translation (.bps)
        # when no location animCurve drives the joint so the face never collapses inward.
        cmap = joint_curves.get(name)
        has_loc_anim = bool(cmap and any(dp == "location" for dp, _ in cmap))
        if (
            j.bind_pose_matrix
            and j.parent
            and not has_loc_anim
            and loc.length < 1e-6
        ):
            pnode = sc.nodes.get(j.parent)
            if pnode and pnode.bind_pose_matrix:
                local_bps = (
                    _maya_mat4_to_blender(pnode.bind_pose_matrix).inverted()
                    @ _maya_mat4_to_blender(j.bind_pose_matrix)
                )
                loc = local_bps.to_translation()
        e.location = loc
        e.rotation_euler = rot_eul
        e.scale = Vector(j.scale)
        tmp_col.objects.link(e)
        tmp_empties[name] = e

    for name, j in eval_nodes.items():
        if j.parent and j.parent in tmp_empties:
            tmp_empties[name].parent = tmp_empties[j.parent]
        else:
            tmp_empties[name].parent = root_empty

    # Animate ALL eval nodes (both active joints AND ancestor transforms!) that have animCurves
    eval_curves: Dict[str, Dict[Tuple[str, int], List[float]]] = dict(joint_curves)
    for ac in sc.anim_curves.values():
        if ac.target_node and ac.target_node in eval_nodes and ac.target_node not in eval_curves:
            mapping = _ATTR_MAP.get(ac.target_attr or "")
            if mapping is not None and ac.ktv:
                dp, ax = mapping
                ktv = list(ac.ktv)
                if dp == "rotation_euler":
                    for k in range(1, len(ktv), 2):
                        ktv[k] = math.radians(ktv[k])
                eval_curves.setdefault(ac.target_node, {})[(dp, ax)] = ktv
                if ktv[-2] > f_max:
                    f_max = ktv[-2]

    # Pre-check if this Maya file has live constraints/follicles driving active joints
    from max2blend.maya_constraints import evaluate_follicle_positions, parse_maya_constraints, sample_ktv
    orient_src_curves: Dict[str, Dict[int, List[float]]] = {}
    live_rig = parse_maya_constraints(input_path, set(active_joints.keys()))
    if live_rig.active:
        print(
            f"[max2blend] LiveConstraint solver active: "
            f"{len(live_rig.constraints)} constraints, {len(live_rig.follicle_by_xform)} follicles."
        )
        for src_name in live_rig.extra_nodes_needed:
            for ac in sc.anim_curves.values():
                if ac.target_node == src_name and ac.ktv:
                    mp = _ATTR_MAP.get(ac.target_attr or "")
                    if mp and mp[0] == "rotation_euler":
                        orient_src_curves.setdefault(src_name, {})[mp[1]] = [
                            math.radians(v) if k % 2 == 1 else v for k, v in enumerate(ac.ktv)
                        ]
        if live_rig.max_frame > f_max:
            f_max = live_rig.max_frame

    # Release parsed animCurve dict immediately once copied to eval_curves
    sc.anim_curves.clear()
    gc.collect()

    for jname, cmap in eval_curves.items():
        j = eval_nodes[jname]
        e = tmp_empties[jname]
        jo_mat = Euler([math.radians(a) for a in j.joint_orient_deg], "XYZ").to_matrix()
        e.animation_data_create()
        act = bpy.data.actions.new(f"_tmp_{jname}")
        e.animation_data.action = act
        slot = act.slots.new(id_type="OBJECT", name=e.name)
        e.animation_data.action_slot = slot
        layer = act.layers.new("L")
        strip = layer.strips.new(type="KEYFRAME")
        cb = strip.channelbag(slot, ensure=True)
        for (dp, ax), ktv in cmap.items():
            # Apply jointOrient offset for rotation curves
            if dp == "rotation_euler" and abs(j.joint_orient_deg[ax]) > 1e-5:
                off = math.radians(j.joint_orient_deg[ax])
                ktv = list(ktv)
                for k in range(1, len(ktv), 2):
                    ktv[k] += off
            dec = _decimate_flat(ktv, kf_epsilon if dp == "location" else kf_epsilon * 0.5)
            nk = len(dec) // 2
            fc = cb.fcurves.new(data_path=dp, index=ax)
            fc.keyframe_points.add(nk)
            fc.keyframe_points.foreach_set("co", dec)
            fc.update()

    # Build clean Blender Armature in Maya T-pose bind pose
    scene.frame_start = int(round(f_min))
    scene.frame_end = max(1, int(round(f_max)))
    scene.frame_set(0)
    bpy.context.view_layer.update()

    ordered_names: List[str] = []
    rem = set(active_joints.keys())
    while rem:
        prog = False
        for name in sorted(list(rem)):
            p = active_joints[name].parent
            if p is None or p not in rem:
                ordered_names.append(name)
                rem.remove(name)
                prog = True
        if not prog:
            ordered_names.extend(sorted(rem))
            break

    children_map: Dict[str, List[str]] = {n: [] for n in active_joints}
    for name, j in active_joints.items():
        if j.parent in active_joints:
            children_map[j.parent].append(name)

    bind_world: Dict[str, Matrix] = {}
    for name in ordered_names:
        j = active_joints[name]
        # Every joint with a .bps matrix has its exact true T-pose world bind matrix!
        if j.bind_pose_matrix:
            bind_world[name] = yup_to_zup @ _maya_mat4_to_blender(j.bind_pose_matrix)
        elif j.parent in bind_world and j.parent in tmp_empties:
            # Propagate parent's true bind frame to joints missing .bps (e.g. Upper_Mouth_sk)
            # so attached meshes like teeth_top stay locked in exact alignment with the head!
            p_local = tmp_empties[j.parent].matrix_world.inverted() @ tmp_empties[name].matrix_world
            bind_world[name] = bind_world[j.parent] @ p_local
        else:
            bind_world[name] = tmp_empties[name].matrix_world.copy()

    arm_data = bpy.data.armatures.new("MayaArmature")
    arm_data.display_type = "STICK"
    arm_obj = bpy.data.objects.new("MayaArmature", arm_data)
    arm_obj.show_in_front = False
    arm_col.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = arm_data.edit_bones
    created = {}
    for name in ordered_names:
        eb = ebones.new(name)
        head = bind_world[name].translation.copy()
        kids = children_map.get(name, [])
        tail = None
        if kids:
            avg = sum((bind_world[k].translation for k in kids), Vector()) / len(kids)
            if (avg - head).length > 0.05:
                tail = avg
        if tail is None:
            p = active_joints[name].parent
            if p in bind_world and (head - bind_world[p].translation).length > 0.05:
                d = (head - bind_world[p].translation).normalized()
                tail = head + d * max(0.5, min(1.5, (head - bind_world[p].translation).length * 0.45))
            else:
                tail = head + Vector((0.0, 0.0, 1.5))
        eb.head = head
        eb.tail = tail
        created[name] = eb
    for name in ordered_names:
        p = active_joints[name].parent
        if p in created:
            created[name].parent = created[p]
            created[name].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    # Bake exact pose basis matrices across timeline
    rest_local = {n: arm_data.bones[n].matrix_local.copy() for n in ordered_names}
    rest_local_inv = {n: rest_local[n].inverted() for n in ordered_names}
    bind_inv = {}
    for n in ordered_names:
        try:
            bind_inv[n] = bind_world[n].inverted()
        except ValueError:
            pass

    # For joints whose Maya parent is a non-joint transform (like Head_sk under transform1),
    # find the closest ancestor joint so the Blender Armature hierarchy stays valid.
    eff_parent: Dict[str, Optional[str]] = {}
    for n in ordered_names:
        p = active_joints[n].parent
        eff_parent[n] = p if (p is not None and p in active_joints) else None

    loc_buf = {n: [[], [], []] for n in ordered_names}
    rot_buf = {n: [[], [], [], []] for n in ordered_names}
    scl_buf = {n: [[], [], []] for n in ordered_names}
    prev_q: Dict[str, Optional[object]] = {n: None for n in ordered_names}

    # Guard against huge/corrupt Maya frame ranges blowing up RAM
    f_span = max(0, scene.frame_end - scene.frame_start)
    if f_span > max_frames:
        sample_step = max(sample_step, (f_span // max_frames) + 1)
        print(f"[max2blend] WARNING: Large frame range ({scene.frame_start}..{scene.frame_end}). Using step={sample_step} to cap RAM.")
    eval_frames = list(range(scene.frame_start, scene.frame_end + 1, max(1, sample_step)))
    if not eval_frames:
        eval_frames = [scene.frame_start]
    elif eval_frames[-1] != scene.frame_end:
        eval_frames.append(scene.frame_end)

    # Build rest-pose lookup maps for live constraint/follicle evaluation
    yup_r3 = yup_to_zup.to_3x3()
    follicle_base_pos: Dict[str, Vector] = {}
    if live_rig.active and live_rig.base_verts:
        for xf, fl in live_rig.follicle_by_xform.items():
            if not fl.tri_verts:
                continue
            v0, v1, v2 = fl.tri_verts
            p0 = live_rig.base_verts.get(v0)
            p1 = live_rig.base_verts.get(v1)
            p2 = live_rig.base_verts.get(v2)
            if p0 and p1 and p2:
                w0, w1, w2 = fl.tri_bary
                follicle_base_pos[xf] = Vector((
                    w0 * p0[0] + w1 * p1[0] + w2 * p2[0],
                    w0 * p0[1] + w1 * p1[1] + w2 * p2[1],
                    w0 * p0[2] + w1 * p1[2] + w2 * p2[2],
                ))

    def _resolve_follicle(tgt: Optional[str]) -> Optional[str]:
        seen = set()
        cur = tgt
        while cur and cur not in seen:
            seen.add(cur)
            if cur in follicle_base_pos:
                return cur
            ups = live_rig.constraints_by_driven.get(cur)
            if ups and ups[0].target:
                cur = ups[0].target
            else:
                break
        return None

    joint_point_fl: Dict[str, str] = {}
    joint_aim_fl: Dict[str, str] = {}
    joint_orient_src: Dict[str, str] = {}
    if live_rig.active:
        for jn in ordered_names:
            for c in live_rig.constraints_by_driven.get(jn, []):
                if c.ctype == "pointConstraint":
                    fln = _resolve_follicle(c.target)
                    if fln:
                        joint_point_fl[jn] = fln
                elif c.ctype == "aimConstraint":
                    fln = _resolve_follicle(c.target)
                    if fln:
                        joint_aim_fl[jn] = fln
                elif c.ctype == "orientConstraint" and c.target in orient_src_curves:
                    joint_orient_src[jn] = c.target

    for fr in eval_frames:
        scene.frame_set(fr)
        ff = float(fr)
        wm = {n: tmp_empties[n].matrix_world.copy() for n in ordered_names}

        # Apply live Maya follicles + constraints (pointConstraint, aimConstraint, orientConstraint)
        # Key Maya semantics:
        #   * pointConstraint overrides WORLD position (rest_world + follicle_delta),
        #     so children of Jaw_01 (lower lip & mouth corners) are NOT double-moved!
        #   * aimConstraint computes vectors in the SAME Maya space (bind_pose_matrix[12:15])
        #     so eyelids and Jaw_01 never pick up a 20deg coordinate-frame skew.
        if live_rig.active and (joint_point_fl or joint_aim_fl or joint_orient_src):
            cur_fl = evaluate_follicle_positions(live_rig, ff) if (joint_point_fl or joint_aim_fl) else {}

            def _apply_delta_recursive(jn: str, d_mat: Matrix) -> None:
                wm[jn] = d_mat @ wm[jn]
                for ch in children_map.get(jn, ()):
                    _apply_delta_recursive(ch, d_mat)

            for jn in ordered_names:
                fln_pt = joint_point_fl.get(jn)
                if fln_pt:
                    fp = cur_fl.get(fln_pt)
                    bp = follicle_base_pos.get(fln_pt)
                    if fp is not None and bp is not None:
                        d_bl = yup_r3 @ (Vector(fp) - bp)
                        # World-space override relative to parent-unmodified pose
                        target_pos = tmp_empties[jn].matrix_world.translation + d_bl
                        _apply_delta_recursive(jn, Matrix.Translation(target_pos - wm[jn].translation))
                fln_aim = joint_aim_fl.get(jn)
                if fln_aim:
                    fp = cur_fl.get(fln_aim)
                    bp = follicle_base_pos.get(fln_aim)
                    if fp is not None and bp is not None:
                        j_node = active_joints[jn]
                        if j_node.bind_pose_matrix:
                            j_maya = Vector(j_node.bind_pose_matrix[12:15])
                        else:
                            j_maya = yup_r3.inverted() @ wm[jn].translation
                        v0 = bp - j_maya
                        v1 = Vector(fp) - j_maya
                        if v0.length > 1e-4 and v1.length > 1e-4:
                            q_maya = v0.normalized().rotation_difference(v1.normalized())
                            qd_bl = (yup_r3 @ q_maya.to_matrix() @ yup_r3.inverted()).to_4x4()
                            j_bl = wm[jn].translation.copy()
                            d_mat = Matrix.Translation(j_bl) @ qd_bl @ Matrix.Translation(-j_bl)
                            _apply_delta_recursive(jn, d_mat)
                src_name = joint_orient_src.get(jn)
                if src_name:
                    cmap_o = orient_src_curves.get(src_name, {})
                    rx0 = sample_ktv(cmap_o[0], 0.0) if 0 in cmap_o else 0.0
                    ry0 = sample_ktv(cmap_o[1], 0.0) if 1 in cmap_o else 0.0
                    rz0 = sample_ktv(cmap_o[2], 0.0) if 2 in cmap_o else 0.0
                    rx = sample_ktv(cmap_o[0], ff) if 0 in cmap_o else 0.0
                    ry = sample_ktv(cmap_o[1], ff) if 1 in cmap_o else 0.0
                    rz = sample_ktv(cmap_o[2], ff) if 2 in cmap_o else 0.0
                    q0 = Euler((rx0, ry0, rz0), "XYZ").to_quaternion()
                    qc = Euler((rx, ry, rz), "XYZ").to_quaternion()
                    qd_maya = qc @ q0.inverted()
                    qd_bl = (yup_r3 @ qd_maya.to_matrix() @ yup_r3.inverted()).to_4x4()
                    loc_p = wm[jn].translation.copy()
                    d_mat = Matrix.Translation(loc_p) @ qd_bl @ Matrix.Translation(-loc_p)
                    _apply_delta_recursive(jn, d_mat)

        tw = {n: (wm[n] @ bind_inv[n] @ rest_local[n] if n in bind_inv else wm[n]) for n in ordered_names}
        for n in ordered_names:
            p = eff_parent[n]
            if p is None or p not in tw:
                basis = rest_local_inv[n] @ tw[n]
            else:
                basis = rest_local_inv[n] @ rest_local[p] @ tw[p].inverted() @ tw[n]
            loc, quat, scl = basis.decompose()
            pq = prev_q[n]
            if pq is not None and pq.dot(quat) < 0.0:
                quat = -quat
            prev_q[n] = quat
            lb = loc_buf[n]
            lb[0].extend((ff, loc.x)); lb[1].extend((ff, loc.y)); lb[2].extend((ff, loc.z))
            rb = rot_buf[n]
            rb[0].extend((ff, quat.w)); rb[1].extend((ff, quat.x)); rb[2].extend((ff, quat.y)); rb[3].extend((ff, quat.z))
            sb = scl_buf[n]
            sb[0].extend((ff, scl.x)); sb[1].extend((ff, scl.y)); sb[2].extend((ff, scl.z))

    arm_obj.animation_data_create()
    act = bpy.data.actions.new("MayaArmature_Action")
    arm_obj.animation_data.action = act
    slot = act.slots.new(id_type="OBJECT", name=arm_obj.name)
    arm_obj.animation_data.action_slot = slot
    layer = act.layers.new("Base Layer")
    strip = layer.strips.new(type="KEYFRAME")
    cb = strip.channelbag(slot, ensure=True)

    total_keys = 0
    for n in ordered_names:
        arm_obj.pose.bones[n].rotation_mode = "QUATERNION"
        for i, flat in enumerate(loc_buf[n]):
            dec = _decimate_flat(flat, kf_epsilon)
            nk = len(dec) // 2
            fc = cb.fcurves.new(f'pose.bones["{n}"].location', index=i)
            fc.keyframe_points.add(nk); fc.keyframe_points.foreach_set("co", dec)
            fc.keyframe_points.foreach_set("interpolation", [1] * nk); fc.update()
            total_keys += nk
        for i, flat in enumerate(rot_buf[n]):
            dec = _decimate_flat(flat, kf_epsilon * 0.5)
            nk = len(dec) // 2
            fc = cb.fcurves.new(f'pose.bones["{n}"].rotation_quaternion', index=i)
            fc.keyframe_points.add(nk); fc.keyframe_points.foreach_set("co", dec)
            fc.keyframe_points.foreach_set("interpolation", [1] * nk); fc.update()
            total_keys += nk
        for i, flat in enumerate(scl_buf[n]):
            dec = _decimate_flat(flat, kf_epsilon * 0.5)
            nk = len(dec) // 2
            fc = cb.fcurves.new(f'pose.bones["{n}"].scale', index=i)
            fc.keyframe_points.add(nk); fc.keyframe_points.foreach_set("co", dec)
            fc.keyframe_points.foreach_set("interpolation", [1] * nk); fc.update()
            total_keys += nk
        del loc_buf[n]
        del rot_buf[n]
        del scl_buf[n]
    loc_buf.clear()
    rot_buf.clear()
    scl_buf.clear()
    gc.collect()

    # Bind meshes using exact Maya skinCluster weights
    bone_set = set(ordered_names)
    bound_meshes = 0
    for tshape, obj in mesh_objs.items():
        tm = sc.meshes.get(tshape)
        if tm is None or not tm.skin_cluster:
            continue
        sk = sc.skin_clusters.get(tm.skin_cluster)
        if sk is None:
            continue
        vg_cache = {}
        def get_vg(vgn):
            vg = vg_cache.get(vgn)
            if vg is None:
                vg = obj.vertex_groups.get(vgn) or obj.vertex_groups.new(name=vgn)
                vg_cache[vgn] = vg
            return vg
        nv = len(obj.data.vertices)
        has_sp = "mixamorig:Spine2" in bone_set
        has_nk = "mixamorig:Neck" in bone_set
        has_hd = "mixamorig:Head" in bone_set
        for vi, wts in sk.weights.items():
            if vi >= nv:
                continue
            acc: Dict[str, float] = {}
            for bi, wt in wts:
                bn = sk.bones.get(bi, "")
                if bn in bone_set:
                    acc[bn] = acc.get(bn, 0.0) + wt
                else:
                    low = bn.lower()
                    if "spine_end" in low and has_sp:
                        acc["mixamorig:Spine2"] = acc.get("mixamorig:Spine2", 0.0) + wt
                    elif "neck_01" in low and has_sp and has_nk:
                        acc["mixamorig:Spine2"] = acc.get("mixamorig:Spine2", 0.0) + wt * 0.70
                        acc["mixamorig:Neck"] = acc.get("mixamorig:Neck", 0.0) + wt * 0.30
                    elif "neck_02" in low and has_nk:
                        acc["mixamorig:Neck"] = acc.get("mixamorig:Neck", 0.0) + wt
                    elif "neck_03" in low and has_nk and has_hd:
                        acc["mixamorig:Neck"] = acc.get("mixamorig:Neck", 0.0) + wt * 0.45
                        acc["mixamorig:Head"] = acc.get("mixamorig:Head", 0.0) + wt * 0.55
                    elif "neck" in low and has_nk:
                        acc["mixamorig:Neck"] = acc.get("mixamorig:Neck", 0.0) + wt
                    elif has_hd:
                        acc["mixamorig:Head"] = acc.get("mixamorig:Head", 0.0) + wt
            tw = sum(acc.values())
            if tw > 1e-4:
                for bname, wt in acc.items():
                    get_vg(bname).add([vi], wt / tw, "REPLACE")
        if vg_cache:
            mod = obj.modifiers.new("Armature", "ARMATURE")
            mod.object = arm_obj
            mod.use_vertex_groups = True
            # Disable modifier on hidden alternate outfits so they consume zero CPU
            if obj not in visible_mesh_objs:
                mod.show_viewport = False
                mod.show_render = False
            bound_meshes += 1

    # Remove all temporary joint empties and their actions
    for o in list(tmp_col.objects):
        old_a = o.animation_data.action if o.animation_data else None
        bpy.data.objects.remove(o, do_unlink=True)
        if old_a and old_a.users == 0:
            bpy.data.actions.remove(old_a)
    bpy.data.collections.remove(tmp_col)

    # Use the scene's overall baked animation frame range (includes facial curves)
    if sc.max_frame > scene.frame_end:
        scene.frame_end = int(round(sc.max_frame))

    # Studio camera & 3-point lighting framed on the primary visible outfit
    studio_col = bpy.data.collections.new("Studio")
    scene.collection.children.link(studio_col)
    frame_targets = visible_mesh_objs if visible_mesh_objs else list(mesh_objs.values())
    corners = [o.matrix_world @ Vector(c) for o in frame_targets for c in o.bound_box]
    if corners:
        mn = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
        mx = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
        center = (mn + mx) * 0.5
        radius = max((mx - mn).length * 0.5, 1.0)
    else:
        center, radius = Vector((0, 0, 12)), 14.0

    cam_d = bpy.data.cameras.new("PreviewCamera")
    cam_d.lens = 50.0
    cam_o = bpy.data.objects.new("PreviewCamera", cam_d)
    studio_col.objects.link(cam_o)
    dist = radius * 3.0
    cam_o.location = center + Vector((dist * 0.28, -dist * 0.96, dist * 0.12))
    cam_o.rotation_euler = (center - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_o

    ps = max(radius * radius * 25.0, 50.0)
    for lname, off, mult in [
        ("KeyLight", (1.8, -1.8, 1.8), 1.6),
        ("FillLight", (-2.0, -1.4, 0.8), 0.7),
        ("RimLight", (0.0, 2.2, 1.6), 1.1),
    ]:
        ld = bpy.data.lights.new(lname, "AREA")
        ld.energy = ps * mult
        ld.size = radius * 1.5
        lo = bpy.data.objects.new(lname, ld)
        studio_col.objects.link(lo)
        lo.location = center + Vector((off[0] * radius, off[1] * radius, off[2] * radius))
        lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()

    world = bpy.data.worlds.new("StudioWorld")
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.06, 0.065, 0.075, 1.0)
        bg.inputs["Strength"].default_value = 0.8
    scene.world = world

    # Fast real-time viewport defaults
    scene.sync_mode = "FRAME_DROP"
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "SOLID"
                        space.shading.color_type = "TEXTURE"
                        space.shading.show_shadows = False
                        space.shading.show_cavity = False
                        space.overlay.show_bones = False
                        space.overlay.show_relationship_lines = False

    if pack_textures:
        try:
            bpy.ops.file.pack_all()
        except Exception:
            pass

    scene.unit_settings.system = "METRIC"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 720
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.frame_set(scene.frame_start)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(output_path), compress=True)

    if preview_path:
        os.makedirs(os.path.dirname(os.path.abspath(preview_path)), exist_ok=True)
        scene.render.filepath = os.path.abspath(preview_path)
        bpy.ops.render.render(write_still=True)

    report = {
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output_path),
        "output_size_mb": round(os.path.getsize(os.path.abspath(output_path)) / (1024 * 1024), 2),
        "maya_version": sc.maya_version,
        "fps": scene.render.fps,
        "frame_range": [scene.frame_start, scene.frame_end],
        "meshes_imported": len(mesh_objs),
        "visible_meshes": len(visible_mesh_objs),
        "bound_meshes": bound_meshes,
        "total_vertices": total_verts,
        "total_faces": total_faces,
        "armature_bones": len(ordered_names),
        "armature_keyframes": total_keys,
        "materials": len(sc.materials),
        "file_textures": sc.file_textures,
        "mesh_names": sorted(o.name for o in mesh_objs.values()),
    }
    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Convert Maya ASCII (.ma) to Blender .blend")
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--output", "-o", required=True)
    p.add_argument("--textures-dir", default=None)
    p.add_argument("--preview", default=None)
    p.add_argument("--report", default=None)
    p.add_argument("--kf-epsilon", type=float, default=0.001)
    p.add_argument("--no-pack", action="store_true")
    p.add_argument("--facial-rig", action="store_true", help="Experimental: include secondary facial joints")
    p.add_argument("--sample-step", type=int, default=1, help="Bake every Nth frame (2 = half RAM)")
    p.add_argument("--max-frames", type=int, default=20000, help="Auto-increase step above this frame count")
    a = p.parse_args(argv)
    convert_maya_to_blend(
        a.input,
        a.output,
        a.textures_dir,
        a.preview,
        a.report,
        a.kf_epsilon,
        not a.no_pack,
        a.facial_rig,
        a.sample_step,
        a.max_frames,
    )


if __name__ == "__main__":
    main()
