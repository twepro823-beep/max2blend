"""Convert animated ``mixamorig:*`` Empty hierarchy into a real Blender Armature.

Uses each animated Empty's world-space transform to build properly chained
EditBones (with octahedral display, clean parent links, and ``show_in_front``),
transfers all keyframes cleanly to ``pose.bones`` via world-space matrix math,
decimates redundant flat keyframes, and removes the temporary ``mixamorig:*``
Empty helpers.
"""

from __future__ import annotations

import gc
from typing import Dict, List, Optional, Tuple

import bpy  # type: ignore
from mathutils import Matrix, Vector  # type: ignore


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


def _max_mat3_to_blender(vals: Tuple[float, ...]) -> Matrix:
    """Convert 3ds Max 12-float row-major Matrix3 to Blender 4x4 Matrix."""
    return Matrix((
        (vals[0], vals[3], vals[6], vals[9]),
        (vals[1], vals[4], vals[7], vals[10]),
        (vals[2], vals[5], vals[8], vals[11]),
        (0.0, 0.0, 0.0, 1.0),
    ))


def build_mixamo_armature(
    armature_name: str = "MixamoArmature",
    collection_name: str = "Armature",
    sample_step: int = 1,
    kf_epsilon: float = 0.001,
    remove_source_empties: bool = True,
    bind_world_mats: Optional[Dict[str, Matrix]] = None,
    skinned_meshes: Optional[List[Tuple[object, object]]] = None,
    max_frames: int = 20000,
) -> Optional[Tuple[object, int, int, int]]:
    """Build a real Blender Armature from existing ``mixamorig:*`` objects.

    If ``bind_world_mats`` is provided (from 3ds Max ``Skin`` ``0x0025`` inverse
    initTMs), the EditBones are created in exact **T-pose bind pose** so skinned
    meshes deform cleanly without distortion.

    Returns ``(armature_object, bone_count, total_keyframes, bound_meshes)`` or ``None``.
    """
    scene = bpy.context.scene
    mix_objs: Dict[str, object] = {
        o.name: o for o in bpy.data.objects if o.name.startswith("mixamorig:")
    }
    if not mix_objs:
        return None

    # Create collection for the clean Armature
    col = bpy.data.collections.get(collection_name)
    if col is None:
        col = bpy.data.collections.new(collection_name)
        scene.collection.children.link(col)

    # Record parent-child links inside the Mixamo hierarchy
    children_map: Dict[str, List[str]] = {n: [] for n in mix_objs}
    parent_map: Dict[str, Optional[str]] = {}
    for name, obj in mix_objs.items():
        par = obj.parent
        if par is not None and par.name in mix_objs:
            parent_map[name] = par.name
            children_map[par.name].append(name)
        else:
            parent_map[name] = None

    # Order bones topologically (parents before children)
    ordered_names: List[str] = []
    remaining = set(mix_objs.keys())
    while remaining:
        progressed = False
        for name in sorted(list(remaining)):
            p = parent_map[name]
            if p is None or p not in remaining:
                ordered_names.append(name)
                remaining.remove(name)
                progressed = True
        if not progressed:
            ordered_names.extend(sorted(remaining))
            break

    # Evaluate rest pose at frame 0 (ensure empties are active in depsgraph)
    prev_hide = {}
    for name, obj in mix_objs.items():
        prev_hide[name] = obj.hide_get()
        obj.hide_set(False)
    scene.frame_set(scene.frame_start)
    bpy.context.view_layer.update()

    rest_pos: Dict[str, Vector] = {}
    for name in ordered_names:
        if bind_world_mats and name in bind_world_mats:
            rest_pos[name] = bind_world_mats[name].translation.copy()
        else:
            rest_pos[name] = mix_objs[name].matrix_world.translation.copy()

    # Build Armature data + EditBones (clean thin STICK display so fingers never block mesh)
    arm_data = bpy.data.armatures.new(armature_name)
    arm_data.display_type = "STICK"
    arm_obj = bpy.data.objects.new(armature_name, arm_data)
    arm_obj.show_in_front = False
    col.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = arm_data.edit_bones
    created: Dict[str, object] = {}

    for name in ordered_names:
        eb = ebones.new(name)
        head = rest_pos[name]
        kids = children_map.get(name, [])
        tail = None
        if kids:
            avg = sum((rest_pos[k] for k in kids), Vector()) / len(kids)
            if (avg - head).length > 0.05:
                tail = avg
        if tail is None:
            p = parent_map[name]
            if p is not None and (head - rest_pos[p]).length > 0.05:
                direction = (head - rest_pos[p]).normalized()
                tail = head + direction * max(0.5, min(1.5, (head - rest_pos[p]).length * 0.45))
            else:
                tail = head + Vector((0.0, 0.0, 1.5))
        eb.head = head
        eb.tail = tail
        created[name] = eb

    for name in ordered_names:
        p = parent_map[name]
        if p is not None and p in created:
            created[name].parent = created[p]
            created[name].use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")

    # Sample animation frames directly from the animated Mixamo empties into PoseBone basis
    # Using exact local matrix relative to rest bone matrix guarantees zero roll/axis error!
    # Guard against corrupt/outlier timestamps causing runaway RAM usage (e.g. 40+ GB)
    f_start = scene.frame_start
    f_end = scene.frame_end
    span = max(0, f_end - f_start)
    if span > max_frames:
        auto_step = max(sample_step, (span // max_frames) + 1)
        print(f"[max2blend] WARNING: Large frame range ({f_start}..{f_end}, {span} frames). Using step={auto_step} to cap RAM.")
        sample_step = auto_step
    frames = list(range(f_start, f_end + 1, max(1, sample_step)))
    if not frames:
        frames = [f_start]
    elif frames[-1] != f_end:
        frames.append(f_end)

    rest_local: Dict[str, Matrix] = {
        name: arm_data.bones[name].matrix_local.copy() for name in ordered_names
    }
    rest_local_inv: Dict[str, Matrix] = {
        name: rest_local[name].inverted() for name in ordered_names
    }
    # Precompute inverse of each bone's true 3ds Max bind-pose world matrix
    # so target_w = anim_world(t) @ bind_world^-1 @ rest_local gives exact
    # zero-distortion skinning regardless of Blender bone roll!
    bind_inv: Dict[str, Matrix] = {}
    if bind_world_mats:
        for name in ordered_names:
            if name in bind_world_mats:
                try:
                    bind_inv[name] = bind_world_mats[name].inverted()
                except ValueError:
                    pass

    # Pre-allocate per-bone per-channel flat arrays: [frame, value, ...]
    loc_buf: Dict[str, List[List[float]]] = {n: [[], [], []] for n in ordered_names}
    rot_buf: Dict[str, List[List[float]]] = {n: [[], [], [], []] for n in ordered_names}
    scl_buf: Dict[str, List[List[float]]] = {n: [[], [], []] for n in ordered_names}
    prev_quat: Dict[str, Optional[object]] = {n: None for n in ordered_names}

    # Compute each pose bone's basis matrix mathematically in ONE pass per frame!
    for fr in frames:
        scene.frame_set(fr)
        f_float = float(fr)
        w_mats = {n: mix_objs[n].matrix_world.copy() for n in ordered_names}
        target_w: Dict[str, Matrix] = {}
        for name in ordered_names:
            if name in bind_inv:
                target_w[name] = w_mats[name] @ bind_inv[name] @ rest_local[name]
            else:
                target_w[name] = w_mats[name]
        for name in ordered_names:
            p = parent_map[name]
            if p is None:
                basis = rest_local_inv[name] @ target_w[name]
            else:
                basis = rest_local_inv[name] @ rest_local[p] @ target_w[p].inverted() @ target_w[name]
            loc, quat, scl = basis.decompose()
            # Ensure quaternion continuity (avoid 180-deg flip between consecutive frames)
            pq = prev_quat[name]
            if pq is not None and pq.dot(quat) < 0.0:
                quat = -quat
            prev_quat[name] = quat

            lb = loc_buf[name]
            lb[0].append(f_float); lb[0].append(loc.x)
            lb[1].append(f_float); lb[1].append(loc.y)
            lb[2].append(f_float); lb[2].append(loc.z)

            rb = rot_buf[name]
            rb[0].append(f_float); rb[0].append(quat.w)
            rb[1].append(f_float); rb[1].append(quat.x)
            rb[2].append(f_float); rb[2].append(quat.y)
            rb[3].append(f_float); rb[3].append(quat.z)

            sb = scl_buf[name]
            sb[0].append(f_float); sb[0].append(scl.x)
            sb[1].append(f_float); sb[1].append(scl.y)
            sb[2].append(f_float); sb[2].append(scl.z)

    # Create ONE clean Blender 5.x Action for the entire Armature!
    arm_obj.animation_data_create()
    act = bpy.data.actions.new(name=f"{armature_name}_Action")
    arm_obj.animation_data.action = act
    slot = act.slots.new(id_type="OBJECT", name=arm_obj.name)
    arm_obj.animation_data.action_slot = slot
    layer = act.layers.new("Base Layer")
    strip = layer.strips.new(type="KEYFRAME")
    cb = strip.channelbag(slot, ensure=True)

    total_keys = 0
    for name in ordered_names:
        pb = arm_obj.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        for idx, flat in enumerate(loc_buf[name]):
            dec = _decimate_flat(flat, kf_epsilon)
            nk = len(dec) // 2
            fc = cb.fcurves.new(data_path=f'pose.bones["{name}"].location', index=idx)
            fc.keyframe_points.add(nk)
            fc.keyframe_points.foreach_set("co", dec)
            fc.update()
            total_keys += nk
        for idx, flat in enumerate(rot_buf[name]):
            dec = _decimate_flat(flat, kf_epsilon * 0.5)
            nk = len(dec) // 2
            fc = cb.fcurves.new(data_path=f'pose.bones["{name}"].rotation_quaternion', index=idx)
            fc.keyframe_points.add(nk)
            fc.keyframe_points.foreach_set("co", dec)
            fc.update()
            total_keys += nk
        for idx, flat in enumerate(scl_buf[name]):
            dec = _decimate_flat(flat, kf_epsilon * 0.5)
            nk = len(dec) // 2
            fc = cb.fcurves.new(data_path=f'pose.bones["{name}"].scale', index=idx)
            fc.keyframe_points.add(nk)
            fc.keyframe_points.foreach_set("co", dec)
            fc.update()
            total_keys += nk
        # Free this bone's buffers immediately so peak RAM stays minimal
        del loc_buf[name]
        del rot_buf[name]
        del scl_buf[name]
    loc_buf.clear()
    rot_buf.clear()
    scl_buf.clear()
    gc.collect()

    # Bind skinned meshes to MixamoArmature using exact 3ds Max Skin weights
    bound_meshes = 0
    bone_set = set(ordered_names)
    if skinned_meshes:
        for mesh_obj, max_node in skinned_meshes:
            skin = getattr(max_node, "skin", None)
            if skin is None or not skin.vertex_weights or not skin.bone_names:
                continue
            # Clear static parent so Armature modifier drives mesh cleanly in world space
            if mesh_obj.parent is not None:
                mw = mesh_obj.matrix_world.copy()
                mesh_obj.parent = None
                mesh_obj.matrix_world = mw

            # Check if this mesh uses Mixamo bones or the facial head rig
            uses_mixamo = any(bn in bone_set for bn in skin.bone_names)
            vg_cache: Dict[str, object] = {}

            def get_vg(vg_name: str):
                vg = vg_cache.get(vg_name)
                if vg is None:
                    vg = mesh_obj.vertex_groups.get(vg_name)
                    if vg is None:
                        vg = mesh_obj.vertex_groups.new(name=vg_name)
                    vg_cache[vg_name] = vg
                return vg

            nv = len(mesh_obj.data.vertices)
            if uses_mixamo:
                for vi, weights in enumerate(skin.vertex_weights):
                    if vi >= nv:
                        break
                    # Accumulate remapped weights and normalize so sum == 1.0
                    acc: Dict[str, float] = {}
                    for bid, wt in weights:
                        if 0 <= bid < len(skin.bone_names):
                            bname = skin.bone_names[bid]
                            if bname in bone_set:
                                acc[bname] = acc.get(bname, 0.0) + wt
                            else:
                                # Smooth anatomical blend from facial head-rig bones onto Mixamo spine/neck/head
                                low = bname.lower()
                                has_sp = "mixamorig:Spine2" in bone_set
                                has_nk = "mixamorig:Neck" in bone_set
                                has_hd = "mixamorig:Head" in bone_set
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
                                elif "head" in low and has_hd:
                                    acc["mixamorig:Head"] = acc.get("mixamorig:Head", 0.0) + wt
                                elif "neck" in low and has_nk:
                                    acc["mixamorig:Neck"] = acc.get("mixamorig:Neck", 0.0) + wt
                                elif "spine" in low and has_sp:
                                    acc["mixamorig:Spine2"] = acc.get("mixamorig:Spine2", 0.0) + wt
                    total_w = sum(acc.values())
                    if total_w > 1e-4:
                        for bname, wt in acc.items():
                            get_vg(bname).add([vi], wt / total_w, "REPLACE")
                    else:
                        fallback = "mixamorig:Neck" if "mixamorig:Neck" in bone_set else ordered_names[0]
                        get_vg(fallback).add([vi], 1.0, "REPLACE")
            else:
                # Attach facial head/eyes/hair/teeth/tongue using the exact same anatomical blend
                # so the neck skin and turtleneck collar deform together seamlessly!
                if "mixamorig:Head" in bone_set:
                    has_sp = "mixamorig:Spine2" in bone_set
                    has_nk = "mixamorig:Neck" in bone_set
                    for vi, weights in enumerate(skin.vertex_weights):
                        if vi >= nv:
                            break
                        acc = {}
                        for bid, wt in weights:
                            bn = skin.bone_names[bid] if 0 <= bid < len(skin.bone_names) else ""
                            low = bn.lower()
                            if "spine_end" in low and has_sp:
                                acc["mixamorig:Spine2"] = acc.get("mixamorig:Spine2", 0.0) + wt
                            elif "neck_01" in low and has_sp and has_nk:
                                acc["mixamorig:Spine2"] = acc.get("mixamorig:Spine2", 0.0) + wt * 0.70
                                acc["mixamorig:Neck"] = acc.get("mixamorig:Neck", 0.0) + wt * 0.30
                            elif "neck_02" in low and has_nk:
                                acc["mixamorig:Neck"] = acc.get("mixamorig:Neck", 0.0) + wt
                            elif "neck_03" in low and has_nk:
                                acc["mixamorig:Neck"] = acc.get("mixamorig:Neck", 0.0) + wt * 0.45
                                acc["mixamorig:Head"] = acc.get("mixamorig:Head", 0.0) + wt * 0.55
                            elif "neck" in low and has_nk:
                                acc["mixamorig:Neck"] = acc.get("mixamorig:Neck", 0.0) + wt
                            else:
                                acc["mixamorig:Head"] = acc.get("mixamorig:Head", 0.0) + wt
                        tw = sum(acc.values())
                        if tw > 1e-4:
                            for bname, wt in acc.items():
                                get_vg(bname).add([vi], wt / tw, "REPLACE")

            if vg_cache:
                mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
                mod.object = arm_obj
                mod.use_vertex_groups = True
                bound_meshes += 1

    # Remove temporary Mixamo Empty helpers (and their old per-empty actions)
    if remove_source_empties:
        for name, obj in mix_objs.items():
            old_act = obj.animation_data.action if obj.animation_data else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if old_act is not None and old_act.users == 0:
                bpy.data.actions.remove(old_act)
    else:
        for name, obj in mix_objs.items():
            obj.hide_set(prev_hide[name])

    scene.frame_set(f_start)
    bpy.context.view_layer.update()
    return arm_obj, len(ordered_names), total_keys, bound_meshes
