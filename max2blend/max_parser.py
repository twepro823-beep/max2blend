"""Binary parser for Autodesk 3ds Max (.max) OLE2 streams.

Binary architecture documented from public format research and verified against
real 3ds Max 22.00 (OLE2 v4) scenes:

* ``DllDirectory``: sequential chunks (``0x2039`` = UTF-16LE DLL name/desc)
* ``ClassDirectory3``: ``0x2040`` container entries holding ``0x2060``
  (``int32 dll_idx, uint32 class_id_a, uint32 class_id_b, uint32 super_id``)
  and ``0x2042`` (UTF-16LE class name).
* ``Scene``: root container ``0x2025`` whose sequential child chunks are the
  scene's reference-table objects indexed ``0..N-1``. Each child chunk ID is
  its 0-based index into ``ClassDirectory3`` (with ``0x2032`` representing a
  ``DerivedObject`` modifier stack wrapper).
* Chunk header: ``uint16 cid`` + ``uint32 size_and_flag`` (MSB = container
  flag; lower 31 bits = total chunk size including 6-byte header). If
  ``size_and_flag == 0``, an extended 64-bit size+flag follows (14-byte header).
* ``Editable Poly`` (``MNMesh``, container ``0x08fe``):
    - ``0x0100``: ``uint32 num_verts``, ``(uint32 flags, float x, y, z) * N``
    - ``0x010a``: ``uint32 num_edges``, ``(uint32 v1, v2, f1, f2?) * N`` (12B)
    - ``0x011a``: ``uint32 num_faces``, bit-masked ``MNFace`` records:
        ``uint32 deg``, ``uint32 verts[deg]``, ``uint16 mask``:
          - ``0x0001``: ``uint32 flags``
          - ``0x0002``: ``uint16``
          - ``0x0004``: ``uint32``
          - ``0x0008``: ``uint16 mat_id``
          - ``0x0010``: ``uint32 sm_group``
          - ``0x0020``: ``uint32 diags[2 * (deg - 3)]``
    - ``0x0128``: ``uint32 num_uv``, ``(float u, v, w) * N``
    - ``0x012b``: ``(uint32 deg, uint32 tv[deg]) * num_faces``
* ``Editable Mesh`` (``TriObject``, container ``0x08fe``):
    - ``0x0914``: ``uint32 num_verts``, ``(float x, y, z) * N``
    - ``0x0912``: ``uint32 num_faces``, ``(uint32 v0, v1, v2, smg, flags) * N``
    - ``0x2394``: ``uint32 num_uv``, ``(float u, v, w) * N``
    - ``0x2396``: ``uint32 num_tf``, ``(uint32 t0, t1, t2) * N``
* ``Node``:
    - ``0x2035``: leading ``uint32``, then ``(slot, obj_idx)`` pairs:
        slot 0 = transform controller, slot 1 = object/DerivedObject,
        slot 3 = material, slot 6 = parent node.
    - ``0x0962``: UTF-16LE node name
    - ``0x096a``: object offset position ``(float x, y, z)``
    - ``0x096b``: object offset rotation quaternion ``(float x, y, z, w)``
    - ``0x096c``: object offset scale ``(float sx, sy, sz, qx, qy, qz, qw)``
    - ``0x0974``: wireframe color (RGB bytes)
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

from .ole2 import OLE2File

DERIVED_OBJ_CID = 0x2032
MAX_TICKS_PER_SEC = 4800.0


def iter_chunks(
    buf: bytes, start: int = 0, end: Optional[int] = None
) -> Iterator[Tuple[int, bool, int, int, int]]:
    """Yield ``(chunk_id, is_container, data_start, data_end, payload_size)``."""
    if end is None:
        end = len(buf)
    p = start
    while p + 6 <= end:
        cid, raw_sz = struct.unpack_from("<HI", buf, p)
        if raw_sz == 0:
            if p + 14 > end:
                break
            raw_sz64 = struct.unpack_from("<Q", buf, p + 6)[0]
            is_c = bool(raw_sz64 & (1 << 63))
            tot = raw_sz64 & ((1 << 63) - 1)
            hdr = 14
        else:
            is_c = bool(raw_sz & 0x80000000)
            tot = raw_sz & 0x7FFFFFFF
            hdr = 6
        if tot < hdr or p + tot > end:
            break
        yield cid, is_c, p + hdr, p + tot, tot - hdr
        p += tot


def _read_u16_str(buf: bytes, start: int, end: int) -> str:
    return buf[start:end].decode("utf-16le", errors="replace").rstrip("\x00")


def _read_ref_dict(buf: bytes, start: int, end: int) -> Dict[int, int]:
    """Read Node-style ``0x2035`` ref list: leading uint32 + (slot, ref_idx) pairs."""
    n = (end - start) // 4
    if n < 3 or n % 2 != 1:
        return {}
    vals = struct.unpack_from(f"<{n}I", buf, start)
    return {vals[k]: vals[k + 1] for k in range(1, n - 1, 2)}


def _read_ref_list(buf: bytes, start: int, end: int) -> List[int]:
    """Read flat ``0x2034`` / ``0x2035`` uint32 ref index array."""
    n = (end - start) // 4
    if n <= 0:
        return []
    return list(struct.unpack_from(f"<{n}I", buf, start))


@dataclass
class MaxClassEntry:
    index: int
    name: str
    super_id: int
    class_id_a: int
    class_id_b: int
    dll_index: int


@dataclass
class MaxMesh:
    obj_index: int
    mesh_type: str  # "Editable Poly" or "Editable Mesh"
    vertices: List[Tuple[float, float, float]] = field(default_factory=list)
    faces: List[Tuple[int, ...]] = field(default_factory=list)
    smoothing_groups: List[int] = field(default_factory=list)
    material_ids: List[int] = field(default_factory=list)
    uv_coords: List[Tuple[float, float]] = field(default_factory=list)
    uv_faces: List[Tuple[int, ...]] = field(default_factory=list)
    parse_ok: bool = True
    notes: str = ""


@dataclass
class MaxMaterial:
    obj_index: int
    name: str = ""
    class_name: str = "Standard"
    diffuse_color: Tuple[float, float, float] = (0.7, 0.7, 0.7)
    bitmap_names: List[str] = field(default_factory=list)


@dataclass
class MaxTransform:
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    # Per-axis keyframes as flat lists: [time_ticks, value, time_ticks, value, ...]
    pos_keys: Tuple[List[float], List[float], List[float]] = field(
        default_factory=lambda: ([], [], [])
    )
    rot_keys: Tuple[List[float], List[float], List[float]] = field(
        default_factory=lambda: ([], [], [])
    )
    scale_keys: Tuple[List[float], List[float], List[float]] = field(
        default_factory=lambda: ([], [], [])
    )
    has_animation: bool = False
    max_time_ticks: int = 0
    keyframe_count: int = 0


@dataclass
class MaxSkinData:
    bone_names: List[str] = field(default_factory=list)
    bone_node_indices: List[int] = field(default_factory=list)
    bone_init_tms: List[Tuple[float, ...]] = field(default_factory=list)
    mesh_init_tm: Optional[Tuple[float, ...]] = None
    # Per-vertex list of (0-based bone_id, weight)
    vertex_weights: List[List[Tuple[int, float]]] = field(default_factory=list)


@dataclass
class MaxNode:
    obj_index: int
    name: str
    parent_index: Optional[int] = None
    object_index: Optional[int] = None
    base_object_index: Optional[int] = None
    base_class_name: str = ""
    modifiers: List[str] = field(default_factory=list)
    material_index: Optional[int] = None
    transform_index: Optional[int] = None
    offset_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    offset_rot_quat: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    offset_scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    wire_color: Tuple[float, float, float] = (0.6, 0.6, 0.6)
    transform: MaxTransform = field(default_factory=MaxTransform)
    skin: Optional[MaxSkinData] = None


@dataclass
class MaxScene:
    classes: List[MaxClassEntry] = field(default_factory=list)
    dlls: List[str] = field(default_factory=list)
    nodes: Dict[int, MaxNode] = field(default_factory=dict)
    meshes: Dict[int, MaxMesh] = field(default_factory=dict)
    materials: Dict[int, MaxMaterial] = field(default_factory=dict)
    asset_paths: List[str] = field(default_factory=list)
    max_version: str = ""
    scripted_attr_count: int = 0
    total_scene_objects: int = 0


@dataclass
class MaxFile:
    path: str
    file_size: int
    streams: List[str]
    scene: MaxScene


def _parse_classdir3(buf: bytes) -> List[MaxClassEntry]:
    classes: List[MaxClassEntry] = []
    for cid, is_c, ds, de, _ in iter_chunks(buf):
        if cid == 0x2040 and is_c:
            name = ""
            sid = a = b = 0
            didx = -1
            for scid, _, sds, sde, ssz in iter_chunks(buf, ds, de):
                if scid == 0x2060 and ssz >= 16:
                    didx, a, b, sid = struct.unpack_from("<iIII", buf, sds)
                elif scid == 0x2042:
                    name = _read_u16_str(buf, sds, sde)
            classes.append(
                MaxClassEntry(
                    index=len(classes),
                    name=name,
                    super_id=sid,
                    class_id_a=a,
                    class_id_b=b,
                    dll_index=didx,
                )
            )
    return classes


def _parse_dlldir(buf: bytes) -> List[str]:
    dlls: List[str] = []

    def walk(start: int, end: int) -> None:
        for cid, is_c, ds, de, _ in iter_chunks(buf, start, end):
            if cid == 0x2039 and not is_c:
                dlls.append(_read_u16_str(buf, ds, de))
            elif is_c:
                walk(ds, de)

    walk(0, len(buf))
    return dlls


def _parse_editable_poly(obj_idx: int, buf: bytes, ds: int, de: int) -> MaxMesh:
    mesh = MaxMesh(obj_index=obj_idx, mesh_type="Editable Poly")
    for cid, is_c, sds, sde, _ in iter_chunks(buf, ds, de):
        if cid != 0x08FE or not is_c:
            continue
        for ccid, _, cds, cde, csz in iter_chunks(buf, sds, sde):
            if ccid == 0x0100 and csz >= 4:
                nv = struct.unpack_from("<I", buf, cds)[0]
                pos = cds + 4
                verts: List[Tuple[float, float, float]] = []
                for _ in range(nv):
                    if pos + 16 > cde:
                        mesh.parse_ok = False
                        mesh.notes = "Truncated MNVert array"
                        break
                    _, x, y, z = struct.unpack_from("<Ifff", buf, pos)
                    verts.append((x, y, z))
                    pos += 16
                mesh.vertices = verts
            elif ccid == 0x011A and csz >= 4:
                nf = struct.unpack_from("<I", buf, cds)[0]
                pos = cds + 4
                faces: List[Tuple[int, ...]] = []
                smgs: List[int] = []
                mats: List[int] = []
                for fi in range(nf):
                    if pos + 4 > cde:
                        mesh.parse_ok = False
                        mesh.notes = f"Truncated MNFace at {fi}/{nf}"
                        break
                    deg = struct.unpack_from("<I", buf, pos)[0]
                    pos += 4
                    if deg < 3 or deg > 256 or pos + deg * 4 + 2 > cde:
                        mesh.parse_ok = False
                        mesh.notes = f"Invalid MNFace deg={deg} at {fi}/{nf}"
                        break
                    vidx = struct.unpack_from(f"<{deg}I", buf, pos)
                    pos += deg * 4
                    mask = struct.unpack_from("<H", buf, pos)[0]
                    pos += 2
                    smg = 0
                    mat_id = 0
                    if mask & 0x0001:
                        pos += 4  # flags
                    if mask & 0x0002:
                        pos += 2
                    if mask & 0x0004:
                        pos += 4
                    if mask & 0x0008:
                        mat_id = struct.unpack_from("<H", buf, pos)[0]
                        pos += 2
                    if mask & 0x0010:
                        smg = struct.unpack_from("<I", buf, pos)[0]
                        pos += 4
                    if mask & 0x0020:
                        pos += max(0, deg - 3) * 8  # diagonal pairs
                    faces.append(vidx)
                    smgs.append(smg)
                    mats.append(mat_id)
                mesh.faces = faces
                mesh.smoothing_groups = smgs
                mesh.material_ids = mats
            elif ccid == 0x0128 and csz >= 4:
                # Only capture first UV channel (map channel 1)
                if not mesh.uv_coords:
                    ntv = struct.unpack_from("<I", buf, cds)[0]
                    pos = cds + 4
                    uvs: List[Tuple[float, float]] = []
                    for _ in range(ntv):
                        if pos + 12 > cde:
                            break
                        u, v, _ = struct.unpack_from("<fff", buf, pos)
                        uvs.append((u, v))
                        pos += 12
                    mesh.uv_coords = uvs
            elif ccid == 0x012B and not mesh.uv_faces:
                pos = cds
                uv_faces: List[Tuple[int, ...]] = []
                while pos + 4 <= cde:
                    deg = struct.unpack_from("<I", buf, pos)[0]
                    pos += 4
                    if deg < 3 or deg > 256 or pos + deg * 4 > cde:
                        break
                    uv_faces.append(struct.unpack_from(f"<{deg}I", buf, pos))
                    pos += deg * 4
                mesh.uv_faces = uv_faces
    return mesh


def _parse_editable_mesh(obj_idx: int, buf: bytes, ds: int, de: int) -> MaxMesh:
    mesh = MaxMesh(obj_index=obj_idx, mesh_type="Editable Mesh")
    for cid, is_c, sds, sde, _ in iter_chunks(buf, ds, de):
        if cid != 0x08FE or not is_c:
            continue
        for ccid, _, cds, cde, csz in iter_chunks(buf, sds, sde):
            if ccid == 0x0914 and csz >= 4:
                nv = struct.unpack_from("<I", buf, cds)[0]
                pos = cds + 4
                verts: List[Tuple[float, float, float]] = []
                for _ in range(nv):
                    if pos + 12 > cde:
                        mesh.parse_ok = False
                        break
                    verts.append(struct.unpack_from("<fff", buf, pos))
                    pos += 12
                mesh.vertices = verts
            elif ccid == 0x0912 and csz >= 4:
                nf = struct.unpack_from("<I", buf, cds)[0]
                pos = cds + 4
                faces: List[Tuple[int, ...]] = []
                smgs: List[int] = []
                mats: List[int] = []
                for _ in range(nf):
                    if pos + 20 > cde:
                        mesh.parse_ok = False
                        break
                    v0, v1, v2, smg, flags = struct.unpack_from("<IIIII", buf, pos)
                    faces.append((v0, v1, v2))
                    smgs.append(smg)
                    # High 16 bits of flags contain material ID in TriObject faces
                    mats.append((flags >> 16) & 0xFFFF)
                    pos += 20
                mesh.faces = faces
                mesh.smoothing_groups = smgs
                mesh.material_ids = mats
            elif ccid == 0x2394 and csz >= 4 and not mesh.uv_coords:
                ntv = struct.unpack_from("<I", buf, cds)[0]
                pos = cds + 4
                uvs: List[Tuple[float, float]] = []
                for _ in range(ntv):
                    if pos + 12 > cde:
                        break
                    u, v, _ = struct.unpack_from("<fff", buf, pos)
                    uvs.append((u, v))
                    pos += 12
                mesh.uv_coords = uvs
            elif ccid == 0x2396 and csz >= 4 and not mesh.uv_faces:
                ntf = struct.unpack_from("<I", buf, cds)[0]
                pos = cds + 4
                uv_faces: List[Tuple[int, ...]] = []
                for _ in range(ntf):
                    if pos + 12 > cde:
                        break
                    uv_faces.append(struct.unpack_from("<III", buf, pos))
                    pos += 12
                mesh.uv_faces = uv_faces
    return mesh


def _decimate_inline(flat: List[float], eps: float = 0.0005) -> List[float]:
    """Immediately drop redundant flat/collinear keyframes to keep RAM tiny."""
    n = len(flat) // 2
    if eps <= 0.0 or n <= 2:
        return flat
    out = [flat[0], flat[1]]
    pt, pv = flat[0], flat[1]
    for i in range(1, n - 1):
        ct = flat[i * 2]
        cv = flat[i * 2 + 1]
        nt = flat[(i + 1) * 2]
        nv = flat[(i + 1) * 2 + 1]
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


def _parse_bezier_float(
    buf: bytes, ds: int, de: int, load_keys: bool = True, kf_epsilon: float = 0.0005
) -> Tuple[float, bool, int, List[float]]:
    """Parse a 3ds Max ``Bezier Float`` controller.

    Returns ``(static_value, has_animation, max_time_ticks, flat_kf_pairs)``
    where ``flat_kf_pairs`` is ``[t0_ticks, v0, t1_ticks, v1, ...]`` decoded
    from 28-byte ``IBezFloatKey`` records inside chunk ``0x7127`` / ``0x2525``.
    """
    val = 0.0
    has_anim = False
    max_ticks = 0
    kf_pairs: List[float] = []
    for cid, is_c, sds, sde, _ in iter_chunks(buf, ds, de):
        if cid == 0x7127 and is_c:
            for ccid, cis_c, cds, cde, csz in iter_chunks(buf, sds, sde):
                if ccid == 0x2501 and not cis_c and csz == 4:
                    val = struct.unpack_from("<f", buf, cds)[0]
                elif ccid == 0x3003 and not cis_c and csz == 8:
                    _, t_end = struct.unpack_from("<ii", buf, cds)
                    if t_end > 0:
                        max_ticks = max(max_ticks, t_end)
                elif ccid == 0x2532 and cis_c:
                    has_anim = True
                elif ccid == 0x2525 and not cis_c and csz >= 28:
                    has_anim = True
                    nkeys = csz // 28
                    if load_keys:
                        kf_pairs = [0.0] * (nkeys * 2)
                        pos = cds
                        for k in range(nkeys):
                            t_ticks, _, v = struct.unpack_from("<iIf", buf, pos)
                            kf_pairs[k * 2] = float(t_ticks)
                            kf_pairs[k * 2 + 1] = v
                            if t_ticks > max_ticks:
                                max_ticks = t_ticks
                            pos += 28
                        if nkeys > 0:
                            val = kf_pairs[1]
                        if kf_epsilon > 0.0 and nkeys > 2:
                            kf_pairs = _decimate_inline(kf_pairs, kf_epsilon)
                    else:
                        t_last = struct.unpack_from("<i", buf, cds + (nkeys - 1) * 28)[0]
                        if t_last > max_ticks:
                            max_ticks = t_last
    return val, has_anim, max_ticks, kf_pairs


def _parse_xyz_controller(
    objs: List[Tuple[int, bool, int, int, int]],
    classes: List[MaxClassEntry],
    buf: bytes,
    ctrl_idx: int,
    default: Tuple[float, float, float],
    load_keys: bool = True,
) -> Tuple[Tuple[float, float, float], bool, int, Tuple[List[float], List[float], List[float]]]:
    empty_keys: Tuple[List[float], List[float], List[float]] = ([], [], [])
    if ctrl_idx is None or ctrl_idx >= len(objs):
        return default, False, 0, empty_keys
    cid, _, ds, de, _ = objs[ctrl_idx]
    cname = classes[cid].name if cid < len(classes) else ""
    if cname not in ("Position XYZ", "Euler XYZ", "ScaleXYZ"):
        return default, False, 0, empty_keys
    refs: List[int] = []
    for scid, _, sds, sde, _ in iter_chunks(buf, ds, de):
        if scid == 0x2034:
            refs = _read_ref_list(buf, sds, sde)
            break
    if len(refs) < 3:
        return default, False, 0, empty_keys
    vals = list(default)
    axis_keys: List[List[float]] = [[], [], []]
    anim = False
    max_t = 0
    for axis in range(3):
        ri = refs[axis]
        if ri < len(objs):
            rcid, _, rds, rde, _ = objs[ri]
            if rcid < len(classes) and classes[rcid].name == "Bezier Float":
                v, a, t, kfs = _parse_bezier_float(buf, rds, rde, load_keys=load_keys)
                vals[axis] = v
                axis_keys[axis] = kfs
                anim = anim or a
                max_t = max(max_t, t)
    return (vals[0], vals[1], vals[2]), anim, max_t, (axis_keys[0], axis_keys[1], axis_keys[2])


def _parse_prs_transform(
    objs: List[Tuple[int, bool, int, int, int]],
    classes: List[MaxClassEntry],
    buf: bytes,
    prs_idx: Optional[int],
    load_keys: bool = True,
) -> MaxTransform:
    tr = MaxTransform()
    if prs_idx is None or prs_idx >= len(objs):
        return tr
    cid, _, ds, de, _ = objs[prs_idx]
    if cid >= len(classes) or classes[cid].name != "Position/Rotation/Scale":
        return tr
    refs: List[int] = []
    for scid, _, sds, sde, _ in iter_chunks(buf, ds, de):
        if scid == 0x2034:
            refs = _read_ref_list(buf, sds, sde)
            break
    if len(refs) >= 1:
        p, a, t, kfs = _parse_xyz_controller(objs, classes, buf, refs[0], (0.0, 0.0, 0.0), load_keys)
        tr.position = p
        tr.pos_keys = kfs
        tr.has_animation = tr.has_animation or a
        tr.max_time_ticks = max(tr.max_time_ticks, t)
        tr.keyframe_count += sum(len(x) // 2 for x in kfs)
    if len(refs) >= 2:
        r, a, t, kfs = _parse_xyz_controller(objs, classes, buf, refs[1], (0.0, 0.0, 0.0), load_keys)
        tr.rotation_euler = r
        tr.rot_keys = kfs
        tr.has_animation = tr.has_animation or a
        tr.max_time_ticks = max(tr.max_time_ticks, t)
        tr.keyframe_count += sum(len(x) // 2 for x in kfs)
    if len(refs) >= 3:
        s, a, t, kfs = _parse_xyz_controller(objs, classes, buf, refs[2], (1.0, 1.0, 1.0), load_keys)
        tr.scale = s
        tr.scale_keys = kfs
        tr.has_animation = tr.has_animation or a
        tr.max_time_ticks = max(tr.max_time_ticks, t)
        tr.keyframe_count += sum(len(x) // 2 for x in kfs)
    return tr


def _parse_standard_material(
    obj_idx: int,
    buf: bytes,
    ds: int,
    de: int,
    objs: List[Tuple[int, bool, int, int, int]],
    classes: List[MaxClassEntry],
) -> MaxMaterial:
    mat = MaxMaterial(obj_index=obj_idx)
    refs: List[int] = []
    for cid, is_c, sds, sde, _ in iter_chunks(buf, ds, de):
        if cid == 0x2034:
            refs = _read_ref_list(buf, sds, sde)
        elif cid == 0x4000 and is_c:
            for ccid, cis_c, cds, cde, _ in iter_chunks(buf, sds, sde):
                if ccid == 0x4001 and not cis_c:
                    mat.name = _read_u16_str(buf, cds, cde)
    # Try resolving any Bitmap maps linked through Texmaps
    for ri in refs:
        if ri >= len(objs):
            continue
        rcid, _, rds, rde, _ = objs[ri]
        rcname = classes[rcid].name if rcid < len(classes) else ""
        if rcname == "Texmaps":
            for scid, _, sds, sde, _ in iter_chunks(buf, rds, rde):
                if scid in (0x2034, 0x2035):
                    for sub_ri in _read_ref_list(buf, sds, sde):
                        if sub_ri < len(objs):
                            bcid, _, bds, bde, _ = objs[sub_ri]
                            if bcid < len(classes) and classes[bcid].name == "Bitmap":
                                for bc, is_c, bs, be, _ in iter_chunks(buf, bds, bde):
                                    if bc == 0x4000 and is_c:
                                        for fc, fis_c, fs, fe, _ in iter_chunks(buf, bs, be):
                                            if fc == 0x4001 and not fis_c:
                                                mat.bitmap_names.append(_read_u16_str(buf, fs, fe))
    return mat


def _parse_skin_data(
    do_idx: Optional[int],
    objs: List[Tuple[int, bool, int, int, int]],
    classes: List[MaxClassEntry],
    buf: bytes,
) -> Optional[MaxSkinData]:
    """Parse 3ds Max ``Skin`` (``bonesdef.dlm``) bone list, initTMs, and vertex weights."""
    if do_idx is None or do_idx >= len(objs):
        return None
    cid, _, ds, de, _ = objs[do_idx]
    if cid != DERIVED_OBJ_CID:
        return None
    do_refs: List[int] = []
    mesh_init_tm: Optional[Tuple[float, ...]] = None
    nv = 0
    w_range: Optional[Tuple[int, int]] = None
    for scid, is_c, sds, sde, _ in iter_chunks(buf, ds, de):
        if scid == 0x2034:
            do_refs = _read_ref_list(buf, sds, sde)
        elif scid == 0x2500 and is_c:
            for ccid, cis_c, cds, cde, _ in iter_chunks(buf, sds, sde):
                if ccid == 0x2512 and cis_c:
                    for dcid, dis_c, dds, dde, dsz in iter_chunks(buf, cds, cde):
                        if dcid == 0x0010 and dis_c:
                            for ecid, _, eds, ede, esz in iter_chunks(buf, dds, dde):
                                if esz == 48:
                                    mesh_init_tm = struct.unpack_from("<12f", buf, eds)
                        elif dcid == 0x0040 and dsz == 4:
                            nv = struct.unpack_from("<I", buf, dds)[0]
                        elif dcid == 0x0490:
                            w_range = (dds, dde)
    if not do_refs or nv == 0 or w_range is None:
        return None

    # Find Skin modifier ref in DerivedObject
    skin_idx = None
    for r in do_refs[:-1]:
        if r < len(objs) and objs[r][0] < len(classes) and classes[objs[r][0]].name == "Skin":
            skin_idx = r
            break
    if skin_idx is None:
        return None

    _, _, s_ds, s_de, _ = objs[skin_idx]
    bone_node_indices: List[int] = []
    bone_names: List[str] = []
    bone_init_tms: List[Tuple[float, ...]] = []
    for scid, is_c, sds, sde, _ in iter_chunks(buf, s_ds, s_de):
        if scid == 0x2034:
            srefs = _read_ref_list(buf, sds, sde)
            for r in srefs:
                if r < len(objs) and objs[r][0] < len(classes) and classes[objs[r][0]].name == "Node":
                    bname = ""
                    for nc, _, nds, nde, _ in iter_chunks(buf, objs[r][2], objs[r][3]):
                        if nc == 0x0962:
                            bname = _read_u16_str(buf, nds, nde)
                            break
                    bone_node_indices.append(r)
                    bone_names.append(bname)
        elif scid == 0x0025 and is_c:
            for ccid, _, cds, cde, csz in iter_chunks(buf, sds, sde):
                if csz == 48:
                    bone_init_tms.append(struct.unpack_from("<12f", buf, cds))

    # Parse exact 0x0490 per-vertex weights:
    # u32 num_bones, u32 vertex_flags, then num_bones * (u32 bone_id, f32 weight, 36B pad)
    p, end = w_range
    v_weights: List[List[Tuple[int, float]]] = []
    for _ in range(nv):
        if p + 8 > end:
            break
        nb, _ = struct.unpack_from("<II", buf, p)
        p += 8
        entries: List[Tuple[int, float]] = []
        for _ in range(nb):
            if p + 44 > end:
                break
            bid, wt = struct.unpack_from("<If", buf, p)
            p += 44
            if wt > 1e-6:
                entries.append((bid, wt))
        v_weights.append(entries)

    return MaxSkinData(
        bone_names=bone_names,
        bone_node_indices=bone_node_indices,
        bone_init_tms=bone_init_tms,
        mesh_init_tm=mesh_init_tm,
        vertex_weights=v_weights,
    )


def _unwrap_derived_object(
    obj_idx: Optional[int],
    objs: List[Tuple[int, bool, int, int, int]],
    classes: List[MaxClassEntry],
    buf: bytes,
) -> Tuple[Optional[int], str, List[str]]:
    """Follow ``0x2032`` DerivedObject modifier wrappers to the base geometry."""
    if obj_idx is None or obj_idx >= len(objs):
        return None, "", []
    modifiers: List[str] = []
    cur = obj_idx
    seen = set()
    while cur < len(objs) and cur not in seen:
        seen.add(cur)
        cid, _, ds, de, _ = objs[cur]
        if cid != DERIVED_OBJ_CID:
            cname = classes[cid].name if cid < len(classes) else f"0x{cid:04x}"
            return cur, cname, modifiers
        base_refs: List[int] = []
        for scid, _, sds, sde, _ in iter_chunks(buf, ds, de):
            if scid == 0x2034:
                base_refs = _read_ref_list(buf, sds, sde)
                break
        if not base_refs:
            break
        # Modifier entries precede the base geometry entry
        for r in base_refs[:-1]:
            if r < len(objs):
                mcid = objs[r][0]
                if mcid < len(classes):
                    modifiers.append(classes[mcid].name)
        cur = base_refs[-1]
    return cur, "", modifiers


def parse_max_file(path: str) -> MaxFile:
    """Parse an Autodesk 3ds Max ``.max`` file into structured Python objects."""
    ole = OLE2File(path)
    streams = ole.list_streams()
    scene_model = MaxScene()

    if ole.has_stream("ClassDirectory3"):
        scene_model.classes = _parse_classdir3(ole.read_stream("ClassDirectory3"))
    if ole.has_stream("DllDirectory"):
        scene_model.dlls = _parse_dlldir(ole.read_stream("DllDirectory"))
    if ole.has_stream("FileAssetMetaData3"):
        raw = ole.read_stream("FileAssetMetaData3")
        hits = re.findall(rb"(?:[\x20-\x7e]\x00){4,}", raw)
        paths = [h.decode("utf-16le") for h in hits]
        scene_model.asset_paths = sorted(
            set(p for p in paths if "\\" in p or "/" in p or "." in p)
        )
    if ole.has_stream("\x05DocumentSummaryInformation"):
        raw = ole.read_stream("\x05DocumentSummaryInformation")
        m = re.search(rb"3ds Max Version:\s*([0-9.]+)", raw)
        if m:
            scene_model.max_version = m.group(1).decode("ascii", "replace")
    if ole.has_stream("ScriptedCustAttribDefs"):
        raw = ole.read_stream("ScriptedCustAttribDefs")
        scene_model.scripted_attr_count = len(
            set(re.findall(rb"(?:[\x20-\x7e]\x00){10,}", raw))
        )

    if ole.has_stream("Scene"):
        buf = ole.read_stream("Scene")
        root = next(iter_chunks(buf), None)
        if root is not None:
            _, _, rds, rde, _ = root
            objs = list(iter_chunks(buf, rds, rde))
            scene_model.total_scene_objects = len(objs)
            classes = scene_model.classes

            # 1. Parse geometry objects (Editable Poly & Editable Mesh)
            for idx, (cid, _, ds, de, _) in enumerate(objs):
                if cid >= len(classes):
                    continue
                cname = classes[cid].name
                if cname == "Editable Poly":
                    scene_model.meshes[idx] = _parse_editable_poly(idx, buf, ds, de)
                elif cname == "Editable Mesh":
                    scene_model.meshes[idx] = _parse_editable_mesh(idx, buf, ds, de)
                elif cname == "Standard":
                    scene_model.materials[idx] = _parse_standard_material(
                        idx, buf, ds, de, objs, classes
                    )

            # 2. Parse Nodes
            for idx, (cid, _, ds, de, _) in enumerate(objs):
                if cid >= len(classes) or classes[cid].name != "Node":
                    continue
                name = f"Node_{idx}"
                refs: Dict[int, int] = {}
                parent_idx: Optional[int] = None
                off_pos = (0.0, 0.0, 0.0)
                off_rot = (0.0, 0.0, 0.0, 1.0)
                off_scl = (1.0, 1.0, 1.0)
                wire_rgb = (0.6, 0.6, 0.6)
                for scid, _, sds, sde, ssz in iter_chunks(buf, ds, de):
                    if scid == 0x0962:
                        name = _read_u16_str(buf, sds, sde)
                    elif scid == 0x2035:
                        refs = _read_ref_dict(buf, sds, sde)
                    elif scid == 0x0960 and ssz >= 4:
                        parent_idx = struct.unpack_from("<I", buf, sds)[0]
                    elif scid == 0x096A and ssz >= 12:
                        off_pos = struct.unpack_from("<fff", buf, sds)
                    elif scid == 0x096B and ssz >= 16:
                        off_rot = struct.unpack_from("<ffff", buf, sds)
                    elif scid == 0x096C and ssz >= 12:
                        off_scl = struct.unpack_from("<fff", buf, sds)
                    elif scid == 0x0974 and ssz >= 3:
                        r, g, b = struct.unpack_from("<BBB", buf, sds)
                        wire_rgb = (r / 255.0, g / 255.0, b / 255.0)

                base_idx, base_cname, mods = _unwrap_derived_object(
                    refs.get(1), objs, classes, buf
                )
                tr = _parse_prs_transform(objs, classes, buf, refs.get(0))
                skin_data = _parse_skin_data(refs.get(1), objs, classes, buf) if "Skin" in mods else None

                scene_model.nodes[idx] = MaxNode(
                    obj_index=idx,
                    name=name,
                    parent_index=parent_idx,
                    object_index=refs.get(1),
                    base_object_index=base_idx,
                    base_class_name=base_cname,
                    modifiers=mods,
                    material_index=refs.get(3),
                    transform_index=refs.get(0),
                    offset_pos=off_pos,
                    offset_rot_quat=off_rot,
                    offset_scale=off_scl,
                    wire_color=wire_rgb,
                    transform=tr,
                    skin=skin_data,
                )

    ole.close()
    return MaxFile(
        path=path,
        file_size=os.path.getsize(path),
        streams=streams,
        scene=scene_model,
    )
