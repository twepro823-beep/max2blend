"""Pure-Python Maya constraint & follicle solver for ``LiveConstraint`` ``.ma`` files.

Zero external dependencies. Evaluates:
* ``blendShape`` deformers (via target mesh vertex deltas at *only* the ~51
  vertices touched by follicles — tiny RAM footprint, ~150 KB instead of GBs!)
* ``follicle`` UV attachments on polygon meshes (exact barycentric tracking)
* ``parentConstraint``, ``pointConstraint``, ``orientConstraint``, and
  ``aimConstraint`` chains driving facial joints.
"""

from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .maya_parser import _RE_ATTR_NAME, _RE_CONNECT, _RE_CREATE_NAME, _RE_CREATE_PARENT, _decode_face_edges, _strip_attr_type

_RE_TG_WEIGHT = re.compile(r'it\[0\]\.itg\[(\d+)\]\.iti\[\d+\]\.igt')
_RE_W_IDX = re.compile(r'^w\[(\d+)\]$')


@dataclass
class MayaFollicle:
    name: str
    parent: Optional[str] = None
    in_mesh: Optional[str] = None
    pu: float = 0.5
    pv: float = 0.5
    # Resolved barycentric binding on base mesh: (v0, v1, v2, w0, w1, w2)
    tri_verts: Optional[Tuple[int, int, int]] = None
    tri_bary: Tuple[float, float, float] = (1.0, 0.0, 0.0)


@dataclass
class MayaConstraint:
    name: str
    ctype: str  # "parentConstraint" | "pointConstraint" | "orientConstraint" | "aimConstraint"
    target: Optional[str] = None
    driven: Optional[str] = None
    aim_vec: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    up_vec: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    has_translate: bool = False
    has_rotate: bool = False


@dataclass
class MayaBlendShape:
    name: str
    # target_index -> target mesh shape name
    target_shapes: Dict[int, str] = field(default_factory=dict)
    # target_index -> animCurve node name
    weight_curves: Dict[int, str] = field(default_factory=dict)
    # target_index -> flat [frame, val, ...]
    weight_ktv: Dict[int, List[float]] = field(default_factory=dict)
    # target_index -> {vert_idx: (dx, dy, dz)} for ONLY follicle vertices
    deltas: Dict[int, Dict[int, Tuple[float, float, float]]] = field(default_factory=dict)


@dataclass
class LiveRigData:
    follicles: Dict[str, MayaFollicle] = field(default_factory=dict)  # shape_name -> follicle
    follicle_by_xform: Dict[str, MayaFollicle] = field(default_factory=dict)
    constraints: Dict[str, MayaConstraint] = field(default_factory=dict)
    constraints_by_driven: Dict[str, List[MayaConstraint]] = field(default_factory=dict)
    blend_shapes: Dict[str, MayaBlendShape] = field(default_factory=dict)
    base_mesh_shape: Optional[str] = None
    base_mesh_parent: Optional[str] = None
    base_verts: Dict[int, Tuple[float, float, float]] = field(default_factory=dict)
    needed_verts: Set[int] = field(default_factory=set)
    # All extra curve targets for orientConstraint source joints
    extra_nodes_needed: Set[str] = field(default_factory=set)
    min_frame: float = 0.0
    max_frame: float = 0.0
    active: bool = False


def sample_ktv(ktv: List[float], frame: float) -> float:
    """Fast linear interpolation on flat ``[f0, v0, f1, v1, ...]`` curve data."""
    n = len(ktv) // 2
    if n == 0:
        return 0.0
    if n == 1 or frame <= ktv[0]:
        return ktv[1]
    if frame >= ktv[-2]:
        return ktv[-1]
    # Binary search on frame indices
    lo, hi = 0, n - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if ktv[mid * 2] <= frame:
            lo = mid
        else:
            hi = mid
    f0, v0 = ktv[lo * 2], ktv[lo * 2 + 1]
    f1, v1 = ktv[hi * 2], ktv[hi * 2 + 1]
    dt = f1 - f0
    if dt <= 1e-8:
        return v0
    return v0 + ((frame - f0) / dt) * (v1 - v0)


def _barycentric_2d(
    px: float, py: float,
    ax: float, ay: float,
    bx: float, by: float,
    cx: float, cy: float,
) -> Tuple[float, float, float]:
    v0x, v0y = bx - ax, by - ay
    v1x, v1y = cx - ax, cy - ay
    v2x, v2y = px - ax, py - ay
    denom = v0x * v1y - v1x * v0y
    if abs(denom) < 1e-12:
        return (-1.0, -1.0, -1.0)
    inv = 1.0 / denom
    v = (v2x * v1y - v1x * v2y) * inv
    w = (v0x * v2y - v2x * v0y) * inv
    u = 1.0 - v - w
    return (u, v, w)


def _find_follicle_binding(
    pu: float,
    pv: float,
    faces: List[Tuple[int, ...]],
    uv_coords: List[Tuple[float, float]],
    uv_faces: List[Tuple[int, ...]],
) -> Optional[Tuple[Tuple[int, int, int], Tuple[float, float, float]]]:
    """Find the triangle and barycentric weights matching UV ``(pu, pv)``."""
    best = None
    best_dist = 1e9
    n_uv = len(uv_coords)
    for fi, fv in enumerate(faces):
        fuv = uv_faces[fi] if fi < len(uv_faces) else ()
        if len(fv) < 3 or len(fuv) != len(fv):
            continue
        for k in range(1, len(fv) - 1):
            i0, i1, i2 = fuv[0], fuv[k], fuv[k + 1]
            if i0 >= n_uv or i1 >= n_uv or i2 >= n_uv:
                continue
            ax, ay = uv_coords[i0]
            bx, by = uv_coords[i1]
            cx, cy = uv_coords[i2]
            u, v, w = _barycentric_2d(pu, pv, ax, ay, bx, by, cx, cy)
            if u >= -1e-4 and v >= -1e-4 and w >= -1e-4:
                return ((fv[0], fv[k], fv[k + 1]), (u, v, w))
            # Fallback: closest centroid in UV space
            mx = (ax + bx + cx) / 3.0
            my = (ay + by + cy) / 3.0
            d = (pu - mx) ** 2 + (pv - my) ** 2
            if d < best_dist:
                best_dist = d
                best = ((fv[0], fv[k], fv[k + 1]), (max(0.0, u), max(0.0, v), max(0.0, w)))
    if best is not None:
        (vt, (u, v, w)) = best
        s = u + v + w
        if s > 1e-6:
            return (vt, (u / s, v / s, w / s))
        return (vt, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
    return None


def _parse_sparse_verts(cmd: str, needed: Set[int], out: Dict[int, Tuple[float, float, float]]) -> None:
    """Parse ``setAttr ".vt[a:b]" x y z ...`` storing ONLY indices in ``needed``."""
    m = _RE_ATTR_NAME.match(cmd)
    if not m:
        return
    attr = m.group(1)
    if not attr.startswith(".vt["):
        return
    idx_part = attr[4 : attr.index("]")]
    v_start = int(idx_part.split(":")[0]) if ":" in idx_part else int(idx_part)
    toks = _strip_attr_type(m.group(2).strip().split())
    count = len(toks) // 3
    # Fast range overlap check before converting any floats
    if not any(vi in needed for vi in range(v_start, v_start + count)):
        return
    for k in range(count):
        vi = v_start + k
        if vi in needed:
            try:
                out[vi] = (float(toks[k * 3]), float(toks[k * 3 + 1]), float(toks[k * 3 + 2]))
            except ValueError:
                break


def parse_maya_constraints(path: str, active_joints: Set[str]) -> LiveRigData:
    """Stream-parse Maya constraints, follicles, and blendShape deltas from a ``.ma`` file."""
    data = LiveRigData()
    cur_type = ""
    cur_name = ""
    buf: List[str] = []
    anim_curve_types: Set[str] = set()
    constraint_types = {"parentConstraint", "pointConstraint", "orientConstraint", "aimConstraint"}

    def finish_p1() -> None:
        nonlocal cur_type, cur_name
        if not buf:
            return
        cmd = " ".join(buf)
        buf.clear()
        s = cmd.lstrip()
        if s.startswith("createNode "):
            parts = s.split()
            if len(parts) >= 2:
                cur_type = parts[1]
                nm = _RE_CREATE_NAME.search(s)
                pm = _RE_CREATE_PARENT.search(s)
                cur_name = nm.group(1) if nm else ""
                parent = pm.group(1) if pm else None
                if cur_type == "follicle" and cur_name:
                    fl = MayaFollicle(name=cur_name, parent=parent)
                    data.follicles[cur_name] = fl
                    if parent:
                        data.follicle_by_xform[parent] = fl
                elif cur_type in constraint_types and cur_name:
                    data.constraints[cur_name] = MayaConstraint(name=cur_name, ctype=cur_type)
                elif cur_type == "blendShape" and cur_name:
                    data.blend_shapes[cur_name] = MayaBlendShape(name=cur_name)
                elif cur_type in ("animCurveTL", "animCurveTA", "animCurveTU") and cur_name:
                    anim_curve_types.add(cur_name)
        elif s.startswith("setAttr ") and cur_name:
            if cur_type == "follicle":
                fl = data.follicles.get(cur_name)
                if fl is None:
                    return
                m = _RE_ATTR_NAME.match(s[:-1] if s.endswith(";") else s)
                if m:
                    attr, rest = m.group(1), m.group(2).strip()
                    if attr == ".pu":
                        try: fl.pu = float(rest)
                        except ValueError: pass
                    elif attr == ".pv":
                        try: fl.pv = float(rest)
                        except ValueError: pass
        elif s.startswith("connectAttr "):
            cm = _RE_CONNECT.match(s)
            if not cm:
                return
            src, dst = cm.group(1), cm.group(2)
            if "." not in src or "." not in dst:
                return
            sn, sa = src.split(".", 1)
            dn, da = dst.split(".", 1)

            if dn in data.follicles and da == "inm":
                data.follicles[dn].in_mesh = sn
            elif dn in data.constraints:
                mc = data.constraints[dn]
                if mc.target is None and da.startswith("tg[0]."):
                    mc.target = sn
            elif sn in data.constraints:
                mc = data.constraints[sn]
                if da in ("tx", "ty", "tz"):
                    mc.driven = dn
                    mc.has_translate = True
                elif da in ("rx", "ry", "rz"):
                    mc.driven = dn
                    mc.has_rotate = True
            elif dn in data.blend_shapes:
                bs = data.blend_shapes[dn]
                mt = _RE_TG_WEIGHT.search(da)
                if mt:
                    bs.target_shapes[int(mt.group(1))] = sn
                elif sn in anim_curve_types and sa == "o":
                    mw = _RE_W_IDX.match(da)
                    if mw:
                        bs.weight_curves[int(mw.group(1))] = sn
                elif sa == "o":
                    mw = _RE_W_IDX.match(da)
                    if mw:
                        bs.weight_curves[int(mw.group(1))] = sn

    # Pass 1: Discover graph (fast, tiny RAM)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ls = line.strip()
            if not ls or ls.startswith("//"):
                continue
            buf.append(ls)
            if ls.endswith(";"):
                finish_p1()
    finish_p1()

    # Keep only constraints whose driven node is in active_joints OR feeds one
    relevant_constraints: Dict[str, MayaConstraint] = {}
    for c in data.constraints.values():
        if c.driven and c.driven in active_joints and c.target:
            relevant_constraints[c.name] = c
    # Pull upstream parentConstraints (e.g. nurbsTargetSphere* <- follicle*)
    changed = True
    while changed:
        changed = False
        targets = {c.target for c in relevant_constraints.values() if c.target}
        for c in data.constraints.values():
            if c.name not in relevant_constraints and c.driven in targets and c.target:
                relevant_constraints[c.name] = c
                changed = True

    data.constraints = relevant_constraints
    for c in relevant_constraints.values():
        if c.driven:
            data.constraints_by_driven.setdefault(c.driven, []).append(c)
        if c.ctype == "orientConstraint" and c.target:
            data.extra_nodes_needed.add(c.target)

    if not data.constraints:
        return data

    # Find which follicles are actually used by our relevant constraints
    used_xforms = {c.target for c in data.constraints.values() if c.target in data.follicle_by_xform}
    used_follicles = [data.follicle_by_xform[x] for x in used_xforms]
    data.active = True

    if not used_follicles:
        return data

    # Identify base head mesh referenced by follicles
    in_meshes = {fl.in_mesh for fl in used_follicles if fl.in_mesh}
    data.base_mesh_shape = next(iter(in_meshes), None)
    if not data.base_mesh_shape:
        return data

    # Pick the blendShape node whose target shapes exist (largest one matches Morpher)
    active_bs: Optional[MayaBlendShape] = None
    for bs in data.blend_shapes.values():
        if bs.target_shapes and bs.weight_curves:
            if active_bs is None or len(bs.weight_curves) > len(active_bs.weight_curves):
                active_bs = bs

    # Pass 2a: Parse ONLY base_mesh_shape (or its ShapeOrig!) to resolve follicle barycentric vertices
    base_candidates = {data.base_mesh_shape, f"{data.base_mesh_shape}Orig"}
    base_verts: List[Tuple[float, float, float]] = []
    base_edges: List[Tuple[int, int]] = []
    base_faces: List[Tuple[int, ...]] = []
    base_uvs: List[Tuple[float, float]] = []
    base_uv_faces: List[Tuple[int, ...]] = []
    cur_type = cur_name = ""
    buf.clear()

    def finish_p2a() -> None:
        nonlocal cur_type, cur_name
        if not buf:
            return
        cmd = " ".join(buf)
        buf.clear()
        s = cmd.lstrip()
        if s.startswith("createNode "):
            parts = s.split()
            cur_type = parts[1] if len(parts) >= 2 else ""
            nm = _RE_CREATE_NAME.search(s)
            pm = _RE_CREATE_PARENT.search(s)
            cur_name = nm.group(1) if nm else ""
            if cur_type == "mesh" and cur_name in base_candidates and pm and not data.base_mesh_parent:
                data.base_mesh_parent = pm.group(1)
        elif s.startswith("setAttr ") and cur_type == "mesh" and cur_name in base_candidates:
            m = _RE_ATTR_NAME.match(s[:-1] if s.endswith(";") else s)
            if not m:
                return
            attr, rest = m.group(1), m.group(2).strip()
            toks = _strip_attr_type(rest.split())
            if attr.startswith(".vt["):
                for i in range(0, len(toks) - 2, 3):
                    try: base_verts.append((float(toks[i]), float(toks[i+1]), float(toks[i+2])))
                    except ValueError: break
            elif attr.startswith(".ed["):
                for i in range(0, len(toks) - 2, 3):
                    try: base_edges.append((int(toks[i]), int(toks[i+1])))
                    except ValueError: break
            elif attr.startswith(".uvst[0].uvsp["):
                for i in range(0, len(toks) - 1, 2):
                    try: base_uvs.append((float(toks[i]), float(toks[i+1])))
                    except ValueError: break
            elif attr.startswith(".fc["):
                i, n = 0, len(toks)
                cf: Optional[Tuple[int, ...]] = None
                cuv: Tuple[int, ...] = ()
                while i < n:
                    t = toks[i]
                    if t == "f" and i + 1 < n:
                        if cf is not None:
                            base_faces.append(cf); base_uv_faces.append(cuv)
                        try:
                            deg = int(toks[i + 1])
                            cf = _decode_face_edges([int(toks[i+2+k]) for k in range(deg)], base_edges)
                            cuv = ()
                            i += 2 + deg
                        except (ValueError, IndexError):
                            break
                    elif t == "mu" and i + 2 < n:
                        try:
                            uvs, deg = int(toks[i+1]), int(toks[i+2])
                            if uvs == 0:
                                cuv = tuple(int(toks[i+3+k]) for k in range(deg))
                            i += 3 + deg
                        except (ValueError, IndexError):
                            break
                    elif t == "h" and i + 1 < n:
                        try: i += 2 + int(toks[i+1])
                        except ValueError: break
                    else:
                        i += 1
                if cf is not None:
                    base_faces.append(cf); base_uv_faces.append(cuv)

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ls = line.strip()
            if not ls or ls.startswith("//"):
                continue
            buf.append(ls)
            if ls.endswith(";"):
                finish_p2a()
    finish_p2a()

    # Bind each follicle to its exact triangle & collect ONLY those ~51 unique vertex indices
    for fl in used_follicles:
        res = _find_follicle_binding(fl.pu, fl.pv, base_faces, base_uvs, base_uv_faces)
        if res is not None:
            fl.tri_verts, fl.tri_bary = res
            for vi in fl.tri_verts:
                if 0 <= vi < len(base_verts):
                    data.needed_verts.add(vi)
                    data.base_verts[vi] = base_verts[vi]

    if not active_bs or not data.needed_verts:
        return data

    # Pass 2b: Extract ONLY needed_verts deltas from Morpher target shapes + weight animCurves
    shape_to_idx: Dict[str, List[int]] = {}
    for idx, sh in active_bs.target_shapes.items():
        if idx in active_bs.weight_curves:
            shape_to_idx.setdefault(sh, []).append(idx)
    curve_to_idx: Dict[str, List[int]] = {}
    for idx, cn in active_bs.weight_curves.items():
        curve_to_idx.setdefault(cn, []).append(idx)

    cur_type = cur_name = ""
    buf.clear()

    def finish_p2b() -> None:
        nonlocal cur_type, cur_name
        if not buf:
            return
        cmd = " ".join(buf)
        buf.clear()
        s = cmd.lstrip()
        if s.startswith("createNode "):
            parts = s.split()
            cur_type = parts[1] if len(parts) >= 2 else ""
            nm = _RE_CREATE_NAME.search(s)
            cur_name = nm.group(1) if nm else ""
        elif s.startswith("setAttr ") and cur_name:
            if cur_type == "mesh" and cur_name in shape_to_idx and ".pt[" in s:
                sverts: Dict[int, Tuple[float, float, float]] = {}
                m = _RE_ATTR_NAME.match(s[:-1] if s.endswith(";") else s)
                if m and m.group(1).startswith(".pt["):
                    attr = m.group(1)
                    idx_part = attr[4 : attr.index("]")]
                    v_start = int(idx_part.split(":")[0]) if ":" in idx_part else int(idx_part)
                    if v_start in data.needed_verts or ":" in idx_part:
                        toks = _strip_attr_type(m.group(2).strip().split())
                        count = len(toks) // 3
                        for k in range(count):
                            vi = v_start + k
                            if vi in data.needed_verts:
                                try:
                                    sverts[vi] = (float(toks[k * 3]), float(toks[k * 3 + 1]), float(toks[k * 3 + 2]))
                                except ValueError:
                                    break
                if sverts:
                    for idx in shape_to_idx[cur_name]:
                        dmap = active_bs.deltas.setdefault(idx, {})
                        for vi, (dx, dy, dz) in sverts.items():
                            if abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(dz) > 1e-6:
                                dmap[vi] = (dx, dy, dz)
            elif cur_type in ("animCurveTU", "animCurveTL", "animCurveTA") and cur_name in curve_to_idx and ".ktv[" in s:
                m = _RE_ATTR_NAME.match(s[:-1] if s.endswith(";") else s)
                if not m:
                    return
                toks = _strip_attr_type(m.group(2).strip().split())
                vals: List[float] = []
                for i in range(0, len(toks) - 1, 2):
                    try:
                        fr, vl = float(toks[i]), float(toks[i+1])
                        vals.append(fr); vals.append(vl)
                        if fr < data.min_frame: data.min_frame = fr
                        if fr > data.max_frame: data.max_frame = fr
                    except ValueError:
                        break
                if vals:
                    for idx in curve_to_idx[cur_name]:
                        active_bs.weight_ktv.setdefault(idx, []).extend(vals)

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ls = line.strip()
            if not ls or ls.startswith("//"):
                continue
            buf.append(ls)
            if ls.endswith(";"):
                finish_p2b()
    finish_p2b()

    # Keep only active blendShape for fast evaluation
    data.blend_shapes = {active_bs.name: active_bs}
    return data


def evaluate_follicle_positions(data: LiveRigData, frame: float) -> Dict[str, Tuple[float, float, float]]:
    """Evaluate all bound follicle positions (Maya mesh-local space) at ``frame``."""
    out: Dict[str, Tuple[float, float, float]] = {}
    if not data.base_verts or not data.blend_shapes:
        return out
    bs = next(iter(data.blend_shapes.values()))

    # Accumulate weighted deltas ONLY for needed_verts (~51 verts!)
    deformed: Dict[int, List[float]] = {vi: [p[0], p[1], p[2]] for vi, p in data.base_verts.items()}
    for idx, dmap in bs.deltas.items():
        if not dmap:
            continue
        ktv = bs.weight_ktv.get(idx)
        if not ktv:
            continue
        w = sample_ktv(ktv, frame)
        if abs(w) < 1e-6:
            continue
        for vi, (dx, dy, dz) in dmap.items():
            p = deformed.get(vi)
            if p is not None:
                p[0] += w * dx
                p[1] += w * dy
                p[2] += w * dz

    for xform, fl in data.follicle_by_xform.items():
        if not fl.tri_verts:
            continue
        v0, v1, v2 = fl.tri_verts
        p0, p1, p2 = deformed.get(v0), deformed.get(v1), deformed.get(v2)
        if p0 is None or p1 is None or p2 is None:
            continue
        w0, w1, w2 = fl.tri_bary
        out[xform] = (
            w0 * p0[0] + w1 * p1[0] + w2 * p2[0],
            w0 * p0[1] + w1 * p1[1] + w2 * p2[1],
            w0 * p0[2] + w1 * p1[2] + w2 * p2[2],
        )
    return out
