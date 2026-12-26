"""Pure-Python streaming parser for Autodesk Maya ASCII (``.ma``) scenes.

Zero external dependencies. Designed to stream multi-hundred-MB ``.ma`` files
in a single pass with low memory footprint, extracting:

* Scene units (FPS from ``currentUnit -t``) and Maya version
* DAG hierarchy (``transform`` and ``joint`` nodes: translate, rotate, scale,
  ``jointOrient``, ``bindPose`` 4x4 matrix, visibility)
* Polygon meshes (``.vt`` vertices, ``.ed`` edges, ``.fc`` polyFaces with
  negative-edge decoding ``e = -raw - 1``, ``.uvst[0].uvsp`` UVs & ``mu`` loops)
* ``skinCluster`` deformers (``.wl`` weights + ``.ma[i]`` bone connections)
* ``animCurveTL`` / ``animCurveTA`` / ``animCurveTU`` baked keyframes (``.ktv``)
* Materials (``lambert`` / ``phong`` / ``blinn``), ``file`` texture paths, and
  ``shadingEngine`` assignments
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

TIME_UNIT_FPS: Dict[str, float] = {
    "game": 15.0,
    "film": 24.0,
    "pal": 25.0,
    "ntsc": 30.0,
    "show": 48.0,
    "palf": 50.0,
    "ntscf": 60.0,
}

_RE_CREATE_NAME = re.compile(r'-n\s+"([^"]+)"')
_RE_CREATE_PARENT = re.compile(r'-p\s+"([^"]+)"')
_RE_QUOTED = re.compile(r'"([^"]*)"')
_RE_ATTR_NAME = re.compile(r'setAttr(?:\s+-[a-zA-Z]+(?:\s+[^\s".]+)?)*\s+"([^"]+)"(.*)')
_RE_CONNECT = re.compile(r'connectAttr(?:\s+-[a-zA-Z]+)*\s+"([^"]+)"\s+"([^"]+)"')


@dataclass
class MayaNode:
    name: str
    node_type: str  # "transform" or "joint"
    parent: Optional[str] = None
    translate: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotate_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    joint_orient_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    bind_pose_matrix: Optional[Tuple[float, ...]] = None  # 16 floats row-major
    visible: bool = True


@dataclass
class MayaMesh:
    name: str
    parent: Optional[str] = None
    is_intermediate: bool = False
    vertices: List[Tuple[float, float, float]] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)
    faces: List[Tuple[int, ...]] = field(default_factory=list)
    uv_coords: List[Tuple[float, float]] = field(default_factory=list)
    uv_faces: List[Tuple[int, ...]] = field(default_factory=list)
    # Filled from connectAttr skinCluster.og[0] -> shape.i
    skin_cluster: Optional[str] = None
    material_name: Optional[str] = None


@dataclass
class MayaSkinCluster:
    name: str
    # bone_idx -> bone node name (from connectAttr "<bone>.wm" "<skin>.ma[idx]")
    bones: Dict[int, str] = field(default_factory=dict)
    # vertex_idx -> [(bone_idx, weight), ...]
    weights: Dict[int, List[Tuple[int, float]]] = field(default_factory=dict)
    target_shape: Optional[str] = None


@dataclass
class MayaAnimCurve:
    name: str
    curve_type: str  # "animCurveTL", "animCurveTA", "animCurveTU"
    # Flat list [frame, value, frame, value, ...]
    ktv: List[float] = field(default_factory=list)
    target_node: Optional[str] = None
    target_attr: Optional[str] = None


@dataclass
class MayaMaterial:
    name: str
    shader_type: str
    color: Tuple[float, float, float] = (0.7, 0.7, 0.7)
    texture_path: Optional[str] = None


@dataclass
class MayaScene:
    path: str
    file_size: int
    maya_version: str = ""
    fps: float = 30.0
    linear_unit: str = "centimeter"
    nodes: Dict[str, MayaNode] = field(default_factory=dict)
    meshes: Dict[str, MayaMesh] = field(default_factory=dict)
    skin_clusters: Dict[str, MayaSkinCluster] = field(default_factory=dict)
    anim_curves: Dict[str, MayaAnimCurve] = field(default_factory=dict)
    materials: Dict[str, MayaMaterial] = field(default_factory=dict)
    file_textures: Dict[str, str] = field(default_factory=dict)
    node_type_counts: Dict[str, int] = field(default_factory=dict)
    min_frame: float = 0.0
    max_frame: float = 0.0


def _decode_face_edges(raw_edges: List[int], edges: List[Tuple[int, int]]) -> Tuple[int, ...]:
    """Decode Maya signed edge loop indices into ordered vertex indices."""
    n_ed = len(edges)
    verts: List[int] = []
    for raw in raw_edges:
        if raw < 0:
            ei = -raw - 1
            if 0 <= ei < n_ed:
                verts.append(edges[ei][1])
        else:
            ei = raw
            if 0 <= ei < n_ed:
                verts.append(edges[ei][0])
    return tuple(verts)


def _strip_attr_type(tokens: List[str]) -> List[str]:
    """Remove leading ``-type "xyz"`` / ``-ch N`` tokens from setAttr args."""
    out: List[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "-type" and i + 1 < len(tokens):
            i += 2
            continue
        if t in ("-ch", "-s", "-k") and i + 1 < len(tokens):
            i += 2
            continue
        out.append(t)
        i += 1
    return out


def _flush_cmd(
    cmd: str,
    cur_type: str,
    cur_name: str,
    scene: MayaScene,
    parse_geometry: bool,
    parse_anim: bool,
    parse_skin: bool,
    only_meshes: Optional[set],
    skip_intermediate_only: bool,
) -> None:
    if cmd.endswith(";"):
        cmd = cmd[:-1]
    cmd = cmd.strip()
    if not cmd.startswith("setAttr ") or not cur_name:
        return
    m = _RE_ATTR_NAME.match(cmd)
    if not m:
        return
    attr = m.group(1)
    rest = m.group(2).strip()

    # 1. Transform / Joint attributes
    if cur_type in ("transform", "joint"):
        node = scene.nodes.get(cur_name)
        if node is None:
            return
        if attr == ".v":
            node.visible = rest.lower() not in ("no", "0", "false")
        elif attr in (".t", ".r", ".s", ".jo"):
            toks = _strip_attr_type(rest.split())
            if len(toks) >= 3:
                try:
                    vals = (float(toks[0]), float(toks[1]), float(toks[2]))
                except ValueError:
                    return
                if attr == ".t":
                    node.translate = vals
                elif attr == ".r":
                    node.rotate_deg = vals
                elif attr == ".s":
                    node.scale = vals
                elif attr == ".jo":
                    node.joint_orient_deg = vals
        elif attr == ".bps":
            toks = _strip_attr_type(rest.split())
            if len(toks) >= 16:
                try:
                    node.bind_pose_matrix = tuple(float(x) for x in toks[:16])
                except ValueError:
                    pass
        return

    # 2. Mesh attributes
    if cur_type == "mesh" and parse_geometry:
        mesh = scene.meshes.get(cur_name)
        if mesh is None:
            return
        if attr == ".io":
            mesh.is_intermediate = rest.lower() in ("yes", "1", "true")
            return
        if only_meshes is not None and cur_name not in only_meshes:
            return
        if attr.startswith(".vt["):
            toks = _strip_attr_type(rest.split())
            for i in range(0, len(toks) - 2, 3):
                try:
                    mesh.vertices.append((float(toks[i]), float(toks[i + 1]), float(toks[i + 2])))
                except ValueError:
                    break
        elif attr.startswith(".ed["):
            toks = _strip_attr_type(rest.split())
            for i in range(0, len(toks) - 2, 3):
                try:
                    mesh.edges.append((int(toks[i]), int(toks[i + 1])))
                except ValueError:
                    break
        elif attr.startswith(".uvst[0].uvsp["):
            toks = _strip_attr_type(rest.split())
            for i in range(0, len(toks) - 1, 2):
                try:
                    mesh.uv_coords.append((float(toks[i]), float(toks[i + 1])))
                except ValueError:
                    break
        elif attr.startswith(".fc["):
            toks = _strip_attr_type(rest.split())
            i = 0
            n = len(toks)
            cur_face_verts: Optional[Tuple[int, ...]] = None
            cur_face_uvs: Tuple[int, ...] = ()
            while i < n:
                t = toks[i]
                if t == "f" and i + 1 < n:
                    if cur_face_verts is not None:
                        mesh.faces.append(cur_face_verts)
                        mesh.uv_faces.append(cur_face_uvs)
                    try:
                        deg = int(toks[i + 1])
                        raw_e = [int(toks[i + 2 + k]) for k in range(deg)]
                        cur_face_verts = _decode_face_edges(raw_e, mesh.edges)
                        cur_face_uvs = ()
                        i += 2 + deg
                    except (ValueError, IndexError):
                        break
                elif t == "mu" and i + 2 < n:
                    try:
                        uv_set = int(toks[i + 1])
                        deg = int(toks[i + 2])
                        if uv_set == 0:
                            cur_face_uvs = tuple(int(toks[i + 3 + k]) for k in range(deg))
                        i += 3 + deg
                    except (ValueError, IndexError):
                        break
                elif t == "h" and i + 1 < n:
                    try:
                        deg = int(toks[i + 1])
                        i += 2 + deg
                    except ValueError:
                        break
                else:
                    i += 1
            if cur_face_verts is not None:
                mesh.faces.append(cur_face_verts)
                mesh.uv_faces.append(cur_face_uvs)
        return

    # 3. SkinCluster weights
    if cur_type == "skinCluster" and parse_skin and attr.startswith(".wl[") and attr.endswith("].w"):
        sk = scene.skin_clusters.get(cur_name)
        if sk is None:
            return
        idx_part = attr[4 : attr.index("]")]
        if ":" in idx_part:
            v_start = int(idx_part.split(":")[0])
        else:
            v_start = int(idx_part)
        toks = _strip_attr_type(rest.split())
        i = 0
        vi = v_start
        n = len(toks)
        while i < n:
            try:
                cnt = int(toks[i])
                i += 1
                entries: List[Tuple[int, float]] = []
                for _ in range(cnt):
                    if i + 1 >= n:
                        break
                    bi = int(toks[i])
                    wt = float(toks[i + 1])
                    i += 2
                    if wt > 1e-6:
                        entries.append((bi, wt))
                sk.weights[vi] = entries
                vi += 1
            except ValueError:
                break
        return

    # 4. AnimCurve keyframes (.ktv)
    if cur_type in ("animCurveTL", "animCurveTA", "animCurveTU") and parse_anim and attr.startswith(".ktv["):
        ac = scene.anim_curves.get(cur_name)
        if ac is None:
            return
        toks = _strip_attr_type(rest.split())
        for i in range(0, len(toks) - 1, 2):
            try:
                fr = float(toks[i])
                val = float(toks[i + 1])
                ac.ktv.append(fr)
                ac.ktv.append(val)
                if fr < scene.min_frame:
                    scene.min_frame = fr
                if fr > scene.max_frame:
                    scene.max_frame = fr
            except ValueError:
                break
        return

    # 5. Material color & file texture path
    if cur_type in ("lambert", "phong", "blinn") and attr == ".c":
        mat = scene.materials.get(cur_name)
        if mat is not None:
            toks = _strip_attr_type(rest.split())
            if len(toks) >= 3:
                try:
                    mat.color = (float(toks[0]), float(toks[1]), float(toks[2]))
                except ValueError:
                    pass
    elif cur_type == "file" and attr == ".ftn":
        qms = _RE_QUOTED.findall(rest)
        if qms:
            scene.file_textures[cur_name] = qms[-1]


def parse_maya_ascii(
    path: str,
    parse_geometry: bool = True,
    parse_anim: bool = True,
    parse_skin: bool = True,
    only_meshes: Optional[set] = None,
) -> MayaScene:
    """Stream-parse a Maya ASCII (``.ma``) file in a single fast pass."""
    scene = MayaScene(path=path, file_size=os.path.getsize(path))
    cur_type = ""
    cur_name = ""
    buf: List[str] = []
    sg_to_mat: Dict[str, str] = {}
    shape_to_sg: Dict[str, str] = {}
    mat_to_file: Dict[str, str] = {}

    def finish_stmt() -> None:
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
                scene.node_type_counts[cur_type] = scene.node_type_counts.get(cur_type, 0) + 1
                nm = _RE_CREATE_NAME.search(s)
                pm = _RE_CREATE_PARENT.search(s)
                cur_name = nm.group(1) if nm else ""
                parent = pm.group(1) if pm else None
                if cur_type in ("transform", "joint") and cur_name:
                    scene.nodes[cur_name] = MayaNode(name=cur_name, node_type=cur_type, parent=parent)
                elif cur_type == "mesh" and cur_name:
                    scene.meshes[cur_name] = MayaMesh(name=cur_name, parent=parent)
                elif cur_type == "skinCluster" and cur_name and parse_skin:
                    scene.skin_clusters[cur_name] = MayaSkinCluster(name=cur_name)
                elif cur_type in ("animCurveTL", "animCurveTA", "animCurveTU") and cur_name and parse_anim:
                    scene.anim_curves[cur_name] = MayaAnimCurve(name=cur_name, curve_type=cur_type)
                elif cur_type in ("lambert", "phong", "blinn") and cur_name:
                    scene.materials[cur_name] = MayaMaterial(name=cur_name, shader_type=cur_type)
        elif s.startswith("setAttr "):
            _flush_cmd(
                s, cur_type, cur_name, scene, parse_geometry, parse_anim, parse_skin, only_meshes, True
            )
        elif s.startswith("connectAttr "):
            cm = _RE_CONNECT.match(s)
            if cm:
                src, dst = cm.group(1), cm.group(2)
                if "." in src and "." in dst:
                    s_node, s_attr = src.split(".", 1)
                    d_node, d_attr = dst.split(".", 1)
                    # animCurve -> joint/transform
                    if s_node in scene.anim_curves and s_attr == "o":
                        ac = scene.anim_curves[s_node]
                        ac.target_node = d_node
                        ac.target_attr = d_attr
                    # bone.wm -> skinCluster.ma[idx]
                    elif d_node in scene.skin_clusters and s_attr == "wm" and d_attr.startswith("ma["):
                        try:
                            bidx = int(d_attr[3 : d_attr.index("]")])
                            scene.skin_clusters[d_node].bones[bidx] = s_node
                        except ValueError:
                            pass
                    # skinCluster.og[0] -> meshShape.i
                    elif s_node in scene.skin_clusters and s_attr.startswith("og[") and d_attr == "i":
                        scene.skin_clusters[s_node].target_shape = d_node
                        if d_node in scene.meshes:
                            scene.meshes[d_node].skin_cluster = s_node
                    # file.oc -> mat.c
                    elif s_node in scene.file_textures and s_attr == "oc" and d_node in scene.materials and d_attr == "c":
                        mat_to_file[d_node] = s_node
                    # mat.oc -> shadingEngine.ss
                    elif s_node in scene.materials and s_attr == "oc" and d_attr == "ss":
                        sg_to_mat[d_node] = s_node
                    # mesh.iog -> shadingEngine.dsm
                    elif s_node in scene.meshes and s_attr.startswith("iog") and d_attr.startswith("dsm"):
                        shape_to_sg[s_node] = d_node
        elif s.startswith("requires maya "):
            qm = _RE_QUOTED.search(s)
            if qm:
                scene.maya_version = qm.group(1)
        elif s.startswith("currentUnit "):
            tm = re.search(r"-t\s+([a-zA-Z0-9]+)", s)
            if tm:
                scene.fps = TIME_UNIT_FPS.get(tm.group(1).lower(), 30.0)
            lm = re.search(r"-l\s+([a-zA-Z]+)", s)
            if lm:
                scene.linear_unit = lm.group(1)

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("//"):
                continue
            buf.append(stripped)
            if stripped.endswith(";"):
                finish_stmt()
        finish_stmt()

    # Resolve material texture links & mesh material assignments
    for mat_name, file_node in mat_to_file.items():
        if mat_name in scene.materials and file_node in scene.file_textures:
            scene.materials[mat_name].texture_path = scene.file_textures[file_node]
    for shape_name, sg_name in shape_to_sg.items():
        mat_name = sg_to_mat.get(sg_name)
        if mat_name and shape_name in scene.meshes:
            scene.meshes[shape_name].material_name = mat_name

    return scene
