"""Command-line interface for max2blend."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .gui import find_blender, launch_gui
from .max_parser import parse_max_file
from .maya_parser import parse_maya_ascii


def cmd_inspect(args: argparse.Namespace) -> int:
    if args.input.lower().endswith(".ma"):
        sc = parse_maya_ascii(args.input, parse_geometry=False, parse_anim=False, parse_skin=True)
        print(f"File: {sc.path}")
        print(f"Size: {sc.file_size:,} bytes")
        print(f"Maya Version: {sc.maya_version or 'unknown'} | FPS: {sc.fps} | Linear Unit: {sc.linear_unit}")
        print(f"Nodes: {len(sc.nodes)} ({sum(1 for n in sc.nodes.values() if n.node_type == 'joint')} joints)")
        print(f"Meshes: {len(sc.meshes)} | SkinClusters: {len(sc.skin_clusters)} | Materials: {len(sc.materials)}")
        print(f"File Textures: {len(sc.file_textures)}")
        for fn, fp in sc.file_textures.items():
            print(f"  - {fn}: {fp}")
        print(f"\nSkinned Meshes:")
        for sk in sorted(sc.skin_clusters.values(), key=lambda x: x.name):
            print(f"  {sk.name:28s} -> {sk.target_shape or '?':50s} bones={len(sk.bones):3d} verts={len(sk.weights):5d}")
        return 0

    mf = parse_max_file(args.input)
    sc = mf.scene
    print(f"File: {mf.path}")
    print(f"Size: {mf.file_size:,} bytes")
    print(f"3ds Max Version: {sc.max_version or 'unknown'}")
    print(f"OLE2 Streams ({len(mf.streams)}): {mf.streams}")
    print(f"DLLs: {len(sc.dlls)}, Classes: {len(sc.classes)}, Scene Objects: {sc.total_scene_objects}")
    print(f"Nodes: {len(sc.nodes)}, Meshes: {len(sc.meshes)}, Materials: {len(sc.materials)}")
    print(f"ScriptedCustAttribDefs unique strings: {sc.scripted_attr_count}")
    if sc.asset_paths:
        print("External Asset Paths:")
        for p in sc.asset_paths:
            print(f"  - {p}")
    print("\nGeometry Nodes:")
    for idx, node in sorted(sc.nodes.items()):
        if node.base_object_index in sc.meshes:
            mm = sc.meshes[node.base_object_index]
            mods = f" mods={node.modifiers}" if node.modifiers else ""
            print(
                f"  [{idx:4d}] {node.name:40s} {mm.mesh_type:13s} "
                f"verts={len(mm.vertices):5d} faces={len(mm.faces):5d} "
                f"uvs={len(mm.uv_coords):5d} ok={mm.parse_ok}{mods}"
            )
    return 0


def cmd_dump_json(args: argparse.Namespace) -> int:
    mf = parse_max_file(args.input)
    sc = mf.scene
    payload = {
        "path": mf.path,
        "file_size": mf.file_size,
        "max_version": sc.max_version,
        "streams": mf.streams,
        "dlls": sc.dlls,
        "classes": [c.name for c in sc.classes],
        "asset_paths": sc.asset_paths,
        "nodes": [
            {
                "index": n.obj_index,
                "name": n.name,
                "parent_index": n.parent_index,
                "base_class": n.base_class_name,
                "modifiers": n.modifiers,
                "position": n.transform.position,
                "rotation_euler": n.transform.rotation_euler,
                "scale": n.transform.scale,
                "has_animation": n.transform.has_animation,
                "mesh_verts": len(sc.meshes[n.base_object_index].vertices)
                if n.base_object_index in sc.meshes
                else 0,
                "mesh_faces": len(sc.meshes[n.base_object_index].faces)
                if n.base_object_index in sc.meshes
                else 0,
            }
            for n in sc.nodes.values()
        ],
        "materials": [
            {"index": m.obj_index, "name": m.name, "bitmaps": m.bitmap_names}
            for m in sc.materials.values()
        ],
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {args.output}")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    blender = args.blender or find_blender()
    if not blender:
        print("Error: blender executable not found in PATH. Pass --blender /path/to/blender", file=sys.stderr)
        return 1
    script_name = "maya_to_blend.py" if args.input.lower().endswith(".ma") else "blender_export.py"
    export_script = Path(__file__).resolve().parent / script_name
    cmd = [
        blender,
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        str(export_script),
        "--",
        "--input",
        os.path.abspath(args.input),
        "--output",
        os.path.abspath(args.output),
    ]
    if args.textures_dir:
        cmd += ["--textures-dir", os.path.abspath(args.textures_dir)]
    if args.preview:
        cmd += ["--preview", os.path.abspath(args.preview)]
    if args.report:
        cmd += ["--report", os.path.abspath(args.report)]
    if args.no_helpers and not args.input.lower().endswith(".ma"):
        cmd += ["--no-helpers"]
    if args.kf_epsilon is not None:
        cmd += ["--kf-epsilon", str(args.kf_epsilon)]
    if args.no_pack:
        cmd += ["--no-pack"]
    if args.sample_step is not None:
        cmd += ["--sample-step", str(args.sample_step)]
    if args.max_frames is not None:
        cmd += ["--max-frames", str(args.max_frames)]
    if args.facial_rig and args.input.lower().endswith(".ma"):
        cmd += ["--facial-rig"]
    return subprocess.call(cmd)


def main() -> int:
    p = argparse.ArgumentParser(
        prog="max2blend",
        description="Pure-Python Autodesk 3ds Max (.max) binary parser and Blender converter",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("inspect", help="Inspect a .max file's structure, meshes, and metadata")
    pi.add_argument("input", help="Input .max file")
    pi.set_defaults(func=cmd_inspect)

    pj = sub.add_parser("dump-json", help="Export parsed .max metadata to JSON")
    pj.add_argument("input", help="Input .max file")
    pj.add_argument("-o", "--output", required=True, help="Output JSON path")
    pj.set_defaults(func=cmd_dump_json)

    pc = sub.add_parser("convert", help="Convert a .max file to a Blender .blend file")
    pc.add_argument("input", help="Input .max file")
    pc.add_argument("-o", "--output", required=True, help="Output .blend file")
    pc.add_argument("--textures-dir", default=None, help="Directory with texture images (.tga/.png)")
    pc.add_argument("--preview", default=None, help="Optional PNG preview render path")
    pc.add_argument("--report", default=None, help="Optional JSON conversion report path")
    pc.add_argument("--no-helpers", action="store_true", help="Omit Dummy/rig helper Empty objects")
    pc.add_argument("--kf-epsilon", type=float, default=0.001, help="Keyframe decimation tolerance (0 = keep all)")
    pc.add_argument("--no-pack", action="store_true", help="Do not pack textures into .blend")
    pc.add_argument("--facial-rig", action="store_true", help="Maya .ma: include facial rig joints")
    pc.add_argument("--sample-step", type=int, default=1, help="Bake every Nth frame (2 = half RAM)")
    pc.add_argument("--max-frames", type=int, default=20000, help="Auto-increase step above this frame count")
    pc.add_argument("--blender", default=None, help="Path to blender binary")
    pc.set_defaults(func=cmd_convert)

    pg = sub.add_parser("gui", help="Open the simple Tkinter graphical interface")
    pg.set_defaults(func=lambda _args: launch_gui())

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
