# max2blend

Pure-Python **Autodesk 3ds Max (`.max`)** & **Maya ASCII (`.ma`)** parser and **Blender 5.x** converter — **zero external Python dependencies** for parsing, **no 3ds Max or Maya required**.

Converts proprietary `.max` (OLE2 Compound File) scenes directly into clean, lightweight, ready-to-play `.blend` files with:
- **`Editable Poly` (`MNMesh`)** and **`Editable Mesh` (`TriObject`)** geometry (quads, tris, n-gons)
- **UV channel 1 (`map1`)**, smoothing groups, and outward recalculated normals
- **Real parent-child node hierarchy** (`Node` chunk `0x0960`) and `object_offset` transforms
- **Real 3ds Max `Skin` (`bonesdef.dlm`) vertex weights** and T-pose inverse bind matrices (`0x0025`)
- **Real Blender `Armature` (`MixamoArmature`)** with clean `STICK` display, quaternion continuity, and **single decimated `LINEAR` Action**
- **`Bezier Float` keyframe animation** (`0x7127` / `0x2525`) with automatic flat/collinear keyframe decimation (~70–80% smaller!)
- **Auto-linked PBR textures** (`color`, `normal`, `roughness`) packed directly inside the `.blend`
- **Optimized viewport defaults** (`SOLID` + `TEXTURE` shading, `FRAME_DROP` sync, no relationship lines, no leftover unused empties)

---

## Examples

All images below were rendered directly in Blender 5.3.0 from `.blend` files converted by `max2blend` (without 3ds Max):

### Assembled Characters (Static Bind Pose)
| Character A | Character B |
| --- | --- |
| ![Character A preview](docs/images/panini_preview.png) | ![Character B preview](docs/images/pony_preview.png) |

### Skinned Animation (65-bone `MixamoArmature` + Decoded 3ds Max `Skin` Weights)
| Character A — 4-Frame Dance Strip | Character B — 4-Frame Dance Strip |
| --- | --- |
| ![Character A dance strip](docs/images/panini_dance_strip.png) | ![Character B dance strip](docs/images/pony_dance_strip.png) |

### Smooth Neck Collar Blending Close-Up
![Neck collar close-up strip](docs/images/neck_closeup_strip.png)

### Maya ASCII (`.ma` 2018 — 378 MB / 6.9M lines → 8.4 MB `.blend`)
| Static Preview | Facial Performance Animation (`--facial-rig`, 92 bones / 86.7k keys) |
| --- | --- |
| ![Maya Holiday preview](docs/images/holiday_preview.png) | ![Maya facial performance strip](docs/images/holiday_facial_strip.png) |

---

## Requirements

- **Python** `3.10+`
- **Blender** `5.x` installed and on `PATH` (tested on **Blender 5.3.0** on Linux; also works on macOS & Windows via `--blender`)

No third-party Python packages (`pip` deps) are required to parse `.max` files.

---

## Installation

Clone the repository and install it in editable mode (or run directly with `PYTHONPATH`):

```bash
git clone https://github.com/twepro823-beep/max2blend.git
cd max2blend
pip install -e .
```

Verify installation:

```bash
max2blend --help
```

*(Without installing: replace `max2blend` with `PYTHONPATH=. python3 -m max2blend.cli`.)*

---

## Simple GUI (No Command Line Needed)

`max2blend` includes a built-in Tkinter GUI that auto-detects Blender on Windows, macOS, and Linux:

![max2blend GUI tutorial preview](docs/images/gui_step1_setup.png)

```bash
max2blend gui
# or
max2blend-gui
# or without installing
python -m max2blend.gui
```

Just pick your `.max` / `.ma` file, verify the output `.blend` path, and click **Convert to .blend**.

👉 **Full visual walkthrough:** [GUI Tutorial (with step-by-step images)](docs/GUI_TUTORIAL.md)

---

## Step-by-Step Tutorial

### 1. Inspect a `.max` file
Before converting, inspect the scene's 3ds Max version, OLE2 streams, meshes, modifiers, and external texture references:

```bash
max2blend inspect /path/to/scene.max
```

Example output:
```text
File: scene.max
3ds Max Version: 22.00
OLE2 Streams (11): ['SaveConfigData', 'Scene', 'ScriptedCustAttribDefs', ...]
DLLs: 24, Classes: 176, Scene Objects: 5666
Nodes: 171, Meshes: 13, Materials: 27

Geometry Nodes:
  [ 432] Avatar_Bread_Hair_geo       Editable Poly verts= 1644 faces= 1642 uvs= 1688 ok=True mods=['Skin']
  [ 773] Avatar_Bread_Body           Editable Poly verts= 3844 faces= 3854 uvs= 4482 ok=True mods=['Skin']
  [4386] ProjectObscura_Avatar_Head  Editable Poly verts= 3518 faces= 3600 uvs= 3607 ok=True mods=['Skin', 'Morpher']
```

### 2. Convert a `.max` file to `.blend`
Basic conversion:

```bash
# Convert a 3ds Max (.max) or Maya ASCII (.ma) scene (auto-detected by extension)
max2blend convert /path/to/scene.max -o /path/to/output.blend
max2blend convert /path/to/scene.ma  -o /path/to/output.blend
```

Full conversion with **auto-linked textures**, **Cycles preview render**, and **JSON report**:

```bash
max2blend convert /path/to/scene.max \
  -o /path/to/output.blend \
  --textures-dir /path/to/textures \
  --preview /path/to/preview.png \
  --report /path/to/report.json
```

If Blender isn't on your `PATH`, pass it explicitly:

```bash
max2blend convert scene.max -o output.blend --blender /path/to/blender
```

### 3. Open the result in Blender
1. Open `output.blend` in Blender.
2. Press **Space** to play the full animation on the skinned character immediately.
3. The Outliner is cleanly organized into:
   - **`Character`** — visible meshes with UVs, normals, packed textures, and `Armature` modifiers
   - **`Armature`** — `MixamoArmature` (`STICK` display, clean single `MixamoArmature_Action`)
   - **`Alternate_Hidden`** — any overlapping secondary base meshes (modifier disabled for zero CPU cost)
   - **`Studio`** — auto-framed camera and 3-point lighting for Cycles renders
4. To view or edit the bones in the viewport, open the **Viewport Overlays** popover (top-right of the 3D Viewport) and check **Bones**.

### 4. Export parsed metadata to JSON (optional)
Useful for inspecting nodes, modifiers, animation presence, and materials from scripts:

```bash
max2blend dump-json /path/to/scene.max -o metadata.json
```

---

## CLI Options Reference (`max2blend convert`)

| Flag | Default | Description |
| --- | --- | --- |
| `-o`, `--output` | *(required)* | Output `.blend` file path |
| `--textures-dir DIR` | `None` | Folder searched for matching `.tga`/`.png`/`.jpg` textures |
| `--preview PATH` | `None` | Render a Cycles PNG preview frame after saving |
| `--report PATH` | `None` | Write a JSON conversion summary report |
| `--kf-epsilon FLOAT` | `0.001` | Collinear/flat keyframe decimation tolerance (`0` = keep all raw keys) |
| `--no-helpers` | `False` | Skip building the Armature and omit rig helpers (static mesh export) |
| `--no-pack` | `False` | Do not pack image textures into the `.blend` file |
| `--blender PATH` | auto | Custom path to the `blender` executable |

---

## Using as a Python Library

```python
from max2blend import parse_max_file

mf = parse_max_file("scene.max")
sc = mf.scene

print("3ds Max version:", sc.max_version)
print("Meshes:", len(sc.meshes), "Nodes:", len(sc.nodes))

for idx, node in sc.nodes.items():
    if node.base_object_index in sc.meshes:
        mesh = sc.meshes[node.base_object_index]
        print(node.name, len(mesh.vertices), "verts,", len(mesh.faces), "faces")
```

---

## How the `.max` Binary Format Works

A `.max` file is a **Microsoft OLE2 Compound File Binary Format** (v3/v4) container holding internal streams:

| Stream | Contents |
| --- | --- |
| `DllDirectory` | Plugin DLL list (`0x2039` UTF-16LE entries) |
| `ClassDirectory3` | Class table (`0x2040` containers with `0x2060` DLL/Class_ID/SuperClass_ID + `0x2042` UTF-16LE name) |
| `Scene` | Root container (`0x2025`) of sequential objects indexed `0..N-1`; each chunk ID is its 0-based index into `ClassDirectory3` (`0x2032` = `DerivedObject` modifier stack) |
| `ScriptedCustAttribDefs` | Scripted custom attribute definitions (UTF-16LE) |
| `FileAssetMetaData3` | External asset/texture path references |
| `\x05DocumentSummaryInformation` | 3ds Max version & summary metadata |

### Chunk Headers
- **Standard (6 B):** `uint16 chunk_id` + `uint32 size_and_flag` (MSB = container flag; lower 31 bits = total size including header)
- **Extended 64-bit (14 B):** when `size_and_flag == 0`, followed by `uint64 size_and_flag`

### Key Decoded Structures
- **`Editable Poly` (`MNMesh`, `0x08fe`):** `0x0100` vertices (`<Ifff`), `0x011a` bit-masked `MNFace` records (mask `0x01` flags, `0x08` mat_id, `0x10` smoothing group, `0x20` diagonal pairs), `0x0128`/`0x012b` UV channel 1.
- **`Editable Mesh` (`TriObject`, `0x08fe`):** `0x0914` vertices, `0x0912` triangles, `0x2394`/`0x2396` UVs.
- **`Node`:** `0x0960` real parent node index (`cid=0x2035` slot `6` is the `Base Layer` ref), `0x0962` UTF-16LE name, `0x096a`/`0x096b`/`0x096c` object offsets.
- **`Skin` (`bonesdef.dlm`):** `0x2034` bone refs, `0x0025` inverse bind `Matrix3` (`initNodeTM.Inverse()`), and `0x2500`/`0x2512`/`0x0490` per-vertex weights (`uint32 num_bones, uint32 flags, num_bones * [uint32 bone_id, float weight, 36B pad]`).
- **`Bezier Float` animation:** `0x7127`/`0x2525` array of 28-byte `IBezFloatKey` structs (`<iIfffff`, `4800` ticks/sec = `160` ticks/frame @ 30 fps).

---

## Project Structure

```text
max2blend/
├── max2blend/
│   ├── __init__.py
│   ├── ole2.py              # Pure-Python OLE2 (v3/v4) Compound File reader
│   ├── max_parser.py        # .max binary parser (geometry, Skin, hierarchy, keyframes)
│   ├── maya_parser.py       # Streaming .ma ASCII parser (meshes, skinClusters, animCurves)
│   ├── armature_builder.py  # Mixamo Armature builder + zero-distortion bind-pose math
│   ├── blender_export.py    # Headless Blender 5.x .max scene builder & optimizer
│   ├── maya_to_blend.py     # Headless Blender 5.x .ma scene builder & optimizer
│   └── cli.py               # Unified CLI (inspect, dump-json, convert for .max & .ma)
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Known Limitations
- Closed-source runtime plugins that require 3ds Max's evaluator (`Morpher` blendshape deltas, `Reaction Manager` constraints, procedural modifiers) are recorded as metadata rather than evaluated.
- Non-Mixamo secondary facial bones are smoothly remapped onto `mixamorig:Spine2` → `mixamorig:Neck` → `mixamorig:Head` for seamless collar deformation.
- External textures not placed inside `--textures-dir` fall back to clean neutral Principled BSDF materials.

---

## License

[MIT](LICENSE)
