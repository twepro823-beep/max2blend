# max2blend GUI Tutorial (Beginner Friendly)

No Command Prompt path quoting or typos required — just pick your file and click **Convert to .blend**.

---

## 1. Install or Update

Open a terminal (Command Prompt on Windows) and run:

```bat
git clone https://github.com/twepro823-beep/max2blend.git
cd max2blend
pip install -e .
```

If you already cloned it before, update it instead:

```bat
cd max2blend
git pull
pip install -e .
```

---

## 2. Launch the GUI

Run any of these:

```bat
max2blend gui
```

or:

```bat
max2blend-gui
```

or (without installing):

```bat
python -m max2blend.gui
```

---

## 3. Pick Your Files & Options

![max2blend GUI setup with numbered callouts](images/gui_step1_setup.png)

| # | Field | What to do |
| --- | --- | --- |
| **1** | **Input (`.max` / `.ma`)** | Click **Browse...** and pick your 3ds Max (`.max`) or Maya ASCII (`.ma`) file. |
| **2** | **Output (`.blend`)** | Automatically filled with the same name as your input file ending in `.blend`. Change it if you want to save somewhere else. |
| **3** | **Blender executable** | Automatically detected on Windows (`C:\Program Files\Blender Foundation\Blender*\blender.exe` or Steam), macOS, and Linux. If empty, click **Browse...** and select `blender.exe`. |
| **4** | **Textures (optional)** | Optional folder containing `.tga` / `.png` texture files to auto-link. Leave empty if you don't have separate textures. |
| **5** | **Options** | **Frame step**: `1` keeps every frame; **`2` uses half the RAM**. **Max frames**: safety cap (`20000` default; automatically increases step on huge scenes). **Include facial rig** works on Maya `.ma` files only. **Pack textures** embeds images inside the `.blend`. |
| **6** | **Convert to .blend** | Click to start the conversion! |

---

## 4. Wait for Conversion

![max2blend GUI converting with live logs](images/gui_step2_converting.png)

- Live logs stream directly inside the window.
- The progress bar animates while Blender runs in the background (so the window stays responsive).
- Click **Stop** anytime if you want to cancel.

---

## 5. Open Your `.blend` File

![max2blend GUI conversion complete](images/gui_step3_done.png)

- When you see `[OK] Saved: ...`, click **Open Output Folder** (**7**).
- Double-click the `.blend` file to open it in Blender.
- Press **Space** to play the animation!

---

## Troubleshooting

- **PC runs out of RAM or freezes:** Set **Frame step** to `2` (or `3`) and lower **Max frames** to `10000`.
- **Blender not auto-detected:** Click **Browse...** next to **Blender executable** and select `C:\Program Files\Blender Foundation\Blender X.X\blender.exe`. (Or right-click your Blender shortcut → **Properties** → copy the **Target** path.)
- **`Tkinter is not available` (Linux):** Install your distro's Tk package (e.g. `sudo pacman -S tk` on Arch, `sudo apt install python3-tk` on Ubuntu/Debian). On Windows and macOS, Tkinter is included with the standard Python installer.
- **No animation on a `LiveConstraint` `.ma` file:** Some `.ma` files rely on live Maya constraints instead of baked keyframes; use the `_Baked_` `.ma` version when available.

> *Note: The UI screenshots above are layout illustrations matching every control in `max2blend/gui.py`.*
