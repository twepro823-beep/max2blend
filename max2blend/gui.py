"""Simple Tkinter GUI for max2blend (zero external dependencies)."""

from __future__ import annotations

import glob
import os
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, Optional


def find_blender() -> Optional[str]:
    """Auto-detect a Blender executable across Windows, macOS, and Linux."""
    found = shutil.which("blender")
    if found:
        return found

    candidates: List[str] = []
    if sys.platform == "win32":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        pf_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        candidates.extend(
            sorted(
                glob.glob(os.path.join(program_files, "Blender Foundation", "Blender*", "blender.exe")),
                reverse=True,
            )
        )
        candidates.append(
            os.path.join(pf_x86, "Steam", "steamapps", "common", "Blender", "blender.exe")
        )
        candidates.append(
            os.path.join(program_files, "Steam", "steamapps", "common", "Blender", "blender.exe")
        )
    elif sys.platform == "darwin":
        candidates.append("/Applications/Blender.app/Contents/MacOS/Blender")
    else:
        candidates.extend(["/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender"])

    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def build_convert_command(
    input_path: str,
    output_path: str,
    blender_path: str,
    textures_dir: str = "",
    sample_step: int = 1,
    max_frames: int = 20000,
    facial_rig: bool = False,
    pack_textures: bool = True,
) -> List[str]:
    """Build the subprocess command line for converting a .max or .ma file."""
    cmd = [
        sys.executable,
        "-m",
        "max2blend.cli",
        "convert",
        input_path,
        "-o",
        output_path,
        "--blender",
        blender_path,
        "--sample-step",
        str(max(1, sample_step)),
        "--max-frames",
        str(max(1, max_frames)),
    ]
    if textures_dir.strip():
        cmd += ["--textures-dir", textures_dir.strip()]
    if facial_rig and input_path.lower().endswith(".ma"):
        cmd += ["--facial-rig"]
    if not pack_textures:
        cmd += ["--no-pack"]
    return cmd


def _open_folder(folder: str) -> None:
    if not folder or not os.path.isdir(folder):
        return
    try:
        if sys.platform == "win32":
            os.startfile(folder)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])
    except OSError:
        pass


def launch_gui() -> int:
    """Launch the Tkinter GUI window."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, scrolledtext, ttk
    except ImportError as exc:
        print(f"Error: Tkinter is not available in this Python installation: {exc}", file=sys.stderr)
        return 1

    root = tk.Tk()
    root.title("max2blend — .max / .ma to Blender")
    root.geometry("760x560")
    root.minsize(640, 480)

    input_var = tk.StringVar()
    output_var = tk.StringVar()
    blender_var = tk.StringVar(value=find_blender() or "")
    textures_var = tk.StringVar()
    step_var = tk.StringVar(value="1")
    max_frames_var = tk.StringVar(value="20000")
    facial_var = tk.BooleanVar(value=False)
    pack_var = tk.BooleanVar(value=True)
    status_var = tk.StringVar(value="Ready.")

    log_queue: "queue.Queue[tuple[str, object]]" = queue.Queue()
    proc_holder: List[Optional[subprocess.Popen]] = [None]
    is_running = [False]

    def append_log(text: str) -> None:
        log_box.configure(state="normal")
        log_box.insert("end", text)
        log_box.see("end")
        log_box.configure(state="disabled")

    def pick_input() -> None:
        path = filedialog.askopenfilename(
            title="Select .max or .ma file",
            filetypes=[
                ("3ds Max / Maya ASCII", "*.max *.ma"),
                ("3ds Max scenes", "*.max"),
                ("Maya ASCII scenes", "*.ma"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        input_var.set(path)
        if not output_var.get().strip():
            out_guess = str(Path(path).with_suffix(".blend"))
            output_var.set(out_guess)
        if path.lower().endswith(".ma"):
            facial_chk.configure(state="normal")
        else:
            facial_var.set(False)
            facial_chk.configure(state="disabled")

    def pick_output() -> None:
        initial = Path(output_var.get().strip()).name if output_var.get().strip() else "output.blend"
        path = filedialog.asksaveasfilename(
            title="Save Blender file as",
            defaultextension=".blend",
            initialfile=initial,
            filetypes=[("Blender files", "*.blend"), ("All files", "*.*")],
        )
        if path:
            output_var.set(path)

    def pick_blender() -> None:
        ft = [("Blender executable", "blender.exe"), ("Executables", "*.exe"), ("All files", "*.*")]
        if sys.platform != "win32":
            ft = [("All files", "*")]
        path = filedialog.askopenfilename(title="Locate Blender executable", filetypes=ft)
        if path:
            blender_var.set(path)

    def pick_textures() -> None:
        path = filedialog.askdirectory(title="Select optional textures folder")
        if path:
            textures_var.set(path)

    def set_running(running: bool) -> None:
        is_running[0] = running
        convert_btn.configure(state="disabled" if running else "normal")
        stop_btn.configure(state="normal" if running else "disabled")
        if running:
            progress.start(12)
        else:
            progress.stop()

    def stop_conversion() -> None:
        p = proc_holder[0]
        if p is not None and p.poll() is None:
            status_var.set("Stopping...")
            try:
                p.terminate()
            except OSError:
                pass

    def open_output_dir() -> None:
        out = output_var.get().strip()
        if out:
            _open_folder(os.path.dirname(os.path.abspath(out)))

    def start_conversion() -> None:
        if is_running[0]:
            return
        in_path = input_var.get().strip().strip('"')
        out_path = output_var.get().strip().strip('"')
        bl_path = blender_var.get().strip().strip('"')
        tex_path = textures_var.get().strip().strip('"')

        if not in_path or not os.path.isfile(in_path):
            messagebox.showerror("Missing input file", "Please pick a valid .max or .ma file.")
            return
        if not out_path:
            messagebox.showerror("Missing output file", "Please choose where to save the .blend file.")
            return
        if not out_path.lower().endswith(".blend"):
            out_path += ".blend"
            output_var.set(out_path)
        if not bl_path or not os.path.isfile(bl_path):
            messagebox.showerror(
                "Blender not found",
                "Please select your Blender executable (e.g. C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe).",
            )
            return
        if tex_path and not os.path.isdir(tex_path):
            messagebox.showerror("Invalid textures folder", "The selected textures folder does not exist.")
            return

        try:
            step = int(step_var.get().strip())
            max_frames = int(max_frames_var.get().strip())
            if step < 1 or max_frames < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid options", "Frame step and Max frames must be positive whole numbers.")
            return

        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        cmd = build_convert_command(
            input_path=in_path,
            output_path=out_path,
            blender_path=bl_path,
            textures_dir=tex_path,
            sample_step=step,
            max_frames=max_frames,
            facial_rig=facial_var.get(),
            pack_textures=pack_var.get(),
        )

        log_box.configure(state="normal")
        log_box.delete("1.0", "end")
        log_box.configure(state="disabled")
        append_log(f"Input:   {in_path}\nOutput:  {out_path}\nBlender: {bl_path}\n\n")
        status_var.set("Converting...")
        open_btn.configure(state="disabled")
        set_running(True)

        def worker() -> None:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            try:
                p = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    bufsize=1,
                    env=env,
                    creationflags=creationflags,
                )
                proc_holder[0] = p
                assert p.stdout is not None
                for line in p.stdout:
                    log_queue.put(("log", line))
                rc = p.wait()
            except Exception as exc:
                log_queue.put(("log", f"\nError starting conversion: {exc}\n"))
                rc = 1
            finally:
                proc_holder[0] = None
            log_queue.put(("done", (rc, out_path)))

        threading.Thread(target=worker, daemon=True).start()

    def poll_queue() -> None:
        try:
            while True:
                kind, payload = log_queue.get_nowait()
                if kind == "log":
                    append_log(str(payload))
                elif kind == "done":
                    rc, out_path = payload  # type: ignore[misc]
                    set_running(False)
                    if rc == 0 and os.path.isfile(str(out_path)):
                        size_mb = os.path.getsize(str(out_path)) / (1024 * 1024)
                        status_var.set(f"Done! Saved ({size_mb:.1f} MB)")
                        open_btn.configure(state="normal")
                        append_log(f"\n[OK] Saved: {out_path} ({size_mb:.1f} MB)\n")
                        messagebox.showinfo("Conversion complete", f"Saved to:\n{out_path}\n({size_mb:.1f} MB)")
                    else:
                        status_var.set(f"Failed (exit code {rc})")
                        append_log(f"\n[FAILED] Exit code {rc}\n")
        except queue.Empty:
            pass
        root.after(80, poll_queue)

    # Layout
    main = ttk.Frame(root, padding=12)
    main.pack(fill="both", expand=True)
    main.columnconfigure(1, weight=1)
    main.rowconfigure(6, weight=1)

    def add_path_row(row: int, label: str, var: tk.StringVar, browse_cmd) -> None:
        ttk.Label(main, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Entry(main, textvariable=var).grid(row=row, column=1, sticky="ew", pady=4)
        ttk.Button(main, text="Browse...", command=browse_cmd, width=10).grid(
            row=row, column=2, sticky="e", padx=(8, 0), pady=4
        )

    add_path_row(0, "Input (.max / .ma):", input_var, pick_input)
    add_path_row(1, "Output (.blend):", output_var, pick_output)
    add_path_row(2, "Blender executable:", blender_var, pick_blender)
    add_path_row(3, "Textures (optional):", textures_var, pick_textures)

    opts = ttk.LabelFrame(main, text="Options", padding=8)
    opts.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(10, 8))

    ttk.Label(opts, text="Frame step:").grid(row=0, column=0, sticky="w")
    step_spin = ttk.Spinbox(opts, from_=1, to=10, textvariable=step_var, width=5)
    step_spin.grid(row=0, column=1, sticky="w", padx=(4, 16))
    ttk.Label(opts, text="(2 = half RAM)").grid(row=0, column=2, sticky="w", padx=(0, 20))

    ttk.Label(opts, text="Max frames:").grid(row=0, column=3, sticky="w")
    ttk.Entry(opts, textvariable=max_frames_var, width=8).grid(row=0, column=4, sticky="w", padx=(4, 0))

    facial_chk = ttk.Checkbutton(opts, text="Include facial rig (Maya .ma only)", variable=facial_var)
    facial_chk.grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0))
    facial_chk.configure(state="disabled")

    pack_chk = ttk.Checkbutton(opts, text="Pack textures into .blend", variable=pack_var)
    pack_chk.grid(row=1, column=3, columnspan=2, sticky="w", pady=(8, 0))

    btn_bar = ttk.Frame(main)
    btn_bar.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(0, 8))
    btn_bar.columnconfigure(3, weight=1)

    convert_btn = ttk.Button(btn_bar, text="Convert to .blend", command=start_conversion)
    convert_btn.grid(row=0, column=0, padx=(0, 6))

    stop_btn = ttk.Button(btn_bar, text="Stop", command=stop_conversion, state="disabled")
    stop_btn.grid(row=0, column=1, padx=(0, 6))

    open_btn = ttk.Button(btn_bar, text="Open Output Folder", command=open_output_dir, state="disabled")
    open_btn.grid(row=0, column=2, padx=(0, 10))

    progress = ttk.Progressbar(btn_bar, mode="indeterminate")
    progress.grid(row=0, column=3, sticky="ew")

    log_box = scrolledtext.ScrolledText(main, height=14, state="disabled", wrap="word")
    log_box.grid(row=6, column=0, columnspan=3, sticky="nsew")

    status_lbl = ttk.Label(main, textvariable=status_var, anchor="w")
    status_lbl.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(6, 0))

    if not blender_var.get():
        append_log("Note: Blender was not auto-detected. Click 'Browse...' next to 'Blender executable'.\n")
    else:
        append_log(f"Auto-detected Blender: {blender_var.get()}\n")

    root.after(80, poll_queue)
    root.mainloop()
    return 0


def main() -> int:
    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main())
