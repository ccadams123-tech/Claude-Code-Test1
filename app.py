"""3D file analyzer entry point.

Usage:
    python app.py                              # GUI prompts for file/density/sections
    python app.py part.stp --density 7.85e-6   # CLI mode
    python app.py part.stp --density 7.85e-6 --sections 20 --no-viewer
    python app.py part.stp --density 7.85e-6 --save-report report.txt

Notes on units:
    STEP files are typically authored in millimeters. Pick a density that
    matches the file's units, e.g. for steel:
        kg / mm^3:  7.85e-6
        kg / m^3:   7850
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analyzer import analyze, format_report, load_step


def parse_args(argv):
    p = argparse.ArgumentParser(description="Analyze a STEP (.stp/.step) file.")
    p.add_argument("file", nargs="?", help="Path to .stp/.step file")
    p.add_argument("--density", type=float, help="Material density (mass per unit volume).")
    p.add_argument("--sections", type=int, default=10, help="Number of vertical sections (default 10).")
    p.add_argument("--no-viewer", action="store_true", help="Skip the 3D viewer.")
    p.add_argument("--save-report", type=str, help="Path to save the text report.")
    return p.parse_args(argv)


def prompt_inputs():
    import tkinter as tk
    from tkinter import filedialog, simpledialog

    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select STEP file",
        filetypes=[("STEP files", "*.stp *.step"), ("All files", "*.*")],
    )
    if not path:
        root.destroy()
        sys.exit(0)
    density = simpledialog.askfloat(
        "Density",
        "Material density (mass per unit volume).\n"
        "STEP files are usually in mm; use e.g. 7.85e-6 for steel in kg/mm^3.",
        minvalue=1e-12,
    )
    if density is None:
        root.destroy()
        sys.exit(0)
    n = simpledialog.askinteger(
        "Sections",
        "Number of vertical sections:",
        minvalue=1,
        initialvalue=10,
    )
    if n is None:
        root.destroy()
        sys.exit(0)
    root.destroy()
    return path, density, n


def main(argv):
    args = parse_args(argv)
    if args.file and args.density is not None:
        path, density, num = args.file, args.density, args.sections
    else:
        path, density, num = prompt_inputs()

    print(f"Analyzing: {path}")
    print(f"Density: {density}, sections: {num}")
    result = analyze(path, density, num)
    report = format_report(result)
    print(report)
    if args.save_report:
        Path(args.save_report).write_text(report)
        print(f"Report saved to {args.save_report}")

    if not args.no_viewer:
        try:
            from viewer import visualize

            shape = load_step(path)
            visualize(result, shape)
        except Exception as e:
            print(f"Viewer failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
