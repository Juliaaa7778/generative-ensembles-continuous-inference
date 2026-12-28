"""Backward-compatible entry point for the current paper figure renderer."""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "scripts" / "render_paper_figures.py"), run_name="__main__")
