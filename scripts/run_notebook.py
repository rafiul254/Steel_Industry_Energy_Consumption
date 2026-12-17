"""Execute notebooks/pca.ipynb top to bottom and save it WITH outputs (needed for submission).

Usage:  python scripts/run_notebook.py
"""
import subprocess
import sys
from pathlib import Path

nb = Path(__file__).resolve().parents[1] / "notebooks" / "pca.ipynb"
cmd = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
       "--ExecutePreprocessor.timeout=3600", str(nb)]
print("Running:", " ".join(cmd))
sys.exit(subprocess.call(cmd, cwd=nb.parent))
