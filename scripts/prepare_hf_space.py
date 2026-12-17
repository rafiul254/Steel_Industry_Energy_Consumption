"""Copy only what the app needs into hf_space/ (for upload to a Hugging Face Space).

Usage:  python scripts/prepare_hf_space.py
Then:   hf upload YOUR_USERNAME/YOUR_SPACE_NAME hf_space . --repo-type space
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hf_space"
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()

for f in ["app.py", "steel_utils.py", "model.joblib", "requirements.txt", "Dockerfile"]:
    shutil.copy2(ROOT / f, OUT / f)
for d in ["templates", "static", "artifacts"]:
    shutil.copytree(ROOT / d, OUT / d, ignore=shutil.ignore_patterns(".gitkeep", "__pycache__"))
shutil.copy2(ROOT / "deploy" / "hf_space_README.md", OUT / "README.md")

size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1024 / 1024
print(f"hf_space/ ready ({size:.1f} MB):")
for p in sorted(OUT.rglob("*")):
    if p.is_file():
        print("  ", p.relative_to(OUT))
