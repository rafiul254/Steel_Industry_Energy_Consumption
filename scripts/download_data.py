"""Download the UCI Steel Industry Energy Consumption dataset into data/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from steel_utils import DATA_PATH, ensure_data  # noqa: E402

path = ensure_data()
print("Dataset ready:", path, f"({path.stat().st_size / 1024:.0f} KB)")
