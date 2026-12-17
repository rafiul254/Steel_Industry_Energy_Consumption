"""Quick end-to-end check of the Flask app.  Run:  python tests/smoke_test.py"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app  # noqa: E402

GOOD = {"Lagging_Reactive_kVarh": "12.5", "Leading_Reactive_kVarh": "0", "Lagging_PF": "88",
        "Leading_PF": "100", "NSM": "45000", "Hour": "12", "Month": "6",
        "Day_of_week": "Wednesday", "Load_Type": "Medium_Load"}

c = app.test_client()
for path in ("/", "/dashboard", "/predict"):
    assert c.get(path).status_code == 200, path
r = c.post("/predict", data=GOOD)
m = re.search(r'id="prediction">([\d.]+)<', r.get_data(as_text=True))
assert m, "no prediction in response"
print("OK - prediction:", m.group(1), "kWh")

bad = c.post("/predict", data={**GOOD, "Lagging_PF": "abc"})
assert "please enter a number" in bad.get_data(as_text=True)
bad = c.post("/predict", data={**GOOD, "Hour": "30"})
assert "must be between" in bad.get_data(as_text=True)
print("OK - validation works")
