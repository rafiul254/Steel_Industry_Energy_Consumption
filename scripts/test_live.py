"""Send 3 different inputs to the LIVE /predict route and record the predictions.

Usage:  python scripts/test_live.py https://your-app.onrender.com
Writes reports/live_test_results.md and fills the section in reports/final_report.md.
"""
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCENARIOS = [
    ("Sunday night, light load", {
        "Lagging_Reactive_kVarh": 2.9, "Leading_Reactive_kVarh": 0, "Lagging_PF": 73.0, "Leading_PF": 100,
        "NSM": 900, "Hour": 0, "Month": 1, "Day_of_week": "Sunday", "Load_Type": "Light_Load"}),
    ("Wednesday midday, medium load", {
        "Lagging_Reactive_kVarh": 12.0, "Leading_Reactive_kVarh": 0, "Lagging_PF": 85.0, "Leading_PF": 100,
        "NSM": 43200, "Hour": 12, "Month": 6, "Day_of_week": "Wednesday", "Load_Type": "Medium_Load"}),
    ("Thursday afternoon, maximum load", {
        "Lagging_Reactive_kVarh": 25.0, "Leading_Reactive_kVarh": 0, "Lagging_PF": 92.0, "Leading_PF": 100,
        "NSM": 54000, "Hour": 15, "Month": 9, "Day_of_week": "Thursday", "Load_Type": "Maximum_Load"}),
]


def post(url, data, timeout=120):
    body = urllib.parse.urlencode(data).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=timeout) as r:
        return r.read().decode()


def main(base):
    base = base.rstrip("/")
    for attempt in range(4):  # free hosts sleep; the first request can take ~1 min
        try:
            urllib.request.urlopen(base + "/health", timeout=120).read()
            break
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"waiting for the app to wake up ({exc}) ...")
            time.sleep(10)
    rows = []
    for i, (name, data) in enumerate(SCENARIOS, 1):
        html = post(base + "/predict", data)
        m = re.search(r'id="prediction">([\d.]+)<', html)
        if not m:
            sys.exit(f"No prediction found for scenario {i}; response started with: {html[:200]!r}")
        pred = m.group(1)
        print(f"{i}. {name}: {pred} kWh")
        inputs = ", ".join(f"{k}={v}" for k, v in data.items())
        rows.append(f"| {i} | {name} | {inputs} | **{pred}** |")

    table = ("| # | Scenario | Inputs | Predicted Usage (kWh) |\n|---|---|---|---|\n" + "\n".join(rows)
             + f"\n\nLive URL: {base} · tested on {date.today().isoformat()}")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "live_test_results.md").write_text("# Live /predict tests\n\n" + table + "\n", encoding="utf-8")

    final = ROOT / "reports" / "final_report.md"
    if final.exists():
        text = final.read_text(encoding="utf-8")
        new = re.sub(r"<!-- LIVE_TESTS_START -->.*?<!-- LIVE_TESTS_END -->",
                     lambda _: f"<!-- LIVE_TESTS_START -->\n{table}\n<!-- LIVE_TESTS_END -->", text, flags=re.S)
        final.write_text(new, encoding="utf-8")
        print("Updated reports/final_report.md")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
