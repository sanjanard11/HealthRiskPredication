import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import predict

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    ("Normal vitals", 75, 98, 36.8),
    ("Mild abnormal", 110, 93, 37.5),
    ("Severe abnormal", 130, 88, 38.5),
    ("Bradycardia", 45, 97, 36.5),
    ("Only SpO2 low", 75, 85, 36.7),
    ("SpO2 boundary 95", 75, 95, 36.8),
    ("SpO2 boundary 94", 75, 94, 36.8),
    ("Temp boundary 37.2", 75, 98, 37.2),
    ("Temp boundary 37.3", 75, 98, 37.3),
    ("Invalid (HR 250, temp 20)", 250, 97, 20),
]

lines = ["# Test results", "",
         "## Early-warning behaviour", "",
         "| Case | HR | SpO2 | Temp | Output | Confidence |",
         "|---|---|---|---|---|---|"]
for name, hr, sp, tp in CASES:
    r = predict(hr, sp, tp)
    if r["status"] == "invalid":
        out, conf = "Rejected (invalid input)", "-"
    else:
        out, conf = r["risk_label"], f"{r['confidence']:.0%}"
    lines.append(f"| {name} | {hr} | {sp} | {tp} | {out} | {conf} |")

# Robustness: add up to +/-3% random noise to each input
rng = np.random.default_rng(0)
lines += ["", "## Robustness to input noise (+/-3%, 200 trials per case)", "",
          "| Case | Prediction unchanged |", "|---|---|"]
for name, hr, sp, tp in CASES[:5]:
    base = predict(hr, sp, tp)["risk_label"]
    same = 0
    for _ in range(200):
        f = 1 + rng.uniform(-0.03, 0.03, 3)
        same += predict(hr * f[0], min(sp * f[1], 100), tp * f[2])["risk_label"] == base
    lines.append(f"| {name} (base: {base}) | {same / 200:.0%} |")

out = ROOT / "reports" / "test_results.md"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\nSaved to {out}")
