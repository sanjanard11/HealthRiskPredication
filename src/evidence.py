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


def main():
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

    rng = np.random.default_rng(0)

    # Realistic sensor noise (absolute values)
    scale = np.array([2, 1, 0.2])
    lines += ["", "## Robustness to realistic sensor noise "
              "(HR +/-2 bpm, SpO2 +/-1 point, temp +/-0.2 C; 200 trials per case)", "",
              "| Case | Prediction unchanged |", "|---|---|"]
    for name, hr, sp, tp in CASES[:5]:
        base = predict(hr, sp, tp)["risk_label"]
        same = 0
        for _ in range(200):
            d = rng.uniform(-1, 1, 3) * scale
            same += predict(hr + d[0], min(sp + d[1], 100), tp + d[2])["risk_label"] == base
        lines.append(f"| {name} (base: {base}) | {same / 200:.0%} |")

    # Harsher stress test (relative values)
    lines += ["", "## Stress test: +/-3% of each value (200 trials per case)", "",
              "| Case | Prediction unchanged |", "|---|---|"]
    for name, hr, sp, tp in CASES[:5]:
        base = predict(hr, sp, tp)["risk_label"]
        same = 0
        for _ in range(200):
            f = 1 + rng.uniform(-0.03, 0.03, 3)
            same += predict(hr * f[0], min(sp * f[1], 100), tp * f[2])["risk_label"] == base
        lines.append(f"| {name} (base: {base}) | {same / 200:.0%} |")

    text = "\n".join(lines)
    out_path = ROOT / "reports" / "test_results.md"
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
