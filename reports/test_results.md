# Test results

## Early-warning behaviour

| Case | HR | SpO2 | Temp | Output | Confidence |
|---|---|---|---|---|---|
| Normal vitals | 75 | 98 | 36.8 | Normal | 100% |
| Mild abnormal | 110 | 93 | 37.5 | Caution | 99% |
| Severe abnormal | 130 | 88 | 38.5 | High-Risk | 100% |
| Bradycardia | 45 | 97 | 36.5 | High-Risk | 70% |
| Only SpO2 low | 75 | 85 | 36.7 | High-Risk | 99% |
| SpO2 boundary 95 | 75 | 95 | 36.8 | Normal | 91% |
| SpO2 boundary 94 | 75 | 94 | 36.8 | Caution | 90% |
| Temp boundary 37.2 | 75 | 98 | 37.2 | Normal | 85% |
| Temp boundary 37.3 | 75 | 98 | 37.3 | Normal | 54% |
| Invalid (HR 250, temp 20) | 250 | 97 | 20 | Rejected (invalid input) | - |

## Robustness to realistic sensor noise (HR +/-2 bpm, SpO2 +/-1 point, temp +/-0.2 C; 200 trials per case)

| Case | Prediction unchanged |
|---|---|
| Normal vitals (base: Normal) | 100% |
| Mild abnormal (base: Caution) | 100% |
| Severe abnormal (base: High-Risk) | 100% |
| Bradycardia (base: High-Risk) | 100% |
| Only SpO2 low (base: High-Risk) | 100% |

## Stress test: +/-3% of each value (200 trials per case)

| Case | Prediction unchanged |
|---|---|
| Normal vitals (base: Normal) | 70% |
| Mild abnormal (base: Caution) | 72% |
| Severe abnormal (base: High-Risk) | 100% |
| Bradycardia (base: High-Risk) | 100% |
| Only SpO2 low (base: High-Risk) | 100% |