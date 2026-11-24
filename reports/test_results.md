# Test results

## Early-warning behaviour

| Case | HR | SpO2 | Temp | Output | Confidence |
|---|---|---|---|---|---|
| Normal vitals | 75 | 98 | 36.8 | Normal | 98% |
| Mild abnormal | 110 | 93 | 37.5 | Caution | 96% |
| Severe abnormal | 130 | 88 | 38.5 | High-Risk | 100% |
| Bradycardia | 45 | 97 | 36.5 | High-Risk | 76% |
| Only SpO2 low | 75 | 85 | 36.7 | High-Risk | 97% |
| SpO2 boundary 95 | 75 | 95 | 36.8 | Normal | 74% |
| SpO2 boundary 94 | 75 | 94 | 36.8 | Caution | 74% |
| Temp boundary 37.2 | 75 | 98 | 37.2 | Caution | 50% |
| Temp boundary 37.3 | 75 | 98 | 37.3 | Caution | 76% |
| Invalid (HR 250, temp 20) | 250 | 97 | 20 | Rejected (invalid input) | - |

## Robustness to input noise (+/-3%, 200 trials per case)

| Case | Prediction unchanged |
|---|---|
| Normal vitals (base: Normal) | 70% |
| Mild abnormal (base: Caution) | 94% |
| Severe abnormal (base: High-Risk) | 100% |
| Bradycardia (base: High-Risk) | 80% |
| Only SpO2 low (base: High-Risk) | 100% |