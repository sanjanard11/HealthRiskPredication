from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 3000
LABELS = {0: "Normal", 1: "Caution", 2: "High-Risk"}
ROOT = Path(__file__).resolve().parents[1]


def draw(n, p_abnormal, normal, abnormal):
    """Draw from the abnormal distribution with prob p_abnormal, else normal."""
    use_abn = rng.random(n) < p_abnormal
    return np.where(use_abn, abnormal(n), normal(n))


def make_class(c, n):
    normal_hr = lambda k: rng.normal(76, 10, k)
    normal_sp = lambda k: rng.normal(97.5, 1.2, k)
    normal_tp = lambda k: rng.normal(36.7, 0.3, k)

    if c == 0:
        hr, sp, tp = normal_hr(n), normal_sp(n), normal_tp(n)

    elif c == 1:
        def abn_hr_caution(k):
            high = rng.random(k) < 0.7
            low = np.clip(rng.normal(55, 2.5, k), 50, 59)   # mild bradycardia
            return np.where(high, rng.normal(104, 12, k), low)
        hr = draw(n, 0.65, normal_hr, abn_hr_caution)
        sp = draw(n, 0.65, normal_sp, lambda k: rng.normal(93.2, 1.5, k))
        tp = draw(n, 0.65, normal_tp, lambda k: rng.normal(37.6, 0.35, k))

    else:
        def abn_hr(k):
            tachy = rng.random(k) < 0.6
            return np.where(tachy, rng.normal(132, 14, k), rng.normal(43, 4, k))
        hr = draw(n, 0.75, normal_hr, abn_hr)
        sp = draw(n, 0.75, normal_sp, lambda k: rng.normal(87, 4, k))
        tp = draw(n, 0.75, normal_tp, lambda k: rng.normal(38.5, 0.8, k))

    age = rng.integers(18, 86, n)
    return pd.DataFrame({
        "heart_rate": hr, "spo2": sp, "temperature": tp, "age": age,
        "risk_label": c,
    })


def main():
    counts = {0: int(N * 0.60), 1: int(N * 0.25), 2: int(N * 0.15)}
    df = pd.concat([make_class(c, n) for c, n in counts.items()], ignore_index=True)

    # physical limits of real sensors
    df["heart_rate"] = df["heart_rate"].clip(30, 220).round(0)
    df["spo2"] = df["spo2"].clip(70, 100).round(0)
    df["temperature"] = df["temperature"].clip(34, 42).round(1)

    # label noise: 3% of labels shift to a neighbouring class
    flip = rng.random(len(df)) < 0.03
    shift = rng.choice([-1, 1], len(df))
    df.loc[flip, "risk_label"] = (df.loc[flip, "risk_label"] + shift[flip]).clip(0, 2)

    # dirty data for the preprocessing tests: ~1% missing, ~0.5% impossible
    for col in ["heart_rate", "spo2", "temperature"]:
        df.loc[rng.random(len(df)) < 0.01, col] = np.nan
    bad = rng.choice(len(df), 15, replace=False)
    df.loc[bad[:5], "heart_rate"] = 400
    df.loc[bad[5:10], "spo2"] = 150
    df.loc[bad[10:], "temperature"] = 20

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    out = ROOT / "data" / "raw" / "vitals.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    print(df["risk_label"].map(LABELS).value_counts())


if __name__ == "__main__":
    main()
