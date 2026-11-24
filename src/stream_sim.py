import numpy as np


def worsening_patient(n=20, seed=7):
    """Vitals drifting from healthy to a dangerous state, with small noise."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    hr = 74 + 62 * t + rng.normal(0, 2, n)
    sp = 98 - 11 * t + rng.normal(0, 0.5, n)
    tp = 36.6 + 2.0 * t + rng.normal(0, 0.1, n)
    return [{"heart_rate": round(float(a)), "spo2": round(float(b)),
             "temperature": round(float(c), 1)}
            for a, b, c in zip(hr, sp, tp)]


def scenario(kind, n=12, seed=0):
    """Demo patients for the monitoring dashboard."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    if kind == "stable":
        hr = 76 + rng.normal(0, 2, n)
        sp = 98 + rng.normal(0, 0.4, n)
        tp = 36.7 + rng.normal(0, 0.1, n)
    elif kind == "worsening":
        hr = 74 + 62 * t + rng.normal(0, 2, n)
        sp = 98 - 11 * t + rng.normal(0, 0.5, n)
        tp = 36.6 + 2.0 * t + rng.normal(0, 0.1, n)
    elif kind == "silent_hypoxia":
        hr = 80 + 12 * t + rng.normal(0, 2, n)
        sp = 98 - 9 * t + rng.normal(0, 0.4, n)
        tp = 36.8 + rng.normal(0, 0.1, n)
    elif kind == "fever":
        hr = 78 + 28 * t + rng.normal(0, 2, n)
        sp = 97 - 2 * t + rng.normal(0, 0.4, n)
        tp = 36.7 + 1.9 * t + rng.normal(0, 0.1, n)
    else:
        raise ValueError(kind)
    return [{"heart_rate": round(float(a)), "spo2": round(min(float(b), 100)),
             "temperature": round(float(c), 1)}
            for a, b, c in zip(hr, sp, tp)]
