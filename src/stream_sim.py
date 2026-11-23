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
