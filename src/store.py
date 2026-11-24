import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "monitoring.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    heart_rate REAL, spo2 REAL, temperature REAL, age INTEGER,
    risk_class INTEGER, risk_label TEXT, confidence REAL, override INTEGER
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    kind TEXT, level TEXT, message TEXT,
    acknowledged INTEGER DEFAULT 0
);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


def _run(sql, params=(), fetch=False):
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as con:
        con.row_factory = sqlite3.Row
        con.executescript(SCHEMA)
        cur = con.execute(sql, params)
        rows = [dict(r) for r in cur.fetchall()] if fetch else None
        con.commit()
    return rows


def add_reading(pid, hr, spo2, temp, age, res, ts=None):
    _run("INSERT INTO readings (patient_id, ts, heart_rate, spo2, temperature, age,"
         " risk_class, risk_label, confidence, override) VALUES (?,?,?,?,?,?,?,?,?,?)",
         (pid, ts or now(), hr, spo2, temp, age, res["risk_class"],
          res["risk_label"], res["confidence"], int(res.get("safety_override", False))))


def add_alert(pid, kind, level, message, ts=None):
    _run("INSERT INTO alerts (patient_id, ts, kind, level, message) VALUES (?,?,?,?,?)",
         (pid, ts or now(), kind, level, message))


def get_history(pid):
    return _run("SELECT * FROM readings WHERE patient_id=? ORDER BY id", (pid,), fetch=True)


def list_patients():
    return _run("SELECT r.* FROM readings r JOIN "
                "(SELECT patient_id, MAX(id) AS mid FROM readings GROUP BY patient_id) m "
                "ON r.id = m.mid", fetch=True)


def open_alert_counts():
    rows = _run("SELECT patient_id, COUNT(*) AS n FROM alerts "
                "WHERE acknowledged=0 GROUP BY patient_id", fetch=True)
    return {r["patient_id"]: r["n"] for r in rows}


def get_alerts(pid=None, only_open=False):
    sql, params = "SELECT * FROM alerts WHERE 1=1", []
    if pid:
        sql += " AND patient_id=?"
        params.append(pid)
    if only_open:
        sql += " AND acknowledged=0"
    return _run(sql + " ORDER BY id DESC", tuple(params), fetch=True)


def acknowledge(alert_id):
    _run("UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,))


def reset():
    _run("DELETE FROM readings")
    _run("DELETE FROM alerts")

def scenario(kind, n=12, seed=0):
    """Demo patients for the monitoring dashboard."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    if kind == "stable":
        hr, sp, tp = 76 + rng.normal(0, 2, n), 98 + rng.normal(0, .4, n), 36.7 + rng.normal(0, .1, n)
    elif kind == "worsening":
        hr, sp, tp = 74 + 62 * t + rng.normal(0, 2, n), 98 - 11 * t + rng.normal(0, .5, n), 36.6 + 2 * t + rng.normal(0, .1, n)
    elif kind == "silent_hypoxia":
        hr, sp, tp = 80 + 12 * t + rng.normal(0, 2, n), 98 - 9 * t + rng.normal(0, .4, n), 36.8 + rng.normal(0, .1, n)
    elif kind == "fever":
        hr, sp, tp = 78 + 28 * t + rng.normal(0, 2, n), 97 - 2 * t + rng.normal(0, .4, n), 36.7 + 1.9 * t + rng.normal(0, .1, n)
    else:
        raise ValueError(kind)
    return [{"heart_rate": round(float(a)), "spo2": round(min(float(b), 100)),
             "temperature": round(float(c), 1)} for a, b, c in zip(hr, sp, tp)]
