import numpy as np

from avr_model import closed_loop, simulate_step
from config import PENALTY, TIME


def crossing_time(t, y, level):
    idx = np.where(y >= level)[0]
    if len(idx) == 0:
        return t[-1]
    i = idx[0]
    if i == 0:
        return t[0]
    return t[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1])


def compute_metrics(t, vt, v_ss):
    tr = crossing_time(t, vt, 0.9 * v_ss) - crossing_time(t, vt, 0.1 * v_ss)
    outside = np.where(np.abs(vt - v_ss) > 0.02 * abs(v_ss))[0]
    ts = 0.0 if len(outside) == 0 else t[min(outside[-1] + 1, len(t) - 1)]
    mp = max(0.0, (vt.max() - v_ss) / v_ss)
    return {
        "tr": float(tr),
        "ts": float(ts),
        "Mp": float(100.0 * mp),
        "Ess": float(abs(1.0 - vt[-1])),
        "Vss": float(v_ss),
        "Vmax": float(vt.max()),
        "ITAE": float(np.trapezoid(t * np.abs(1.0 - vt), t)),
    }


def gaing_wk(m, beta):
    return (1.0 - np.exp(-beta)) * (m["Mp"] / 100.0 + m["Ess"]) + np.exp(-beta) * (m["ts"] - m["tr"])


def objective_value(m, name):
    if name == "itae":
        return m["ITAE"]
    if name == "wk10":
        return gaing_wk(m, 1.0)
    return gaing_wk(m, 1.5)


def metrics_of(pid, params=None):
    vt = simulate_step(pid, params)
    if vt is None:
        return None
    num, den = closed_loop(pid, params)
    return compute_metrics(TIME, vt, num[-1] / den[-1])


def evaluate(pid, name, params=None):
    m = metrics_of(pid, params)
    if m is None:
        return PENALTY
    return float(objective_value(m, name))
