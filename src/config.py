from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "output" / "data"
FIGURES_DIR = ROOT_DIR / "output" / "figures"

AVR = {
    "KA": 10.0, "TA": 0.1,
    "KE": 1.0, "TE": 0.4,
    "KG": 1.0, "TG": 1.0,
    "KS": 1.0, "TS": 0.01,
}

LB = np.array([0.001, 0.001, 0.001])
UB = np.array([1.5, 1.0, 1.0])

T_END = 10.0
DT = 0.01
TIME = np.linspace(0.0, T_END, int(round(T_END / DT)) + 1)

N_AGENTS = 30
N_ITERS = 50
N_RUNS = 20
PENALTY = 1e6

PSO_W_MAX = 0.9
PSO_W_MIN = 0.4
PSO_C1 = 2.0
PSO_C2 = 2.0
PSO_VMAX_RATIO = 0.2

OBJECTIVES = ["itae", "wk10", "wk15"]
OBJECTIVE_LABELS = {"itae": "ITAE", "wk10": "W(K) β=1,0", "wk15": "W(K) β=1,5"}

POP_SETTINGS = [(10, 150), (30, 50), (50, 30)]

DIST_TIME = 4.0
DIST_STEPS = [0.20, -0.20]
SENS_PARAMS = ["TA", "TE", "TG", "TS"]
SENS_DELTAS = [-0.50, -0.25, 0.25, 0.50]

LITERATURE = {
    "Gaing 2004 PSO β=1,0": [0.6570, 0.5389, 0.2458],
    "Gaing 2004 PSO β=1,5": [0.6254, 0.4577, 0.2187],
    "Rais 2022 PSO-ITAE": [0.7027, 0.5471, 0.37852],
    "Rais 2022 HCO-ITAE": [0.5900, 0.4200, 0.2000],
    "Kar 2025 GWO-ITAE": [0.65817, 0.40099, 0.067315],
}

RAIS_NO_PID = {"tr": 0.261, "ts": 6.99, "Mp": 65.7, "Vss": 10.0 / 11.0}
