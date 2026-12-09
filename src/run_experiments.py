import json

import numpy as np
from scipy.stats import mannwhitneyu

from avr_model import damping_ratios, frequency_analysis, is_stable, poles_of, simulate_disturbance, ziegler_nichols
from config import (AVR, DATA_DIR, DIST_STEPS, DIST_TIME, LB, LITERATURE, N_AGENTS, N_ITERS, N_RUNS,
                    OBJECTIVES, POP_SETTINGS, RAIS_NO_PID, SENS_DELTAS, SENS_PARAMS, TIME, UB)
from objectives import evaluate, metrics_of, objective_value
from optimizers import gwo, pso


def save_json(name, data):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)


def sphere(x):
    return float(np.sum(x ** 2))


def sanity_check():
    m = metrics_of(None)
    model_ok = (abs(m["Vss"] - RAIS_NO_PID["Vss"]) < 1e-4 and abs(m["Mp"] - RAIS_NO_PID["Mp"]) < 1.0
                and abs(m["ts"] - RAIS_NO_PID["ts"]) < 0.1 and abs(m["tr"] - RAIS_NO_PID["tr"]) < 0.01)
    literature = {name: is_stable(pid) for name, pid in LITERATURE.items()}

    lb, ub = -5.0 * np.ones(3), 5.0 * np.ones(3)
    g1 = gwo(sphere, lb, ub, 30, 50, 7, record=True)
    g2 = gwo(sphere, lb, ub, 30, 50, 7)
    p1 = pso(sphere, lb, ub, 30, 50, 7)
    p2 = pso(sphere, lb, ub, 30, 50, 7)
    avr_g = [gwo(lambda k: evaluate(k, "itae"), LB, UB, 10, 5, 3)["best"] for _ in range(2)]
    avr_p = [pso(lambda k: evaluate(k, "itae"), LB, UB, 10, 5, 3)["best"] for _ in range(2)]
    pop = np.array(g1["population"])

    checks = {
        "model_no_pid_match_rais": bool(model_ok),
        "literature_all_stable": all(literature.values()),
        "gwo_deterministic": g1["curve"] == g2["curve"] and avr_g[0] == avr_g[1],
        "pso_deterministic": p1["curve"] == p2["curve"] and avr_p[0] == avr_p[1],
        "gwo_within_bounds": bool(np.all(pop >= lb) and np.all(pop <= ub)),
        "budget_equal": g1["evals"] == p1["evals"] == 1500,
        "gwo_sphere_converge": g1["score"] < 1e-3,
        "pso_sphere_converge": p1["score"] < 1e-3,
    }
    result = {"no_pid": m, "rais_table2": RAIS_NO_PID, "literature_stable": literature,
              "sphere_best": {"gwo": g1["score"], "pso": p1["score"]}, "checks": checks}
    save_json("sanity.json", result)
    for key, value in checks.items():
        print(f"  {key}: {value}")
    print(f"  tanpa PID: Vss={m['Vss']:.4f} tr={m['tr']:.3f} ts={m['ts']:.2f} Mp={m['Mp']:.1f}%")
    if not all(checks.values()):
        raise SystemExit("Sanity check gagal")


def run_many(method, name, n_agents, n_iters):
    runs = []
    for seed in range(N_RUNS):
        r = method(lambda k: evaluate(k, name), LB, UB, n_agents, n_iters, seed)
        r["seed"] = seed
        r["metrics"] = metrics_of(r["best"])
        runs.append(r)
    scores = [r["score"] for r in runs]
    print(f"  {method.__name__} {name} N={n_agents}: median={np.median(scores):.5f} min={np.min(scores):.5f}")
    return runs


def best_run(runs):
    return min(runs, key=lambda r: r["score"])


def median_run(runs):
    order = np.argsort([r["score"] for r in runs])
    return runs[order[len(runs) // 2]]


def median_metrics(runs):
    keys = ["Mp", "tr", "ts", "Ess", "ITAE"]
    return {k: float(np.median([r["metrics"][k] for r in runs])) for k in keys}


def select_objective(exp1):
    medians = {name: median_metrics(runs) for name, runs in exp1.items()}
    eligible = [name for name in OBJECTIVES if medians[name]["Mp"] <= 5.0]
    if eligible:
        chosen = min(eligible, key=lambda n: (medians[n]["ts"], medians[n]["Mp"]))
    else:
        chosen = min(OBJECTIVES, key=lambda n: medians[n]["Mp"])
    return chosen, medians


def experiment_1():
    exp1 = {name: run_many(gwo, name, N_AGENTS, N_ITERS) for name in OBJECTIVES}
    chosen, medians = select_objective(exp1)
    save_json("exp1_objektif.json", {"runs": exp1, "median_metrics": medians,
                                     "selection_rule": "Mp <= 5%, lalu median ts terkecil", "chosen": chosen})
    print(f"  fungsi objektif terpilih: {chosen}")
    return exp1, chosen


def controller_summary(label, pid, chosen):
    m = metrics_of(pid)
    return {
        "label": label,
        "pid": None if pid is None else [float(v) for v in pid],
        "stable": m is not None,
        "metrics": m,
        "objective": None if m is None or pid is None else float(objective_value(m, chosen)),
    }


def experiment_2(exp1, chosen):
    gwo_runs = exp1[chosen]
    pso_runs = run_many(pso, chosen, N_AGENTS, N_ITERS)
    gwo_scores = [r["score"] for r in gwo_runs]
    pso_scores = [r["score"] for r in pso_runs]
    test = mannwhitneyu(gwo_scores, pso_scores, alternative="two-sided")
    zn = ziegler_nichols()

    controllers = [
        controller_summary("Tanpa PID", None, chosen),
        controller_summary("Ziegler-Nichols", zn["pid"], chosen),
        controller_summary("GWO-PID", best_run(gwo_runs)["best"], chosen),
        controller_summary("PSO-PID", best_run(pso_runs)["best"], chosen),
    ]
    controllers += [controller_summary(name, pid, chosen) for name, pid in LITERATURE.items()]

    data = {
        "chosen": chosen,
        "ziegler_nichols": zn,
        "gwo_runs": gwo_runs,
        "pso_runs": pso_runs,
        "mannwhitney": {"U": float(test.statistic), "p": float(test.pvalue)},
        "controllers": controllers,
    }
    save_json("exp2_benchmark.json", data)
    print(f"  Mann-Whitney U={test.statistic:.1f} p={test.pvalue:.4g}")
    return data


def experiment_3(exp1, chosen):
    pop_runs = {}
    for n_agents, n_iters in POP_SETTINGS:
        if n_agents == N_AGENTS:
            pop_runs[str(n_agents)] = exp1[chosen]
        else:
            pop_runs[str(n_agents)] = run_many(gwo, chosen, n_agents, n_iters)

    seed = median_run(exp1[chosen])["seed"]
    trace = gwo(lambda k: evaluate(k, chosen), LB, UB, N_AGENTS, N_ITERS, seed, record=True)
    trace["seed"] = seed
    summary = {
        n: {"iters": dict(POP_SETTINGS)[int(n)], "scores": [r["score"] for r in runs],
            "times": [r["time"] for r in runs]}
        for n, runs in pop_runs.items()
    }
    save_json("exp3_populasi.json", {"chosen": chosen, "population_sizes": summary, "trajectory": trace})
    print(f"  lintasan serigala dari seed {seed}")


def disturbance_metrics(pid, magnitude):
    vt = simulate_disturbance(pid, magnitude, DIST_TIME)
    v_ref = metrics_of(pid)["Vss"]
    mask = TIME >= DIST_TIME - 1e-9
    t_post, dev = TIME[mask] - DIST_TIME, vt[mask] - v_ref
    outside = np.where(np.abs(dev) > 0.02 * abs(v_ref))[0]
    if len(outside) == 0:
        recovery = 0.0
    elif outside[-1] == len(dev) - 1:
        recovery = None
    else:
        recovery = float(t_post[outside[-1] + 1])
    return {"magnitude": magnitude, "peak_dev": float(np.max(np.abs(dev))),
            "final_dev": float(dev[-1]), "recovery": recovery}


def experiment_4(bench):
    targets = {c["label"]: c["pid"] for c in bench["controllers"][:3]}
    freq = {}
    for label, pid in targets.items():
        f = frequency_analysis(pid)
        poles = poles_of(pid)
        freq[label] = {
            "gm_db": f["gm_db"], "w_pc": f["w_pc"], "pm_deg": f["pm_deg"], "w_gc": f["w_gc"],
            "bw": f["bw"], "mr_db": f["mr_db"],
            "poles": [[float(p.real), float(p.imag)] for p in poles],
            "zeta": [float(z) for z in damping_ratios(poles)],
        }

    disturbance = {label: [disturbance_metrics(pid, mag) for mag in DIST_STEPS] for label, pid in targets.items()}

    gwo_pid = targets["GWO-PID"]
    sensitivity = []
    for param in SENS_PARAMS:
        for delta in SENS_DELTAS:
            p = dict(AVR)
            p[param] = AVR[param] * (1.0 + delta)
            m = metrics_of(gwo_pid, p)
            zeta = float(damping_ratios(poles_of(gwo_pid, p)).min())
            sensitivity.append({"param": param, "delta": delta, "stable": m is not None,
                                "metrics": m, "min_zeta": zeta})

    save_json("exp4_robustness.json", {"frequency": freq, "disturbance": disturbance,
                                       "sensitivity": sensitivity, "nominal": metrics_of(gwo_pid)})
    print(f"  GWO-PID: PM={freq['GWO-PID']['pm_deg']:.2f} deg, BW={freq['GWO-PID']['bw']:.3f} rad/s")


def main():
    print("Sanity check")
    sanity_check()
    print("Eksperimen 1")
    exp1, chosen = experiment_1()
    print("Eksperimen 2")
    bench = experiment_2(exp1, chosen)
    print("Eksperimen 3")
    experiment_3(exp1, chosen)
    print("Eksperimen 4")
    experiment_4(bench)


if __name__ == "__main__":
    main()
