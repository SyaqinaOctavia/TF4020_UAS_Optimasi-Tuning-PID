import time

import numpy as np

from config import PSO_C1, PSO_C2, PSO_VMAX_RATIO, PSO_W_MAX, PSO_W_MIN


def gwo(fitness, lb, ub, n_agents, n_iters, seed, record=False):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    dim = len(lb)
    x = rng.uniform(lb, ub, (n_agents, dim))
    leaders = [np.zeros(dim), np.zeros(dim), np.zeros(dim)]
    scores = [np.inf, np.inf, np.inf]
    curve, population, alphas = [], [], []
    evals = 0

    for it in range(n_iters):
        for i in range(n_agents):
            f = fitness(x[i])
            evals += 1
            if f < scores[0]:
                scores = [f, scores[0], scores[1]]
                leaders = [x[i].copy(), leaders[0], leaders[1]]
            elif f < scores[1]:
                scores = [scores[0], f, scores[1]]
                leaders = [leaders[0], x[i].copy(), leaders[1]]
            elif f < scores[2]:
                scores[2] = f
                leaders[2] = x[i].copy()

        curve.append(scores[0])
        if record:
            population.append(x.copy())
            alphas.append(leaders[0].copy())

        a = 2.0 - 2.0 * (it + 1) / n_iters
        candidates = []
        for leader in leaders:
            big_a = 2.0 * a * rng.random((n_agents, dim)) - a
            big_c = 2.0 * rng.random((n_agents, dim))
            d = np.abs(big_c * leader - x)
            candidates.append(leader - big_a * d)
        x = np.clip(sum(candidates) / 3.0, lb, ub)

    result = {
        "best": leaders[0].tolist(),
        "score": float(scores[0]),
        "curve": [float(c) for c in curve],
        "evals": evals,
        "time": time.perf_counter() - start,
    }
    if record:
        result["population"] = np.array(population).tolist()
        result["alphas"] = np.array(alphas).tolist()
    return result


def pso(fitness, lb, ub, n_agents, n_iters, seed):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    dim = len(lb)
    v_max = PSO_VMAX_RATIO * (ub - lb)
    x = rng.uniform(lb, ub, (n_agents, dim))
    v = rng.uniform(-v_max, v_max, (n_agents, dim))
    pbest = x.copy()
    pbest_score = np.full(n_agents, np.inf)
    gbest = x[0].copy()
    gbest_score = np.inf
    curve = []
    evals = 0

    for it in range(n_iters):
        for i in range(n_agents):
            f = fitness(x[i])
            evals += 1
            if f < pbest_score[i]:
                pbest_score[i] = f
                pbest[i] = x[i].copy()
            if f < gbest_score:
                gbest_score = f
                gbest = x[i].copy()

        curve.append(gbest_score)
        w = PSO_W_MAX - (PSO_W_MAX - PSO_W_MIN) * it / max(n_iters - 1, 1)
        r1 = rng.random((n_agents, dim))
        r2 = rng.random((n_agents, dim))
        v = w * v + PSO_C1 * r1 * (pbest - x) + PSO_C2 * r2 * (gbest - x)
        v = np.clip(v, -v_max, v_max)
        x = np.clip(x + v, lb, ub)

    return {
        "best": gbest.tolist(),
        "score": float(gbest_score),
        "curve": [float(c) for c in curve],
        "evals": evals,
        "time": time.perf_counter() - start,
    }
