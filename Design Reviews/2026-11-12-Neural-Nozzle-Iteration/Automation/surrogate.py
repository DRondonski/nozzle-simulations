"""NOZZLES | An inexpensive neural ensemble for proposing screened candidates."""
import numpy as np

from study import evaluate


def sample(rng, bounds, count):
    low, high = np.asarray(bounds).T
    # Stratify each coordinate independently.
    design = np.stack([(rng.permutation(count) + rng.random(count)) / count
                       for _ in bounds], axis=1)
    return low + design * (high - low)


def fit_predict(x, y, pool, rng):
    """Fit independent bootstrap tanh networks with full-batch Adam."""
    mean, scale = y.mean(), max(y.std(), 1e-8)
    predictions = []
    for _ in range(5):
        rows = rng.integers(0, len(x), len(x))
        inputs, labels = x[rows], (y[rows] - mean) / scale
        parameters = [rng.normal(0, .6, (3, 16)), np.zeros(16),
                      rng.normal(0, .2, 16), np.zeros(1)]
        first = [np.zeros_like(v) for v in parameters]
        second = [np.zeros_like(v) for v in parameters]
        for step in range(1, 321):
            a, b, c, d = parameters
            hidden = np.tanh(inputs @ a + b)
            residual = 2 * (hidden @ c + d - labels) / len(labels)
            back = residual[:, None] * c * (1 - hidden**2)
            gradients = [inputs.T @ back + .0008*a, back.sum(axis=0),
                         hidden.T @ residual + .0008*c, np.array([residual.sum()])]
            for k, gradient in enumerate(gradients):
                first[k] = .9 * first[k] + .1 * gradient
                second[k] = .999 * second[k] + .001 * gradient**2
                parameters[k] -= .018 * (first[k]/(1-.9**step)) / (
                    np.sqrt(second[k]/(1-.999**step)) + 1e-8)
        a, b, c, d = parameters
        predictions.append((np.tanh(pool @ a + b) @ c + d) * scale + mean)
    return np.asarray(predictions)


def search(phase, start, cycles, seed, on_cycle):
    rng = np.random.default_rng(seed)
    low, high = np.asarray(phase.bounds).T
    cache = {}

    def normalize(designs):
        return 2 * (np.asarray(designs) - low) / (high - low) - 1

    def trial(design):
        key = tuple(round(float(value), 8) for value in design)
        if key not in cache:
            cache[key] = evaluate(phase, key)
        return key

    original = trial(start)
    if not cache[original]["feasible"]:
        raise ValueError(f"{phase.title} starting geometry fails its screening bounds")
    reference = trial(phase.baseline)
    for design in sample(rng, phase.bounds, 48):
        trial(design)
    incumbent = original
    history = []
    for cycle in range(1, cycles + 1):
        global_pool = sample(rng, phase.bounds, 384)
        center = np.asarray(incumbent)
        radius = (high - low) * max(.05, .22 / cycle**.5)
        local_pool = np.clip(center + rng.normal(0, 1, (384, 3)) * radius, low, high)
        pool = np.vstack((global_pool, local_pool))
        train_x = normalize(list(cache))
        train_y = np.array([value["score"] for value in cache.values()])
        predictions = fit_predict(train_x, train_y, normalize(pool), rng)
        mean, spread = predictions.mean(axis=0), predictions.std(axis=0)
        acquisition = mean + .65 * spread
        ranked = np.argsort(-acquisition)
        # Preserve an exploration quota, with the same exact feasibility tests.
        proposed = [trial(pool[index]) for index in ranked[:14]]
        proposed += [trial(pool[index]) for index in rng.choice(len(pool), 10, replace=False)]
        pool_best = max((x for x in cache if cache[x]["feasible"]), key=lambda x: cache[x]["score"])
        improved = cache[pool_best]["score"] > cache[incumbent]["score"] + 1e-10
        if improved:
            incumbent = pool_best
        verified = on_cycle(incumbent, cycle)
        error = [abs(float(mean[index]) - cache[proposed[i]]["score"])
                 for i, index in enumerate(ranked[:14])]
        history.append({"cycle": cycle, "accepted": improved, "design": incumbent,
                        "score": cache[incumbent]["score"], "cases_seen": len(cache),
                        "proposal_mean_abs_error": float(np.mean(error)), "cad": verified})
    # Match the number of distinct inexpensive evaluations, using a separate RNG.
    # Compare from the same starting geometry and supplied phase baseline.
    budget = len(cache)
    blind = np.random.default_rng(seed + 10000)
    random_candidates = [original, reference]
    random_candidates.extend(sample(blind, phase.bounds, budget - 2))
    random_feasible = [(evaluate(phase, x), list(x)) for x in random_candidates]
    random_best, random_design = max((item for item in random_feasible if item[0]["feasible"]),
                                    key=lambda item: item[0]["score"])
    selected = cache[incumbent]
    feasible = [(d, m) for d, m in cache.items() if m["feasible"]]
    objectives = np.array([[m["mean_cf"], m["min_cf"], -m["compactness"]]
                           for _, m in feasible])
    frontier = []
    for (design, metrics), point in zip(feasible, objectives):
        dominated = np.any(np.all(objectives >= point, axis=1) &
                           np.any(objectives > point, axis=1))
        if not dominated:
            frontier.append({"design": design, **metrics})
    return {"start": {"design": original, **cache[original]},
            "reference": {"design": reference, **cache[reference]},
            "selected": {"design": incumbent, **selected},
            "random_control": {"design": random_design, **random_best, "evaluations": budget},
            "sensitivity": {str(gamma): evaluate(phase, incumbent, gamma) for gamma in (1.17, 1.22, 1.27)},
            "cycles": history, "observed_pareto_frontier": frontier}
