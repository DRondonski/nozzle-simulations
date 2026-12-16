"""NOZZLES | Trainable regression ensembles and portable NumPy checkpoints."""
from pathlib import Path
import json

import numpy as np


def _batch_loss(y, prediction, weight):
    return float(np.mean(weight * (prediction - y)**2))


def train_member(x, y, validation, rng, weight, epochs):
    widths = (x.shape[1], 40, 24, y.shape[1])
    parameters = []
    for fan_in, fan_out in zip(widths, widths[1:]):
        bound = np.sqrt(6 / (fan_in + fan_out))
        parameters.extend([rng.uniform(-bound, bound, (fan_in, fan_out)), np.zeros(fan_out)])
    first = [np.zeros_like(p) for p in parameters]
    second = [np.zeros_like(p) for p in parameters]
    best_loss, best, step = float("inf"), None, 0
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        batches = np.array_split(rng.permutation(len(x)), (len(x) + 63) // 64)
        for ids in batches:
            step += 1
            inputs, target = x[ids], y[ids]
            w0, b0, w1, b1, w2, b2 = parameters
            h0 = np.tanh(inputs @ w0 + b0)
            h1 = np.tanh(h0 @ w1 + b1)
            pred = h1 @ w2 + b2
            error = 2 * weight[ids] * (pred - target) / pred.size
            d1 = (error @ w2.T) * (1 - h1*h1)
            d0 = (d1 @ w1.T) * (1 - h0*h0)
            grads = (inputs.T @ d0, d0.sum(0), h0.T @ d1, d1.sum(0),
                     h1.T @ error, error.sum(0))
            for i, grad in enumerate(grads):
                if i % 2 == 0:
                    grad = grad + .0002 * parameters[i]
                first[i] = .9 * first[i] + .1 * grad
                second[i] = .999 * second[i] + .001 * grad**2
                parameters[i] -= (.007 * (first[i] / (1 - .9**step)) /
                                  (np.sqrt(second[i] / (1 - .999**step)) + 1e-8))
        vx, vy = validation
        loss = _batch_loss(vy, forward(vx, parameters), 1)
        if loss < best_loss - 1e-7:
            best_loss, best_epoch = loss, epoch
            best = [p.copy() for p in parameters]
        if epoch - best_epoch >= 20:
            break
    return best, {"epochs_run": epoch, "best_epoch": best_epoch, "validation_scaled_mse": best_loss}


def forward(x, p):
    h0 = np.tanh(x @ p[0] + p[1])
    h1 = np.tanh(h0 @ p[2] + p[3])
    return h1 @ p[4] + p[5]


def sample(rng, bounds, count):
    low, high = np.asarray(bounds, dtype=float).T
    coordinates = [(rng.permutation(count) + rng.random(count)) / count for _ in bounds]
    return low + np.stack(coordinates, axis=1) * (high - low)


def fit(x, y, groups, partitions, seed, epochs=100, members=5, sigma=None):
    train, validation, test = (np.isin(groups, split) for split in partitions)
    if min(train.sum(), validation.sum(), test.sum()) == 0:
        raise ValueError("Training, validation and test sets each need at least one group")
    rng = np.random.default_rng(seed)
    center_x = x[train].mean(axis=0)
    scale_x = np.maximum(x[train].std(axis=0), 1e-8)
    center_y = y[train].mean(axis=0)
    scale_y = np.maximum(y[train].std(axis=0), 1e-8)
    nx = (x-center_x)/scale_x
    ny = (y-center_y)/scale_y
    weights = np.ones_like(y)
    if sigma is not None:
        reference = np.median(sigma[train])
        weights = np.clip((reference / sigma)**2, .1, 10)
    train_groups = np.unique(groups[train])
    group_rows = {group: np.flatnonzero(groups == group) for group in train_groups}
    models, history = [], []
    for _ in range(members):
        draw = rng.choice(train_groups, len(train_groups), replace=True)
        rows = np.concatenate([group_rows[group] for group in draw])
        parameters, record = train_member(nx[rows], ny[rows], (nx[validation], ny[validation]),
                                          rng, weights[rows], epochs)
        models.append(parameters)
        history.append(record)
    model = Ensemble(models, center_x, scale_x, center_y, scale_y)
    val_mean, val_spread = model.predict(x[validation])
    val_abs = np.abs(val_mean - y[validation])
    model.floor = np.sqrt(np.mean(val_abs**2, axis=0))
    scaled = val_abs / np.maximum(np.sqrt(val_spread**2 + model.floor**2), 1e-8)
    model.calibration = np.maximum(1, np.quantile(scaled, .90, axis=0))
    predicted, spread = model.predict(x[test])
    error = predicted - y[test]
    halfwidth = model.halfwidth(spread)
    return model, {
        "train_rows": int(train.sum()), "validation_rows": int(validation.sum()),
        "test_rows": int(test.sum()), "test_rmse": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "test_mae": np.mean(np.abs(error), axis=0).tolist(),
        "test_interval_coverage": np.mean(np.abs(error) <= halfwidth, axis=0).tolist(),
        "member_training": history,
    }


class Ensemble:
    def __init__(self, models, center_x, scale_x, center_y, scale_y):
        self.models = models
        self.center_x, self.scale_x = center_x, scale_x
        self.center_y, self.scale_y = center_y, scale_y
        self.floor = self.calibration = None

    def predict(self, x):
        normalized = (np.asarray(x, dtype=float) - self.center_x) / self.scale_x
        y = np.stack([forward(normalized, model) for model in self.models])
        return y.mean(axis=0)*self.scale_y+self.center_y, y.std(axis=0)*self.scale_y

    def halfwidth(self, spread):
        return self.calibration * np.sqrt(spread**2 + self.floor**2)

    def save(self, path, metadata):
        payload = {name: getattr(self, name) for name in
                   ("center_x", "scale_x", "center_y", "scale_y", "floor", "calibration")}
        payload.update({f"p{m}_{i}": p for m, params in enumerate(self.models)
                        for i, p in enumerate(params)})
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **payload,
                                metadata=json.dumps({**metadata, "members": len(self.models)}))
        path.with_suffix(".tmp").replace(path)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            models = [[data[f"p{m}_{i}"] for i in range(6)] for m in range(meta["members"])]
            model = cls(models, *(data[key] for key in ("center_x", "scale_x", "center_y", "scale_y")))
            model.floor, model.calibration = data["floor"], data["calibration"]
        return model, meta
