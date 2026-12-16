"""NOZZLES | Train nozzle networks, record evidence, and update native FreeCAD files."""
import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
import tempfile
import traceback

import numpy as np

from data import analytical, digest, evidence_split, observations_to_arrays, point_features, read_evidence
from network import Ensemble, fit, sample
from study import PHASES, ROOT, coefficient, evaluate, write_json


def scored_observation(model, phase, design, gamma):
    features, base = [], []
    for throttle, ambient, _ in phase.operating_points:
        pc = phase.nominal_pc * throttle
        features.append(point_features(design, pc, ambient, gamma, phase))
        base.append(coefficient(design, pc, ambient, gamma))
    residual, spread = model.predict(features)
    return [{"pc_pa": phase.nominal_pc * point[0], "ambient_pa": point[1],
             "analytical_cf": base[i], "predicted_cf": base[i] + float(residual[i, 0]),
             "interval_halfwidth_cf": float(model.halfwidth(spread)[i, 0])}
            for i, point in enumerate(phase.operating_points)]


def fit_evidence(phase, args, results):
    rows = read_evidence(args.csv, phase, args.source)
    groups, splits = evidence_split(rows, args.holdout_campaign, args.seed)
    x, y, sigmas = observations_to_arrays(rows, phase)
    model, metrics = fit(x, y, groups, splits, args.seed, sigma=sigmas)
    holdout = np.isin(groups, splits[2])
    metrics["analytical_test_rmse_cf"] = float(np.sqrt(np.mean(y[holdout]**2)))
    metrics["holdout_campaign"] = args.holdout_campaign
    metrics["holdout_geometry_count"] = len(splits[2])
    metrics["extrapolation_warning"] = "Check interval coverage and operating envelope before using predictions."
    report = {"phase": phase.title, "source": args.source, "dataset_sha256": digest(args.csv),
              "target": "source Cf minus analytical Cf", "metrics": metrics,
              "test_rows": [{"campaign": row.campaign, "geometry_id": row.geometry, "cf": row.cf,
                             "isp_s": row.isp, "sigma_cf": row.sigma_cf}
                            for i, row in enumerate(rows) if holdout[i]]}
    evidence = results / f"Evidence {args.source}"
    evidence.mkdir(exist_ok=True)
    model.save(evidence / "checkpoint.npz", {"phase": phase.title, "kind": "residual",
               "source": args.source, "data_min": x.min(axis=0).tolist(),
               "data_max": x.max(axis=0).tolist(), "dataset_sha256": report["dataset_sha256"]})
    write_json(evidence / "validation.json", report)
    print(f"{phase.title}: {args.source} residual checkpoint, held-out Cf RMSE "
          f"{metrics['test_rmse'][0]:.6f}", flush=True)


def cad_commit(path, phase, design, preview=None):
    import FreeCADGui as Gui
    from nozzle_cad import App, create, current_design, edit, validate, present, check_display
    with tempfile.TemporaryDirectory(prefix=".cad-", dir=path.parent) as folder:
        working = Path(folder) / "Input.FCStd"
        candidate = Path(folder) / path.name
        if path.exists():
            copyfile(path, working)
            doc = App.openDocument(str(working))
        else:
            doc = create(phase, design)
        try:
            if abs(doc.DesignInputs.ThroatRadius.Value - phase.radius_mm) > 1e-4:
                raise ValueError("Match the model throat to study.py before iterating")
            geometry = edit(doc, design)
            present(doc)
            doc.saveAs(str(candidate))
        finally:
            App.closeDocument(doc.Name)
        reopened = App.openDocument(str(candidate))
        try:
            check_display(reopened)
            validate(reopened)
            if not np.allclose(current_design(reopened), design, rtol=0, atol=1e-6):
                raise ValueError("The reopened FreeCAD solid has a different design")
            if preview:
                view = Gui.activeDocument().activeView()
                view.saveImage(str(preview / f"{phase.title}.png"), 1050, 760, "Current")
                reopened.Revolution.Visibility = False
                reopened.Cutaway.Visibility = True
                view.setCameraOrientation(App.Rotation(App.Vector(0, 1, 0), -33).Q)
                view.fitAll()
                view.saveImage(str(preview / f"{phase.title} Cutaway.png"), 1050, 760, "Current")
        finally:
            App.closeDocument(reopened.Name)
        # Publish a new inode so FreeCAD's document cleanup owns only its copy.
        output = Path(folder) / "Verified.FCStd"
        copyfile(candidate, output)
        output.replace(path)
    geometry["sha256"] = digest(path)
    geometry["display"] = "Verified native GUI state and visible Part Revolution"
    return geometry


def load_design(path, phase):
    from nozzle_cad import App, current_design, validate, check_display
    if not path.exists():
        return phase.baseline
    with tempfile.TemporaryDirectory(prefix="nozzles-read-") as folder:
        working = Path(folder) / path.name
        copyfile(path, working)
        doc = App.openDocument(str(working))
        try:
            check_display(doc)
            validate(doc)
            return current_design(doc)
        finally:
            App.closeDocument(doc.Name)


def residual_model(args, phase, results):
    if not args.use_evidence:
        return None
    model, meta = Ensemble.load(results / f"Evidence {args.use_evidence}" / "checkpoint.npz")
    if meta["kind"] != "residual" or meta["phase"] != phase.title or meta["source"] != args.use_evidence:
        raise ValueError("Residual checkpoint does not match this phase and source")
    return model, meta


def choose(phase, args, results, out, preview):
    dataset = results / "training_history.npz"
    if dataset.is_file() and not args.fresh:
        with np.load(dataset, allow_pickle=False) as saved:
            x, y, groups = (saved[k] for k in ("designs", "labels", "groups"))
            splits = tuple(saved[k] for k in ("train", "validation", "test"))
        # Reject accumulated labels if the analytical basis has changed.
        check = [evaluate(phase, row) for row in x]
        if not np.allclose(y, [(m["mean_cf"], m["min_cf"]) for m in check], rtol=0, atol=1e-9):
            raise ValueError("Analytical basis changed. Run with --fresh to rebuild its labels.")
        fingerprint = digest(dataset)
    else:
        x, y, groups, splits, fingerprint = analytical(phase, results, args.seed)
    path = out / "Models" / f"NOZZLES {phase.title}.FCStd"
    path.parent.mkdir(exist_ok=True)
    design = tuple(load_design(path, phase))
    start = design
    current = evaluate(phase, design)
    if not current["feasible"]:
        raise ValueError(f"Existing geometry for {phase.title} is outside the analytical guards")
    if not all(lo-1e-8 <= value <= hi+1e-8 for value, (lo, hi) in zip(design, phase.bounds)):
        raise ValueError(f"Existing geometry for {phase.title} is outside the design space")
    incumbent_score = current["score"]
    external = residual_model(args, phase, results)
    if external:
        model_external, meta = external
        support_lo, support_hi = np.asarray(meta["data_min"]), np.asarray(meta["data_max"])

        def evidence_rank(candidate, metrics):
            features = np.asarray([point_features(candidate, throttle*phase.nominal_pc, ambient, 1.22, phase)
                                   for throttle, ambient, _ in phase.operating_points])
            if np.any(features < support_lo-1e-12) or np.any(features > support_hi+1e-12):
                return None
            predictions = scored_observation(model_external, phase, candidate, 1.22)
            lower = [p["predicted_cf"] - p["interval_halfwidth_cf"] for p in predictions]
            wt, ww, wc = phase.weights
            return wt*sum(v*op[2] for v, op in zip(lower, phase.operating_points)) + ww*min(lower)-wc*metrics["compactness"]

        initial = evidence_rank(design, current)
        if initial is None:
            raise ValueError("The current CAD or its duty points are outside the checkpoint data bounds")
        incumbent_score = initial
    rng = np.random.default_rng(args.seed)
    # Round the identity key to the same precision as serialized proposals.
    visited = {tuple(round(float(value), 8) for value in row) for row in x}
    history = []
    initial_score = incumbent_score
    checkpoint = results / "checkpoint.npz"
    for cycle in range(1, args.cycles+1):
        model, metrics = fit(x, y, groups, splits, args.seed+cycle)
        model.save(checkpoint, {"phase": phase.title, "kind": "analytical",
                    "targets": ["mean_cf", "min_cf"], "cycle": cycle, "dataset_sha256": fingerprint})
        loaded, _ = Ensemble.load(checkpoint)
        pool = sample(rng, phase.bounds, 1600)
        low, high = np.asarray(phase.bounds).T
        local = np.clip(design + rng.normal(size=(1200, 3))*(high-low)*max(.035, .14/cycle), low, high)
        pool = np.vstack((pool, local, design))
        mean, spread = loaded.predict(pool)
        if not np.array_equal(loaded.predict(x[:7])[0], model.predict(x[:7])[0]):
            raise ValueError("Reloaded checkpoint predictions differ")
        wt, ww, wc = phase.weights
        # Exact geometry checks are inexpensive and are used before any CAD promotion.
        priority = mean[:, 0]*wt + mean[:, 1]*ww + .35*(spread @ [wt, ww])
        priority -= .65*wc*np.sqrt(pool[:, 0]/high[0])
        if external:
            priorities = np.full(len(pool), -np.inf)
            for i, candidate in enumerate(pool):
                analytical_metrics = evaluate(phase, candidate)
                value = evidence_rank(candidate, analytical_metrics)
                if analytical_metrics["feasible"] and value is not None:
                    priorities[i] = value
            priority = priorities
        index = np.argsort(-priority)
        proposals = np.concatenate((index[:55], rng.choice(len(pool), 40, replace=False)))
        new_designs, new_labels, accepted = [], [], False
        for i in proposals:
            candidate = tuple(round(float(v), 8) for v in pool[i])
            if candidate in visited:
                continue
            visited.add(candidate)
            analytic = evaluate(phase, candidate)
            new_designs.append(candidate)
            new_labels.append([analytic["mean_cf"], analytic["min_cf"]])
            if not analytic["feasible"]:
                continue
            score = evidence_rank(candidate, analytic) if external else analytic["score"]
            if score is not None and score > incumbent_score + 1e-9:
                design, current, incumbent_score, accepted = candidate, analytic, score, True
        if new_designs:
            new_ids = np.arange(len(groups), len(groups)+len(new_designs))
            x, y = np.vstack((x, new_designs)), np.vstack((y, new_labels))
            groups = np.concatenate((groups, new_ids))
            splits = (np.concatenate((splits[0], new_ids)), splits[1], splits[2])
        geometry = cad_commit(path, phase, design, preview if cycle == args.cycles else None)
        entry = {"cycle": cycle, "accepted": accepted, "design": design, "score": incumbent_score,
                 "analytical_metrics": current, "metrics": metrics, "cad": geometry,
                 "new_evaluations": len(new_designs)}
        history.append(entry)
        print(f"{phase.title} cycle {cycle}: A_e/A_t {design[0]:.3f}, "
              f"score {incumbent_score:.6f}, accepted={accepted}", flush=True)
        write_json(results / "iteration.json", {"phase": phase.title,
                   "source": args.use_evidence or "analytical", "start": start,
                   "start_score": initial_score, "cycles": history})
    pending_data = dataset.with_suffix(".tmp")
    with pending_data.open("wb") as f:
        np.savez_compressed(f, designs=x, labels=y, groups=groups,
                            train=splits[0], validation=splits[1], test=splits[2])
    pending_data.replace(dataset)
    # The final checkpoint includes every new training label evaluated in this run.
    final, metrics = fit(x, y, groups, splits, args.seed + args.cycles + 1)
    random = sample(np.random.default_rng(args.seed+5000), phase.bounds,
                    sum(c["new_evaluations"] for c in history))
    blind_scores = [initial_score]
    for candidate in random:
        values = evaluate(phase, candidate)
        if values["feasible"]:
            score = evidence_rank(candidate, values) if external else values["score"]
            if score is not None:
                blind_scores.append(score)
    final.save(checkpoint, {"phase": phase.title, "kind": "analytical",
               "targets": ["mean_cf", "min_cf"], "cycle": args.cycles,
               "dataset_sha256": digest(results / "training_history.npz")})
    write_json(results / "validation.json", metrics)
    write_json(results / "iteration.json", {"phase": phase.title,
               "source": args.use_evidence or "analytical", "start": start,
               "start_score": initial_score, "cycles": history,
               "random_control": {"evaluations": len(random), "best_score": max(blind_scores)}})


def restore_gui(phase, args, out, preview):
    path = out / "Models" / f"NOZZLES {phase.title}.FCStd"
    path.parent.mkdir(exist_ok=True)
    # The old file format is read without alteration. Rebuild its chosen geometry
    # into an actual Part Revolution with native GUI state.
    from nozzle_cad import App, current_design
    legacy = args.legacy / path.name
    old = App.openDocument(str(legacy))
    try:
        design = current_design(old)
    finally:
        App.closeDocument(old.Name)
    if path.exists():
        raise ValueError(f"Refusing to overwrite {path} during migration")
    return cad_commit(path, phase, design, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    iterate = commands.add_parser("iterate", help="Train from analytical labels and update CAD")
    iterate.add_argument("--cycles", type=int, choices=range(1, 21), default=4, metavar="1–20")
    iterate.add_argument("--previews", action="store_true")
    iterate.add_argument("--fresh", action="store_true", help="Rebuild the dataset and keep the current CAD starting point")
    iterate.add_argument("--use-evidence", choices=("simulation", "experiment"))
    evidence = commands.add_parser("train-evidence", help="Fit and validate a separately sourced residual model")
    evidence.add_argument("--csv", type=Path, required=True)
    evidence.add_argument("--source", choices=("simulation", "experiment", "demo"), required=True)
    evidence.add_argument("--holdout-campaign", required=True)
    predict = commands.add_parser("predict", help="Reload a saved checkpoint and predict the supplied design")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--design", nargs=3, type=float, required=True, metavar=("AREA", "LENGTH", "ANGLE"))
    predict.add_argument("--gamma", type=float, default=1.22)
    migrate = commands.add_parser("restore-gui", help="Rebuild the legacy selected parameters as visible Part models")
    migrate.add_argument("--legacy", type=Path, required=True)
    for cmd in (iterate, evidence, predict, migrate):
        cmd.add_argument("--phase", choices=PHASES)
        cmd.add_argument("--out", type=Path, default=ROOT)
        cmd.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 - 5001:
        parser.error("seed must be between 0 and 4294962294")
    if args.command == "iterate" and args.use_evidence and not args.phase:
        parser.error("--use-evidence requires an explicit --phase")
    if args.command == "train-evidence" and not args.phase:
        parser.error("train-evidence requires --phase")
    if args.command == "predict":
        model, meta = Ensemble.load(args.checkpoint)
        if meta["kind"] == "analytical":
            predicted, spread = model.predict([args.design])
            result = {"source": "analytical", "targets": meta["targets"],
                      "mean": predicted[0].tolist(), "interval_halfwidth": model.halfwidth(spread)[0].tolist()}
        else:
            result = {"source": meta["source"], "conditions": scored_observation(
                model, PHASES[meta["phase"]], args.design, args.gamma)}
        print(json.dumps(result, indent=2))
        return
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    gui = args.command in ("iterate", "restore-gui")
    if gui:
        from nozzle_cad import App
        import FreeCADGui as Gui
        Gui.showMainWindow()
    lock = out / ".iteration-lock"
    lock.mkdir()
    try:
        preview = out / "Preview" if args.command == "restore-gui" or getattr(args, "previews", False) else None
        if preview:
            preview.mkdir(exist_ok=True)
        for name, phase in PHASES.items():
            if args.phase and args.phase != name:
                continue
            results = out / "Results" / name
            results.mkdir(parents=True, exist_ok=True)
            if args.command == "iterate":
                choose(phase, args, results, out, preview)
            elif args.command == "restore-gui":
                write_json(results / "gui_rebuild.json", restore_gui(phase, args, out, preview))
            else:
                fit_evidence(phase, args, results)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    gui_requested = any(command in os.sys.argv[1:2] for command in ("iterate", "restore-gui"))
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        code = 1
    if gui_requested:
        # FreeCAD's embedded macOS GUI can crash while tearing down its Qt context.
        # All files and locks are already closed by this point.
        os.sys.stdout.flush()
        os.sys.stderr.flush()
        os._exit(code)
    raise SystemExit(code)
