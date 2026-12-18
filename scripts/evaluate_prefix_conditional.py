#!/usr/bin/env python3
"""Evaluate saved final GINs on their original complete test splits, without fitting.

The reported score uses the checkpoint's precision for
1 - product(1 - s_j), j=0..5. The saved full-depth threshold determines alarms.
No test graphs are filtered by any gate.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def discover_runs(paths):
    manifests = set()
    for value in paths:
        path = value.expanduser().resolve()
        if path.is_file() and path.name == "manifest.json":
            manifests.add(path)
        elif (path / "manifest.json").is_file():
            manifests.add(path / "manifest.json")
        elif path.is_dir():
            manifests.update(path.rglob("manifest.json"))
        else:
            raise ValueError(f"Run path does not exist: {path}")
    return sorted(manifests)


def inspect_split(split, size, seed_graph_ids):
    required = ("train_indices", "validation_indices", "test_indices", "fit_indices", "gate_calibration_indices")
    groups = {}
    for name in required:
        values = split[name]
        if len(values) != len(set(values)) or any(type(index) is not int or not 0 <= index < size for index in values):
            raise ValueError(f"Invalid or duplicate indices in {name}")
        groups[name] = set(values)
    train, validation, test = (groups[name] for name in required[:3])
    if train & validation or train & test or validation & test:
        raise ValueError("Saved train/validation/test groups overlap")
    if groups["fit_indices"] & groups["gate_calibration_indices"]:
        raise ValueError("Fit and gate calibration groups overlap")
    if groups["fit_indices"] | groups["gate_calibration_indices"] != train:
        raise ValueError("Fit and gate calibration groups do not partition the training set")
    if seed_graph_ids != split["fit_indices"]:
        raise ValueError("Checkpoint seed graph IDs disagree with saved fit split")
    if not test:
        raise ValueError("Saved test split is empty")
    return {"train_validation_test_disjoint": True, "fit_calibration_disjoint": True,
            "fit_calibration_partition_train": True, "checkpoint_fit_ids_match": True,
            "test_indices_unique": True}


def saturation(scores, heads, labels):
    def summarize(indices):
        values = [scores[index] for index in indices]
        return {"count": len(values), "unique_scores": len(set(values)),
                "scores_exactly_zero": sum(value == 0. for value in values),
                "scores_exactly_one": sum(value == 1. for value in values),
                "head_scores_exactly_one": [sum(heads[index][depth] == 1. for index in indices) for depth in range(6)]}
    return {"all": summarize(range(len(scores))),
            "normal": summarize([i for i, value in enumerate(labels) if value == 0]),
            "anomaly": summarize([i for i, value in enumerate(labels) if value == 1])}


def final_threshold(model, state):
    """Use the gate after the final head, never the one that generated its training data."""
    from src.generation.prefix_conditional.model import PrefixGate
    gate = PrefixGate.from_checkpoint(model, state, model.trained_depth + 1)
    if gate.mode == "all_heads":
        # Historical per-head generators evaluated the composite score at 0.5.
        return .5, "legacy_composite_threshold"
    return gate.threshold, "checkpoint_final_composite_gate"


def fixed_threshold_metrics(scores, labels, threshold):
    """The threshold is frozen before testing. Equality stays on the normal side."""
    predicted = [score > threshold for score in scores]
    tn = sum(label == 0 and not alarm for label, alarm in zip(labels, predicted))
    fp = sum(label == 0 and alarm for label, alarm in zip(labels, predicted))
    fn = sum(label == 1 and not alarm for label, alarm in zip(labels, predicted))
    tp = sum(label == 1 and alarm for label, alarm in zip(labels, predicted))
    return {"threshold": threshold, "decision_rule": f"anomaly_score > {threshold}", "threshold_fitted_on_test": False,
            "false_positive_rate": fp / (tn + fp), "true_positive_rate": tp / (tp + fn),
            "confusion": {"true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp}}


def baseline_comparison(result, indices, labels, baseline, baseline_path):
    if baseline is None:
        return {"status": "not_requested_or_unavailable"}
    matches = [run for run in baseline.get("runs", []) if run.get("dataset") == result["dataset"] and run.get("seed") == result["seed"]]
    if len(matches) != 1:
        return {"status": "no_unique_dataset_seed_match", "matches": len(matches)}
    old = matches[0]
    prediction_path = Path(old.get("predictions_csv", baseline_path.parent / f"{result['dataset'].lower()}_seed_{result['seed']}_predictions.csv"))
    if not prediction_path.is_absolute():
        prediction_path = ROOT / prediction_path
    if not prediction_path.is_file():
        return {"status": "baseline_predictions_unavailable", "predictions_csv": str(prediction_path)}
    with prediction_path.open(newline="") as handle:
        predictions = list(csv.DictReader(handle))
    old_pairs = [(int(row["graph_index"]), int(row["is_anomaly"])) for row in predictions]
    if sorted(old_pairs) != sorted(zip(indices, labels)):
        return {"status": "test_indices_or_labels_differ", "baseline_test_count": len(old_pairs)}
    old_data_hash = old.get("data_sha256")
    if old_data_hash is None and old.get("run"):
        old_run = Path(old["run"])
        old_run = old_run if old_run.is_absolute() else ROOT / old_run
        old_manifest = old_run / "manifest.json"
        if old_manifest.is_file():
            old_data_hash = json.loads(old_manifest.read_text()).get("data_sha256")
    if old_data_hash != result["data_sha256"]:
        return {"status": "baseline_data_hash_missing_or_different", "baseline_data_sha256": old_data_hash}
    if old.get("score_formula") != result["score_formula"] or old.get("score_dtype") != result["score_dtype"]:
        return {"status": "score_definition_or_dtype_differ"}
    old_threshold = old.get("fixed_threshold_metrics", {}).get("threshold", .5)
    old_fixed = fixed_threshold_metrics([float(row["anomaly_score"]) for row in predictions],
                                        [int(row["is_anomaly"]) for row in predictions], old_threshold)
    return {"status": "same_test_data_labels_and_score_definition", "baseline_results": str(baseline_path),
            "baseline_checkpoint_sha256": old.get("checkpoint_sha256"),
            "baseline_auroc": old["auroc"], "baseline_average_precision": old["average_precision"],
            "auroc_delta": result["auroc"] - old["auroc"],
            "average_precision_delta": result["average_precision"] - old["average_precision"],
            "baseline_fixed_threshold_metrics": old_fixed,
            "baseline_false_positive_rate": old_fixed["false_positive_rate"],
            "baseline_true_positive_rate": old_fixed["true_positive_rate"],
            "false_positive_rate_delta": result["false_positive_rate"] - old_fixed["false_positive_rate"],
            "true_positive_rate_delta": result["true_positive_rate"] - old_fixed["true_positive_rate"]}


def summary(results):
    groups = {}
    for result in results:
        key = (result["run_root"], result["dataset"])
        groups.setdefault(key, []).append(result)
    summaries = []
    for (root, dataset), records in sorted(groups.items()):
        matched = [record["baseline_comparison"] for record in records
                   if record["baseline_comparison"]["status"] == "same_test_data_labels_and_score_definition"]
        summaries.append({"variant": records[0]["variant"], "run_root": root, "dataset": dataset,
                          "seeds": [record["seed"] for record in records], "runs": len(records),
                          **{metric: {"mean": statistics.mean(record[metric] for record in records),
                                      "sample_std": statistics.stdev(record[metric] for record in records) if len(records) > 1 else None}
                             for metric in ("auroc", "average_precision", "false_positive_rate", "true_positive_rate")},
                          "matched_baseline_runs": len(matched),
                          "matched_baseline_means": {key: statistics.mean(record[key] for record in matched) if matched else None
                                                     for key in ("baseline_auroc", "baseline_average_precision", "auroc_delta", "average_precision_delta",
                                                                 "baseline_false_positive_rate", "baseline_true_positive_rate", "false_positive_rate_delta", "true_positive_rate_delta")}})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Training run roots, seed directories, or manifest paths")
    parser.add_argument("--device", default="cuda:0", help="CUDA device for main evaluation; cpu is also supported")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing directories are never overwritten")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--baseline", type=Path, help="Optional prior results.json for matched test-set comparison")
    comparison.add_argument("--no-baseline", action="store_true", help="Report standalone metrics (default)")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from src.data.dataset import GraphFeatures, load_tu_dataset
    from src.generation.prefix_conditional import AttributeNormalizer
    from src.generation.prefix_conditional.experiment import from_pyg
    from src.generation.prefix_conditional.model import PrefixGIN
    from src.utils.device import require_cuda
    from src.utils.seed import set_seed
    torch.set_num_threads(1)
    set_seed(0)
    device = torch.device("cpu") if args.device == "cpu" else require_cuda(args.device)
    manifests = discover_runs(args.runs)
    if not manifests:
        parser.error("No saved training manifests found")
    baseline_path = args.baseline.expanduser().resolve() if args.baseline else None
    baseline = json.loads(baseline_path.read_text()) if baseline_path else None
    args.output.mkdir(parents=True)
    script_copy = args.output / "evaluation_script.py"
    script_copy.write_bytes(Path(__file__).read_bytes())
    source_files = [Path(__file__), ROOT / "src/generation/prefix_conditional/model.py",
                    ROOT / "src/generation/prefix_conditional/graphs.py", ROOT / "src/data/dataset.py",
                    ROOT / "src/generation/prefix_conditional/experiment.py", ROOT / "src/utils/seed.py",
                    ROOT / "src/utils/device.py"]
    evaluator_hashes = {str(path.relative_to(ROOT)): digest(path) for path in source_files}
    results, skipped, datasets = [], [], {}
    try:
        for manifest_path in manifests:
            manifest = json.loads(manifest_path.read_text())
            if "dataset" not in manifest or "seed" not in manifest:
                skipped.append({"manifest": str(manifest_path), "reason": "not a training-run manifest"})
                continue
            directory = manifest_path.parent
            checkpoint_path = directory / "depth_5/model.pt"
            if not checkpoint_path.is_file():
                skipped.append({"manifest": str(manifest_path), "reason": "no final depth_5/model.pt"})
                continue
            checkpoint_hash = digest(checkpoint_path)
            split_path = directory / "split.json"
            split = json.loads(split_path.read_text())
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if state.get("role") != "frozen_prefix_generation" or state.get("version") not in (1, 2):
                raise ValueError(f"Unsupported generation checkpoint: {checkpoint_path}")
            dataset_name, seed = manifest["dataset"], manifest["seed"]
            config = state["config"]["dataset"]
            if config["feature_policy"] != "tu_attributes":
                raise ValueError("Saved model does not use the required continuous TU attributes")
            data_root = Path(config["data_root"])
            data_root = data_root if data_root.is_absolute() else ROOT / data_root
            data_root = data_root.resolve()
            data_hash = digest(data_root / dataset_name / "processed/data.pt")
            if data_hash != manifest["data_sha256"]:
                raise ValueError(f"Dataset bytes changed since training: {dataset_name}")
            source_hashes = manifest.get("source_sha256", {})
            for relative, expected_hash in source_hashes.items():
                source_snapshot = directory / "source" / relative
                if not source_snapshot.is_file() or digest(source_snapshot) != expected_hash:
                    raise ValueError(f"Training source snapshot differs from its manifest: {source_snapshot}")
            cache_key = (str(data_root), dataset_name, config["feature_policy"])
            if cache_key not in datasets:
                datasets[cache_key] = GraphFeatures(load_tu_dataset(data_root, dataset_name), config["feature_policy"])
            dataset = datasets[cache_key]
            split_checks = inspect_split(split, len(dataset), state["seed_graph_ids"])
            if state["model_config"]["input_dim"] != dataset.num_features:
                raise ValueError("Saved feature width does not match dataset preprocessing")
            normalizer = AttributeNormalizer.from_state_dict(state["normalization"])
            if not torch.isfinite(normalizer.mean).all() or not torch.isfinite(normalizer.scale).all() or not (normalizer.scale > 0).all():
                raise ValueError("Saved normalizer has invalid values")
            raw = [dataset[index] for index in split["test_indices"]]
            labels = [int(int(graph.y.item()) != int(split["normal_label"])) for graph in raw]
            if set(labels) != {0, 1}:
                raise ValueError("AUROC/AP evaluation requires both normal and anomaly test graphs")
            if any(int(dataset[index].y.item()) != int(split["normal_label"])
                   for index in split["train_indices"] + split["validation_indices"]):
                raise ValueError("Saved training or normal validation split contains an anomalous label")
            graphs = [normalizer.transform(from_pyg(graph, config["max_nodes"])) for graph in raw]
            model = PrefixGIN(**state["model_config"]).to(device)
            model.load_state_dict(state["model_state"])
            model.eval().requires_grad_(False)
            if model.layers != 5 or model.trained_depth != 5:
                raise ValueError("Expected all six heads of a trained five-layer GIN")
            threshold, threshold_source = final_threshold(model, state)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.monotonic()
            with torch.inference_mode():
                heads = model.scores(graphs, batch_size=args.batch_size)
                combined = model.combine_scores(heads)
                if heads.shape != (len(graphs), 6) or combined.dtype != model.score_dtype:
                    raise ValueError("Unexpected head shape or score dtype for this checkpoint")
                if not torch.isfinite(heads).all() or not torch.isfinite(combined).all():
                    raise FloatingPointError("Nonfinite test scores")
                head_values, scores = heads.cpu().tolist(), combined.cpu().tolist()
            elapsed = time.monotonic() - start
            fixed_metrics = fixed_threshold_metrics(scores, labels, threshold)
            variant = directory.parent.name
            safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{variant}_{dataset_name.lower()}_seed_{seed}")
            path_suffix = hashlib.sha256(str(directory).encode()).hexdigest()[:8]
            predictions_path = args.output / f"{safe_name}_{path_suffix}_predictions.csv"
            with predictions_path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["graph_index", "is_anomaly", "anomaly_score"] + [f"s_{depth}" for depth in range(6)])
                writer.writerows([index, label, score, *values] for index, label, score, values in
                                zip(split["test_indices"], labels, scores, head_values))
            result = {
                "dataset": dataset_name, "seed": seed, "variant": variant,
                "run": str(directory), "run_root": str(directory.parent), "run_status": manifest.get("status"),
                "checkpoint": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
                "checkpoint_version": state["version"], "split_sha256": digest(split_path),
                "data_sha256": data_hash, "training_source_sha256": manifest.get("source_sha256", {}),
                "training_source_snapshot": str(directory / "source"), "split_checks": split_checks,
                "training_source_snapshot_verified": bool(source_hashes),
                "normal_label": int(split["normal_label"]), "normal_count": labels.count(0),
                "anomaly_count": labels.count(1), "test_count": len(labels),
                "auroc": float(roc_auc_score(labels, scores)),
                "average_precision": float(average_precision_score(labels, scores)),
                "anomaly_prevalence": sum(labels) / len(labels),
                "threshold": threshold, "threshold_source": threshold_source,
                "fixed_threshold_metrics": fixed_metrics,
                "false_positive_rate": fixed_metrics["false_positive_rate"],
                "true_positive_rate": fixed_metrics["true_positive_rate"],
                "score_formula": "1 - product(1 - s_j), j=0..5", "score_dtype": str(combined.dtype),
                "unique_scores": len(set(scores)), "scores_exactly_one": sum(value == 1. for value in scores),
                "saturation": saturation(scores, head_values, labels),
                "head_auroc": [float(roc_auc_score(labels, [values[depth] for values in head_values])) for depth in range(6)],
                "inference_seconds": elapsed, "retrained": False, "calibration_changed": False,
                "test_filtered_by_prefix": False, "generation_prefix_gates": state.get("prefix_gates"),
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "predictions_csv": str(predictions_path.resolve()),
            }
            result["baseline_comparison"] = baseline_comparison(result, split["test_indices"], labels, baseline, baseline_path)
            if digest(checkpoint_path) != checkpoint_hash:
                raise RuntimeError("Checkpoint changed while evaluating")
            results.append(result)
            write_json(args.output / "results.json", {"status": "running", "runs": results, "skipped": skipped,
                       "summary": summary(results), "evaluation_source_sha256": evaluator_hashes})
            print(json.dumps({key: result[key] for key in ("dataset", "seed", "variant", "auroc", "average_precision", "threshold", "false_positive_rate", "true_positive_rate", "unique_scores", "scores_exactly_one", "baseline_comparison")}), flush=True)
        if not results:
            raise ValueError("None of the requested runs has a final trained model")
        metrics_fields = ["dataset", "variant", "seed", "normal_count", "anomaly_count", "auroc", "average_precision",
                          "anomaly_prevalence", "threshold", "threshold_source", "false_positive_rate", "true_positive_rate", "true_negative", "false_positive", "false_negative", "true_positive",
                          "unique_scores", "scores_exactly_one", "baseline_status",
                          "baseline_auroc", "baseline_average_precision", "auroc_delta", "average_precision_delta",
                          "baseline_false_positive_rate", "baseline_true_positive_rate", "false_positive_rate_delta", "true_positive_rate_delta",
                          "checkpoint", "predictions_csv"]
        with (args.output / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=metrics_fields)
            writer.writeheader()
            for result in results:
                row = {key: result.get(key) for key in metrics_fields}
                comparison = result["baseline_comparison"]
                row["baseline_status"] = comparison["status"]
                row.update(result["fixed_threshold_metrics"]["confusion"])
                for key in ("baseline_auroc", "baseline_average_precision", "auroc_delta", "average_precision_delta",
                            "baseline_false_positive_rate", "baseline_true_positive_rate", "false_positive_rate_delta", "true_positive_rate_delta"):
                    row[key] = comparison.get(key)
                writer.writerow(row)
        write_json(args.output / "results.json", {"status": "completed", "runs": results, "skipped": skipped,
                   "summary": summary(results), "evaluation_source_sha256": evaluator_hashes,
                   "torch": str(torch.__version__), "baseline": str(baseline_path) if baseline else None,
                   "notes": ["Anomaly label is original graph label != the saved normal_label.",
                             "No prefix filtering, retraining, recalibration, or numerical reformulation is performed.",
                             "FPR/TPR and confusion use score > threshold frozen before testing. Legacy all_heads runs retain their original composite cutoff.",
                             "AP should be interpreted alongside anomaly prevalence; ENZYMES test is highly imbalanced.",
                             "Variant summaries are descriptive across seeds, not uncertainty intervals."]})
        print(json.dumps({"output": str(args.output.resolve()), "summary": summary(results)}, indent=2))
    except Exception as error:
        write_json(args.output / "results.json", {"status": "failed", "error": str(error), "runs": results,
                   "skipped": skipped, "summary": summary(results), "evaluation_source_sha256": evaluator_hashes})
        raise


if __name__ == "__main__":
    main()
