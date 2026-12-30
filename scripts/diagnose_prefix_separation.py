#!/usr/bin/env python3
"""Compare prefix-passing validation normals with held-out generated graphs.

Generated graphs are the positive class. Orientation-free AUROC is max(A, 1-A).
KS is the maximum absolute CDF gap. These statistics are descriptive because
the validation sets are small and generated graphs may be correlated.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_prefix_conditional import digest, discover_runs, inspect_split


FIELDS = (
    "dataset", "seed", "depth", "run", "validation_count", "passing_validation_count",
    "evaluation_count", "prefix_threshold", "prefix_auroc", "prefix_auroc_orientation_free",
    "prefix_ks", "max_earlier_head_auroc_orientation_free", "max_earlier_head_index",
    "current_head_auroc", "current_head_auroc_orientation_free",
)


def separation(normal, generated):
    """Scores have shape [graphs, depth + 1], including the current head."""
    import torch
    from scipy.stats import ks_2samp
    from sklearn.metrics import roc_auc_score
    from src.generation.prefix_conditional.model import PrefixGIN

    if not len(normal) or not len(generated):
        return {}
    scores = torch.cat([normal, generated])
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite scores in separation diagnostics")
    labels = [0] * len(normal) + [1] * len(generated)

    def auc(values):
        raw = float(roc_auc_score(labels, values.numpy()))
        return raw, max(raw, 1 - raw)

    current, oriented = auc(scores[:, -1])
    metrics = dict(current_head_auroc=current, current_head_auroc_orientation_free=oriented)
    if scores.shape[1] > 1:
        prefix = PrefixGIN.combine_scores(scores[:, :-1])
        raw, oriented = auc(prefix)
        earlier = [auc(head)[1] for head in scores[:, :-1].T]
        metrics.update(
            prefix_auroc=raw, prefix_auroc_orientation_free=oriented,
            prefix_ks=float(ks_2samp(prefix[:len(normal)].numpy(), prefix[len(normal):].numpy(),
                                      method="asymp").statistic),
            max_earlier_head_auroc_orientation_free=max(earlier),
            max_earlier_head_index=earlier.index(max(earlier)),
        )
    return metrics


def frozen_candidates(state, gate, seed):
    """Change the generator while holding the model, validation set and anchors fixed."""
    from src.generation.prefix_conditional import Graph
    from src.generation.prefix_conditional.recombination import RecombinationConfig, sample_recombined
    fit = [Graph.from_state_dict(g) for g in state["seed_graphs"]]
    eligible = [(idx, graph) for i, (idx, graph, ok) in
                enumerate(zip(state["seed_graph_ids"], fit, gate(fit))) if i >= len(fit) // 2 and ok]
    if not eligible:
        raise ValueError("No eligible evaluation anchors")
    ids, anchors = zip(*eligible)
    for method in ("match", "random"):
        cfg = RecombinationConfig(draws=128, selection=method)
        result = sample_recombined(gate, anchors, ids, cfg, seed)
        yield result.samples, dict(method=method, available_anchors=len(ids),
                                   used_anchors=result.diagnostics["used_anchors"],
                                   proposals=result.diagnostics["proposals"],
                                   mean_rank_gap=statistics.mean(t["rank_gap"] for t in result.trace),
                                   median_changed_nodes=statistics.median(t["changed_nodes"] for t in result.trace))


def diagnose(path, compare=False):
    import torch
    from src.data.dataset import GraphFeatures, load_tu_dataset
    from src.generation.prefix_conditional import AttributeNormalizer, Graph
    from src.generation.prefix_conditional.experiment import from_pyg
    from src.generation.prefix_conditional.model import PrefixGIN, PrefixGate

    manifest = json.loads(path.read_text())
    directory = path.parent
    if manifest["status"] != "completed":
        raise ValueError(f"Incomplete training run: {directory}")
    split = json.loads((directory / "split.json").read_text())
    name = manifest["dataset"]
    for depth in range(manifest["layers"] + 1):
        stage = directory / f"depth_{depth}"
        state = torch.load(stage / "model.pt", map_location="cpu", weights_only=True)
        if depth == 0:
            config = state["config"]["dataset"]
            root = ROOT / config["data_root"]
            if digest(root / name / "processed/data.pt") != manifest["data_sha256"]:
                raise ValueError(f"Dataset changed since training: {directory}")
            dataset = GraphFeatures(load_tu_dataset(root, name), config["feature_policy"])
            inspect_split(split, len(dataset), state["seed_graph_ids"])
            validation = [dataset[i] for i in split["validation_indices"]]
            if any(int(g.y.item()) != split["normal_label"] for g in validation):
                raise ValueError(f"Non-normal graph in validation split: {directory}")
            raw = [from_pyg(g, config["max_nodes"]) for g in validation]
        normalizer = AttributeNormalizer.from_state_dict(state["normalization"])
        normals = [normalizer.transform(g) for g in raw]
        model = PrefixGIN(**state["model_config"])
        model.load_state_dict(state["model_state"])
        if model.trained_depth != depth:
            raise ValueError(f"Unexpected trained depth: {stage}")
        gate = PrefixGate.from_checkpoint(model, state, depth)
        saved = torch.load(stage / "evaluation_graphs.pt", map_location="cpu", weights_only=True)
        if saved["depth"] != depth or saved["generation_gate"] != gate.to_dict():
            raise ValueError(f"Evaluation export and checkpoint gates disagree: {stage}")
        generated = [Graph.from_state_dict(g) for g in saved["standardized_graphs"]]
        if not gate(generated).all():
            raise ValueError(f"Evaluation graph fails its saved prefix: {stage}")
        passed = [g for g, keep in zip(normals, gate(normals).tolist()) if keep]
        common = dict(dataset=name, seed=manifest["seed"], depth=depth, run=directory.parent.name,
                      validation_count=len(normals), passing_validation_count=len(passed),
                      evaluation_count=len(generated), prefix_threshold=gate.threshold if depth else None)
        normal = model.scores(passed)
        existing = separation(normal, model.scores(generated))
        if not compare:
            yield dict(**common, **existing)
        elif depth:
            sampling = saved["diagnostics"]
            stage_record = manifest["stages"][depth]
            if (len(generated) != 128 or stage_record["seed_pools_overlap"] or
                    sampling["method"] != "prefix_conditional_mcmc"):
                raise ValueError("Expected a Q95 MCMC reference with 128 samples from the second fit half")
            common.update(sampler_seed=sampling["seed"])
            yield dict(**common, **existing, method="previous", proposals=sampling["proposals"],
                       available_anchors=stage_record["evaluation_seed_count"])
            for graphs, details in frozen_candidates(state, gate, sampling["seed"]):
                if details["available_anchors"] != stage_record["evaluation_seed_count"]:
                    raise ValueError("Mismatched evaluation pools")
                yield dict(**common, **details, **separation(normal, model.scores(graphs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-comparison", action="store_true",
                        help="Run both recombination methods on the saved MCMC prefixes")
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    torch.set_num_threads(1)
    rows = [row for path in discover_runs(args.runs) for row in diagnose(path, args.frozen_comparison)]
    if not rows:
        parser.error("No training manifests found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        fields = FIELDS
        if args.frozen_comparison:
            fields += ("method", "sampler_seed", "available_anchors", "used_anchors", "proposals",
                       "mean_rank_gap", "median_changed_nodes")
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} stage diagnostics to {args.output}")


if __name__ == "__main__":
    main()
