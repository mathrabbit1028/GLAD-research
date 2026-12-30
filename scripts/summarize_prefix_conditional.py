#!/usr/bin/env python3
"""Export descriptive metrics and figures from completed prefix-generation stages.

Only manifest.json and depth_*/results.json are read. Running and partially
completed runs are supported; missing stages are never silently filled by zero.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys


FIELDS = [
    "dataset", "variant", "run_root", "run_directory", "seed", "run_status", "depth", "stream", "sampling_method",
    "gate_mode", "gate_quantile", "generation_gate_threshold", "next_gate_threshold",
    "fit_prefix_pass_fraction_after_current_head", "calibration_prefix_pass_fraction_after_current_head",
    "retained", "unique_retained", "unique_fraction", "proposals", "chains",
    "selection", "used_anchors", "available_anchors", "anchor_visits", "passing_candidates",
    "anchor_coverage", "candidate_yield", "current_head_auroc",
    "post_burn_transitions_per_chain", "mcmc_changed_fraction", "mcmc_accepted_fraction",
    "refresh_proposals", "refresh_accepted", "refresh_accepted_per_chain",
    "node_move_proposals", "node_move_accepted", "node_move_changed", "node_move_accepted_per_chain",
    "node_count_transitions", "node_count_transitions_per_chain",
    "scalar_ess_fraction_median", "scalar_ess_fraction_min", "scalar_ess_defined",
    "scalar_ess_total", "scalar_ess_undefined_fraction", "nodes_ess_defined_chains",
    "rejection_proposals", "rejection_accepted", "rejection_acceptance_fraction",
    "external_normal_count", "external_prefix_pass_fraction_before_current_head",
    "external_prefix_pass_fraction_after_current_head", "prefix_recheck_after_training",
    "prefix_score_max_change", "sampling_seconds", "stage_seconds", "results_path",
]


def load_json(path, warnings):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        warnings.append(f"Could not read {path}: {error}")
        return None


def find_runs(paths):
    manifests = set()
    for requested in paths:
        root = requested.expanduser().resolve()
        if root.is_file() and root.name == "manifest.json":
            manifests.add(root)
        elif (root / "manifest.json").is_file():
            manifests.add(root / "manifest.json")
        elif root.is_dir():
            manifests.update(root.rglob("manifest.json"))
        else:
            raise ValueError(f"Run path does not exist: {root}")
    return sorted(manifests)


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def summarize_stream(manifest, stage, stream, sampling, path, run):
    config = sampling.get("config", {})
    mcmc = sampling.get("method") == "prefix_conditional_mcmc"
    chains = config.get("chains") if mcmc else None
    post_steps = config.get("thin", 0) * math.ceil(config.get("draws", 0) / chains) if chains else None
    values = sampling.get("post_burn_in_ess", {})
    scalar_ess = [ess for entry in values.values() for ess in entry.get("per_chain", [])]
    valid_ess = [ess / post_steps for ess in scalar_ess if ess is not None and post_steps]
    refresh = sampling.get("moves", {}).get("refresh", {})
    node_move = sampling.get("moves", {}).get("node_birth_death", {})
    scores = stage.get("scores", {})
    fit = scores.get("fit_normal", {})
    calibration = scores.get("calibration_normal", {})
    validation = scores.get("validation_normal", {})
    policy = manifest.get("generation_gate", {})
    # Old runs without gate metadata used a fixed per-head intersection.
    generation_gate = stage.get("generation_gate", policy or {"mode": "all_heads", "threshold": .5})
    next_gate = fit.get("normal_gate", generation_gate if "quantile" not in policy else {})
    diagnostic = stage.get("diagnostics", {})
    rejection = stage.get("rejection", {})
    return {
        "dataset": manifest["dataset"], "variant": run.parent.name, "run_root": str(run.parent), "run_directory": str(run),
        "seed": manifest["seed"], "run_status": manifest.get("status", "unknown"),
        "depth": stage["depth"], "stream": stream, "sampling_method": sampling.get("method"),
        "gate_mode": generation_gate.get("mode"), "gate_quantile": policy.get("quantile"),
        "generation_gate_threshold": generation_gate.get("threshold") if stage["depth"] else None,
        "next_gate_threshold": next_gate.get("threshold"),
        "fit_prefix_pass_fraction_after_current_head": fit.get("prefix_pass_fraction", fit.get("joint_pass_fraction")),
        "calibration_prefix_pass_fraction_after_current_head": calibration.get("prefix_pass_fraction", calibration.get("joint_pass_fraction")),
        "retained": sampling.get("retained"), "unique_retained": sampling.get("unique_retained"),
        "selection": config.get("selection"), "used_anchors": sampling.get("used_anchors"),
        "available_anchors": sampling.get("available_anchors"), "anchor_visits": sampling.get("anchor_visits"),
        "passing_candidates": sampling.get("passing_candidates"),
        "anchor_coverage": ratio(sampling.get("used_anchors"), sampling.get("available_anchors")),
        "candidate_yield": ratio(sampling.get("passing_candidates"), sampling.get("proposals"))
                           if sampling.get("method") == "recombination" else None,
        "current_head_auroc": diagnostic.get("current_head_auc") if stream == "independent_restart" else None,
        "unique_fraction": ratio(sampling.get("unique_retained"), sampling.get("retained")),
        "proposals": sampling.get("proposals"), "chains": chains, "post_burn_transitions_per_chain": post_steps,
        "mcmc_changed_fraction": sampling.get("changed_rate") if mcmc else None,
        "mcmc_accepted_fraction": sampling.get("accepted_rate") if mcmc else None,
        "refresh_proposals": refresh.get("proposals"), "refresh_accepted": refresh.get("accepted"),
        "refresh_accepted_per_chain": ratio(refresh.get("accepted"), chains),
        "node_move_proposals": node_move.get("proposals"), "node_move_accepted": node_move.get("accepted"),
        "node_move_changed": node_move.get("changed"), "node_move_accepted_per_chain": ratio(node_move.get("accepted"), chains),
        "node_count_transitions": sampling.get("node_count_transitions"),
        "node_count_transitions_per_chain": ratio(sampling.get("node_count_transitions"), chains),
        "scalar_ess_fraction_median": statistics.median(valid_ess) if valid_ess else None,
        "scalar_ess_fraction_min": min(valid_ess) if valid_ess else None,
        "scalar_ess_defined": len(valid_ess) if mcmc else None,
        "scalar_ess_total": len(scalar_ess) if mcmc else None,
        "scalar_ess_undefined_fraction": ratio(len(scalar_ess) - len(valid_ess), len(scalar_ess)),
        "nodes_ess_defined_chains": sum(ess is not None for ess in values.get("nodes", {}).get("per_chain", [])) if mcmc else None,
        "rejection_proposals": rejection.get("proposals"), "rejection_accepted": rejection.get("retained"),
        "rejection_acceptance_fraction": rejection.get("accepted_rate"),
        "external_normal_count": validation.get("count", diagnostic.get("normal_validation_count")),
        "external_prefix_pass_fraction_before_current_head": ratio(diagnostic.get("prefix_passing_validation_count"), diagnostic.get("normal_validation_count")),
        "external_prefix_pass_fraction_after_current_head": validation.get("prefix_pass_fraction", validation.get("joint_pass_fraction")),
        "prefix_recheck_after_training": stage.get("prefix_recheck_after_training"),
        "prefix_score_max_change": stage.get("fit", {}).get("prefix_score_max_change"),
        "sampling_seconds": stage.get("sampling_seconds"), "stage_seconds": stage.get("total_seconds"),
        "results_path": str(path),
    }


def collect(paths):
    warnings, rows, references = [], [], []
    for manifest_path in find_runs(paths):
        manifest = load_json(manifest_path, warnings)
        if not manifest or "dataset" not in manifest or "seed" not in manifest:
            continue
        run = manifest_path.parent
        # Use completed per-stage result files first; the manifest is a fallback
        # snapshot if a results file is missing or was being written during read.
        stages = {int(stage["depth"]): (stage, manifest_path) for stage in manifest.get("stages", []) if "depth" in stage}
        for result_path in sorted(run.glob("depth_*/results.json")):
            stage = load_json(result_path, warnings)
            if stage and "depth" in stage:
                stages[int(stage["depth"])] = (stage, result_path)
        for depth in sorted(stages):
            stage, path = stages[depth]
            for stream, key in (("training", "sampling"), ("independent_restart", "independent_sampling")):
                if key in stage:
                    rows.append(summarize_stream(manifest, stage, stream, stage[key], path, run))
        hashes = manifest.get("source_sha256", {})
        references.append({
            "dataset": manifest["dataset"], "variant": run.parent.name, "run_root": str(run.parent),
            "run_directory": str(run), "seed": manifest["seed"], "status": manifest.get("status"),
            "manifest": str(manifest_path), "manifest_sha256_at_read": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "source_snapshot": str(run / "source"), "source_sha256": hashes,
            "source_hash_manifest_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "data_sha256": manifest.get("data_sha256"), "completed_depths": sorted(stages),
            "declared_layers": manifest.get("layers"), "elapsed_seconds": manifest.get("elapsed_seconds"),
            "results": {str(depth): str(path) for depth, (_, path) in stages.items()},
        })
    rows.sort(key=lambda row: (row["dataset"], row["run_root"], row["seed"], row["depth"], row["stream"]))
    return rows, references, warnings


def plot_dataset(dataset, rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter, MaxNLocator

    rows = [row for row in rows if row["dataset"] == dataset and row["stream"] == "independent_restart"]
    runs = sorted({(row["run_root"], row["seed"]) for row in rows})
    if not rows:
        return []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 180})
    if any(row["sampling_method"] == "recombination" for row in rows):
        figure, panels = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        metrics = [("candidate_yield", "Valid recombinations / all proposals"),
                   ("anchor_coverage", "Feasible anchors represented"),
                   ("external_prefix_pass_fraction_after_current_head", "External-normal coverage after training"),
                   ("current_head_auroc", "Current head AUROC on synthetic contrasts")]
        for axis, (key, title) in zip(panels.flat, metrics):
            for run_root, seed in runs:
                group = [r for r in rows if (r["run_root"], r["seed"]) == (run_root, seed)]
                axis.plot([r["depth"] for r in group], [r[key] for r in group], marker="o",
                          label=f'{group[0]["variant"]} / seed {seed}')
            axis.set(title=title, xlabel="Depth", ylim=(-.03, 1.04))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(alpha=.2)
        panels[1, 1].axhline(.5, color="gray", linestyle=":", linewidth=1)
        panels[1, 1].legend(fontsize=8, loc="lower left", ncol=2, frameon=False)
        figure.suptitle(f"{dataset} | Held-out contrast generation", fontweight="bold")
        path = output / (dataset.lower() + "_recombination.png")
        figure.savefig(path)
        plt.close(figure)
        return [str(path)]
    figure = plt.figure(figsize=(12, 14), constrained_layout=True)
    grid = figure.add_gridspec(5, 2, height_ratios=[1, 1, 1, 1, .45])
    axes = [figure.add_subplot(grid[i]) for i in range(8)]
    colors = {run: plt.get_cmap("tab10")(i % 10) for i, run in enumerate(runs)}
    def line(axis, group, key, linestyle="-", marker="o"):
        selected = [(row["depth"], row[key]) for row in group if row.get(key) is not None]
        if selected:
            axis.plot([value[0] for value in selected], [value[1] for value in selected],
                      color=colors[(group[0]["run_root"], group[0]["seed"])], linestyle=linestyle, marker=marker, linewidth=1.7, markersize=4)
    for run_root, seed in runs:
        group = [row for row in rows if row["seed"] == seed and row["run_root"] == run_root]
        line(axes[0], group, "rejection_acceptance_fraction")
        line(axes[1], group, "mcmc_changed_fraction")
        line(axes[2], group, "external_prefix_pass_fraction_after_current_head")
        line(axes[3], group, "refresh_accepted_per_chain")
        line(axes[3], group, "node_count_transitions_per_chain", "--", "x")
        line(axes[4], group, "unique_fraction")
        line(axes[5], group, "scalar_ess_fraction_median")
        line(axes[5], group, "scalar_ess_fraction_min", "--", "x")
        line(axes[6], group, "scalar_ess_undefined_fraction")
        line(axes[7], group, "next_gate_threshold")
    titles = ["Independent Q rejection acceptance", "MCMC transitions that change the graph",
              "External-normal coverage after training head n", "Full-Q refresh and node-count movement",
              "Unique / retained graph states", "Scalar ESS / post-burn transition count",
              "Undefined scalar-chain ESS entries", "Threshold after training head n"]
    all_depths = sorted({row["depth"] for row in rows})
    for i, axis in enumerate(axes):
        axis.set_title(titles[i], loc="left", fontweight="bold", fontsize=11)
        axis.set_xlabel("Stage n (generation uses heads < n)")
        axis.set_xticks(all_depths)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=.2)
        if i not in (0, 3, 5):
            axis.set_ylim(-.035, 1.035)
        if i not in (3, 7):
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_yscale("symlog", linthresh=.001)
    axes[0].set_ylim(-.00012, 1.3)
    axes[0].set_yticks([0, .001, .01, .1, 1])
    axes[0].set_yticklabels(["0%", "0.1%", "1%", "10%", "100%"])
    axes[0].set_ylabel("Accepted / independent proposals")
    axes[1].set_ylabel("Changed / all transition proposals")
    axes[2].set_ylabel("Fraction passing the saved gate")
    axes[3].set_ylabel("Events / chain")
    axes[3].set_ylim(bottom=-.025)
    axes[4].set_ylabel("Unique states / retained states")
    axes[5].set_ylabel("Median (solid), minimum (dashed)")
    axes[5].set_ylim(bottom=-.002)
    axes[6].set_ylabel("Constant or too-short series")
    axes[7].set_ylabel("Score threshold for stage n + 1")
    legend = figure.add_subplot(grid[4, 0])
    legend.axis("off")
    handles = []
    for run in runs:
        row = next(r for r in rows if (r["run_root"], r["seed"]) == run)
        policy = f'q={row["gate_quantile"]:g}' if row["gate_quantile"] is not None else "fixed"
        label = f'{row["variant"]} / seed {row["seed"]} / {row["gate_mode"]} ({policy})'
        handles.append(Line2D([], [], color=colors[run], marker="o", label=label))
    legend.legend(handles=handles, loc="upper left", frameon=False, title=dataset, fontsize=8)
    counts = sorted({row["external_normal_count"] for row in rows if row["external_normal_count"] is not None})
    notes = ("MCMC starts at stage 1. Panels use independent restarts and retain repeats.\n"
             "Movement counts accepted full-Q refreshes (solid) and changes in N (dashed).\n"
             "ESS summaries exclude undefined chains. They do not establish convergence.\n"
             "Stage 0 draws directly from Q. Each later stage uses the previous threshold.\n"
             f"External normal sample counts across runs are {counts}.")
    caption = figure.add_subplot(grid[4, 1])
    caption.axis("off")
    caption.text(0, .95, notes, transform=caption.transAxes, va="top", fontsize=8.5, linespacing=1.45)
    figure.suptitle(f"{dataset} prefix-conditional graph generation diagnostics", fontsize=16, fontweight="bold")
    stem = re.sub(r"[^a-z0-9_-]+", "_", dataset.lower()) + "_sampling_diagnostics"
    paths = []
    for extension in ("png", "pdf"):
        path = output / f"{stem}.{extension}"
        figure.savefig(path)
        paths.append(str(path))
    plt.close(figure)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, type=Path, help="Run roots, seed directories, or manifest paths")
    parser.add_argument("--output", type=Path, required=True, help="Destination for CSV, source references, PNG and PDF figures")
    args = parser.parse_args()
    rows, references, warnings = collect(args.runs)
    if not references:
        parser.error("No prefix-conditional run manifests found")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "stage_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    figures = []
    for dataset in sorted({row["dataset"] for row in rows}):
        figures.extend(plot_dataset(dataset, rows, args.output))
    definitions = {
        "depth": "Stage n generates using frozen heads 0..n-1; external coverage is measured after adding head n.",
        "gate_mode": "Composite compares the combined score to one threshold. Historical runs without gate metadata use the per-head intersection.",
        "gate_quantile": "Requested quantile for the composite threshold. Blank for fixed thresholds.",
        "generation_gate_threshold": "Saved threshold used to generate the current stage's graphs. Blank for unconditional stage 0.",
        "next_gate_threshold": "Saved threshold for heads 0..n after fitting stage n. Stage n+1 uses this value for generation.",
        "fit_prefix_pass_fraction_after_current_head": "Fraction of fit normals passing the threshold for heads 0..n.",
        "calibration_prefix_pass_fraction_after_current_head": "Fraction of calibration normals passing the threshold for heads 0..n.",
        "independent_restart": "Separate evaluation stream. Recombination uses anchors disjoint from training contrasts.",
        "candidate_yield": "Changed recombinations passing the gate / all proposed, before deduplication and selection.",
        "anchor_coverage": "Fraction of feasible anchors contributing at least one retained sample.",
        "current_head_auroc": "Current score on passing validation normals vs evaluation contrasts (positive).",
        "mcmc_changed_fraction": "Number of accepted graph-changing proposals divided by all proposals, including burn-in.",
        "rejection_acceptance_fraction": "Independent Q draws passing the prefix divided by the fixed independent proposal budget.",
        "refresh_accepted_per_chain": "Accepted whole-graph Q refreshes across the full run divided by chain count; not distinct chains visited.",
        "node_count_transitions_per_chain": "Total accepted node-count changes across the full run divided by chain count.",
        "scalar_ess_fraction": "ESS per chain and scalar divided by T=thin*ceil(draws/chains), the number of post-burn transition states; median/min over defined entries only.",
        "scalar_ess_undefined_fraction": "Fraction of scalar-chain series with undefined ESS (constant or fewer than four observations). Undefined is never treated as good mixing.",
        "unique_fraction": "Unique hashes divided by retained states; no deduplication is applied to actual samples.",
        "depth_zero": "Unconditional column permutations for recombination or IID Q draws for the MCMC baseline.",
        "partial_runs": "Only completed stage result snapshots are summarized. Missing stages are not represented by zeros.",
        "inference_limit": "No significance tests, confidence intervals, or claims of global MCMC convergence are produced.",
    }
    (args.output / "run_sources.json").write_text(json.dumps({"runs": references, "warnings": warnings}, indent=2) + "\n")
    (args.output / "metric_definitions.json").write_text(json.dumps(definitions, indent=2) + "\n")
    for warning in warnings:
        print(warning, file=sys.stderr)
    print(json.dumps({"runs": len(references), "stage_stream_rows": len(rows), "output": str(args.output.resolve()), "figures": figures}, indent=2))


if __name__ == "__main__":
    main()
