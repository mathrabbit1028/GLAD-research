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
    "retained", "unique_retained", "unique_fraction", "proposals", "chains",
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
    validation = stage.get("scores", {}).get("validation_normal", {})
    diagnostic = stage.get("diagnostics", {})
    rejection = stage.get("rejection", {})
    return {
        "dataset": manifest["dataset"], "variant": run.parent.name, "run_root": str(run.parent), "run_directory": str(run),
        "seed": manifest["seed"], "run_status": manifest.get("status", "unknown"),
        "depth": stage["depth"], "stream": stream, "sampling_method": sampling.get("method"),
        "retained": sampling.get("retained"), "unique_retained": sampling.get("unique_retained"),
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
    figure, grid = plt.subplots(4, 2, figsize=(12, 13), constrained_layout=True)
    axes = grid.flatten()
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
    titles = ["Independent Q rejection acceptance", "MCMC transitions that change the graph",
              "External-normal coverage after training head n", "Full-Q refresh and node-count movement",
              "Unique / retained graph states", "Scalar ESS / post-burn transition count",
              "Undefined scalar-chain ESS entries"]
    all_depths = sorted({row["depth"] for row in rows})
    for i, axis in enumerate(axes[:7]):
        axis.set_title(titles[i], loc="left", fontweight="bold", fontsize=11)
        axis.set_xlabel("Stage n (generation uses heads < n)")
        axis.set_xticks(all_depths)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=.2)
        if i not in (0, 3, 5):
            axis.set_ylim(-.035, 1.035)
        if i != 3:
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_yscale("symlog", linthresh=.001)
    axes[0].set_ylim(-.00012, 1.3)
    axes[0].set_yticks([0, .001, .01, .1, 1])
    axes[0].set_yticklabels(["0%", "0.1%", "1%", "10%", "100%"])
    axes[0].set_ylabel("Accepted / independent proposals")
    axes[1].set_ylabel("Changed / all transition proposals")
    axes[2].set_ylabel("Pass saved normal gate using heads 0,...,n")
    axes[3].set_ylabel("Events / chain")
    axes[3].set_ylim(bottom=-.025)
    axes[4].set_ylabel("Unique states / retained states")
    axes[5].set_ylabel("Median (solid), minimum (dashed)")
    axes[5].set_ylim(bottom=-.002)
    axes[6].set_ylabel("Constant or too-short series")
    for i in (1, 3, 5, 6):
        axes[i].annotate("Stage 0: IID; MCMC metric not applicable", xy=(.02, .03), xycoords="axes fraction", fontsize=8, color=".35")
    axes[7].axis("off")
    handles = [Line2D([], [], color=colors[(root, seed)], marker="o", label=f"{Path(root).name} / seed {seed}") for root, seed in runs]
    axes[7].legend(handles=handles, loc="upper left", frameon=False, title=dataset, fontsize=8)
    counts = sorted({row["external_normal_count"] for row in rows if row["external_normal_count"] is not None})
    notes = ("MCMC panels use the independent restart.\n"
             "Rejection acceptance and MCMC validity are different metrics.\n"
             "Movement: solid = accepted full-Q refreshes;\n"
             "dashed = changes in node count, both divided by chain count.\n"
             "ESS is normalized by all post-burn transitions per chain,\n"
             "not the number of retained/thinned graph states.\n"
             "Median/min exclude undefined ESS; missing fraction shown.\n"
             "Duplicate states remain in the sampling output.\n"
             "These are descriptive runs, not convergence/significance tests.\n"
             f"External normal sample counts across runs: {counts}")
    axes[7].text(0, max(.42, .84 - .085 * len(runs)), notes, transform=axes[7].transAxes, va="top", fontsize=8.5, linespacing=1.45)
    figure.suptitle(f"{dataset}: prefix-conditional graph generation diagnostics", fontsize=16, fontweight="bold")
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
        "normal_gate": "Uses the saved composite-score gate for new runs; historical runs without gate metadata use the per-head intersection.",
        "independent_restart": "Fresh MCMC chains (or IID Q draws at n=0), distinct from the background used to fit the current head.",
        "mcmc_changed_fraction": "Number of accepted graph-changing proposals divided by all proposals, including burn-in.",
        "rejection_acceptance_fraction": "Independent Q draws passing the prefix divided by the fixed independent proposal budget.",
        "refresh_accepted_per_chain": "Accepted whole-graph Q refreshes across the full run divided by chain count; not distinct chains visited.",
        "node_count_transitions_per_chain": "Total accepted node-count changes across the full run divided by chain count.",
        "scalar_ess_fraction": "ESS per chain and scalar divided by T=thin*ceil(draws/chains), the number of post-burn transition states; median/min over defined entries only.",
        "scalar_ess_undefined_fraction": "Fraction of scalar-chain series with undefined ESS (constant or fewer than four observations). Undefined is never treated as good mixing.",
        "unique_fraction": "Unique hashes divided by retained states; no deduplication is applied to actual samples.",
        "depth_zero": "IID Q sampling without prefix constraints; MCMC movement and ESS metrics are not applicable, represented as blank CSV fields.",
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
