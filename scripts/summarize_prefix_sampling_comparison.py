#!/usr/bin/env python3
"""Audit and summarize sampler variants applied to exactly the same frozen prefix.

Run with an interpreter containing matplotlib. If PyTorch lives elsewhere, pass
--torch-python /path/to/python; export verification runs in that interpreter on
CPU. The source graphs and checkpoints are read only. Trace occupancy and ESS
describe finite correlated runs and are not convergence or significance tests.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCALARS = ("nodes", "edges", "feature_mean", "feature_rms")
VARIANTS = ("global_refresh", "nodes")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def descriptive(values):
    values = list(values)
    if not values:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"count": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def occupancy(values):
    counts = Counter(values)
    total = sum(counts.values())
    return {"observations": total, "counts": {str(k): counts[k] for k in sorted(counts)},
            "fractions": {str(k): counts[k] / total for k in sorted(counts)}}


def directories(root):
    result = sorted(path.parent for path in Path(root).glob("*/sampling.json"))
    if not result:
        raise ValueError(f"No standalone sampling outputs in {root}")
    return result


def verify_exports(root):
    """Executed in the Torch interpreter, with no CUDA calls."""
    import torch
    from src.generation.prefix_conditional import Graph, AttributeNormalizer
    from src.generation.prefix_conditional.model import PrefixGIN, PrefixGate
    torch.set_num_threads(1)
    records = {}
    for directory in directories(root):
        settings = json.loads((directory / "sampling.json").read_text())
        checkpoint_path = Path(settings["checkpoint"])
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = PrefixGIN(**state["model_config"])
        model.load_state_dict(state["model_state"])
        gate = PrefixGate.from_checkpoint(model, state, settings["depth"])
        normalizer = AttributeNormalizer.from_state_dict(state["normalization"])
        saved = torch.load(directory / "graphs.pt", map_location="cpu", weights_only=True)
        for metadata in (settings, saved):
            if metadata.get("generation_gate", gate.to_dict()) != gate.to_dict():
                raise AssertionError(f"Exported gate differs from the checkpoint: {directory}")
        graphs = [Graph.from_state_dict(g) for g in saved["standardized_graphs"]]
        raw = [normalizer.transform(Graph.from_state_dict(g)) for g in saved["graphs"]]
        valid, raw_valid = gate(graphs).cpu(), gate(raw).cpu()
        seeds = [Graph.from_state_dict(g) for g in state["seed_graphs"]]
        feasible = [g for g, accepted in zip(seeds, gate(seeds).tolist()) if accepted]
        rng = torch.Generator().manual_seed(settings["seed"])
        chosen = torch.randint(len(feasible), (settings["config"]["chains"],), generator=rng).tolist()
        delta = 0.
        if graphs and settings["depth"]:
            delta = float((model.scores(graphs, settings["depth"] - 1) -
                           model.scores(raw, settings["depth"] - 1)).abs().max())
        records[directory.name] = {
            "checkpoint_sha256_actual": digest(checkpoint_path), "retained": len(graphs),
            "generation_gate": gate.to_dict(),
            "gate_quantile": state.get("config", {}).get("gate", {}).get("quantile"),
            "invalid_standardized": int((~valid).sum()), "invalid_raw_roundtrip": int((~raw_valid).sum()),
            "membership_flips": int((valid != raw_valid).sum()), "max_roundtrip_score_difference": delta,
            "retained_node_counts": [g.num_nodes for g in graphs],
            "initial_node_counts": [feasible[i].num_nodes for i in chosen],
            "graphs_sha256": digest(directory / "graphs.pt"),
        }
        if len(graphs) != settings["retained"] or len(raw) != len(graphs):
            raise AssertionError(f"Export count mismatch: {directory}")
        if not bool(valid.all()) or not bool(raw_valid.all()):
            raise AssertionError(f"Saved graph fails its frozen prefix: {directory}")
    return records


def summarize(root, verification):
    runs, rows, chain_rows = [], [], []
    source_signatures, checkpoint_hashes, controlled_settings = set(), set(), set()
    for directory in directories(root):
        sampling_path, trace_path = directory / "sampling.json", directory / "trace.json"
        record = json.loads(sampling_path.read_text())
        trace = json.loads(trace_path.read_text())
        variant = directory.name.rsplit("_seed", 1)[0]
        if variant not in VARIANTS:
            raise ValueError(f"Unexpected variant {variant}")
        config = record["config"]
        check = verification[directory.name]
        if check["checkpoint_sha256_actual"] != record["checkpoint_sha256"]:
            raise AssertionError(f"Checkpoint changed after generation: {directory}")
        checkpoint_hashes.add(record["checkpoint_sha256"])
        source_signatures.add(json.dumps(record["sampler_source_sha256"], sort_keys=True))
        control = {k: config[k] for k in ("chains", "burn_in", "thin", "draws", "rho", "edge_block")}
        control["depth"] = record["depth"]
        controlled_settings.add(json.dumps(control, sort_keys=True))
        by_chain = defaultdict(list)
        for item in trace:
            by_chain[item["chain"]].append(item)
        post_steps = config["thin"] * math.ceil(config["draws"] / config["chains"])
        total_steps = config["burn_in"] + post_steps
        if len(trace) != total_steps * config["chains"] or len(trace) != record["proposals"]:
            raise AssertionError(f"Trace length does not match fixed schedule: {directory}")
        for chain in range(config["chains"]):
            values = by_chain[chain]
            if [r["step"] for r in values] != list(range(1, total_steps + 1)):
                raise AssertionError(f"Incomplete chain trace: {directory} chain {chain}")
        post = [item for item in trace if item["step"] > config["burn_in"]]
        chains, full_transitions, post_transitions = [], 0, 0
        for chain in range(config["chains"]):
            values = by_chain[chain]
            post_values = [r for r in values if r["step"] > config["burn_in"]]
            initial_n = check["initial_node_counts"][chain]
            all_n, post_n = [initial_n] + [r["nodes"] for r in values], [r["nodes"] for r in post_values]
            transitions = sum(a != b for a, b in zip(all_n, all_n[1:]))
            post_changes = sum(all_n[r["step"] - 1] != r["nodes"] for r in post_values)
            full_transitions += transitions
            post_transitions += post_changes
            item = {"variant": variant, "seed": record["seed"], "chain": chain,
                    "initial_nodes": initial_n, "full_node_min": min(all_n), "full_node_max": max(all_n),
                    "full_node_range": max(all_n) - min(all_n), "full_node_transitions": transitions,
                    "post_node_min": min(post_n), "post_node_max": max(post_n),
                    "post_node_range": max(post_n) - min(post_n), "post_node_unique": len(set(post_n)),
                    "post_node_transitions": post_changes, "post_transition_count": len(post_n)}
            for scalar in SCALARS:
                value = record["post_burn_in_ess"][scalar]["per_chain"][chain]
                item[f"{scalar}_ess"] = value
                item[f"{scalar}_ess_fraction"] = value / len(post_n) if value is not None else None
            chains.append(item)
            chain_rows.append(item)
        if full_transitions != record["node_count_transitions"]:
            raise AssertionError(f"Node-count transitions disagree with trace: {directory}")
        row = {"variant": variant, "seed": record["seed"], "depth": record["depth"],
               "gate_mode": check["generation_gate"]["mode"], "gate_quantile": check["gate_quantile"],
               "generation_gate_threshold": check["generation_gate"]["threshold"],
               "chains": config["chains"], "burn_in": config["burn_in"], "thin": config["thin"],
               "retained": record["retained"], "unique_retained": record["unique_retained"],
               "proposals": len(trace), "post_transitions_per_chain": post_steps,
               "changed_fraction_all": record["changed_rate"],
               "changed_fraction_post": sum(r["changed"] for r in post) / len(post),
               "node_transitions_all": full_transitions, "node_transitions_post": post_transitions,
               "node_range_post_median": statistics.median(c["post_node_range"] for c in chains),
               "node_range_post_min": min(c["post_node_range"] for c in chains),
               "node_range_post_max": max(c["post_node_range"] for c in chains),
               "node_mean_post": statistics.mean(r["nodes"] for r in post),
               "node_min_post": min(r["nodes"] for r in post), "node_max_post": max(r["nodes"] for r in post),
               "runtime_seconds": record["elapsed_seconds"],
               "checkpoint_sha256": record["checkpoint_sha256"],
               "all_saved_pass_prefix_cpu": check["invalid_standardized"] == 0,
               "all_raw_roundtrip_pass_prefix_cpu": check["invalid_raw_roundtrip"] == 0,
               "raw_membership_flips": check["membership_flips"],
               "refresh_proposals": record["moves"]["refresh"]["proposals"],
               "refresh_accepted": record["moves"]["refresh"]["accepted"],
               "node_move_proposals": record["moves"].get("node_birth_death", {}).get("proposals", 0),
               "node_move_accepted": record["moves"].get("node_birth_death", {}).get("accepted", 0)}
        for scalar in SCALARS:
            ratios = [c[f"{scalar}_ess_fraction"] for c in chains if c[f"{scalar}_ess_fraction"] is not None]
            row[f"{scalar}_ess_fraction_median"] = statistics.median(ratios) if ratios else None
            row[f"{scalar}_ess_undefined_chains"] = config["chains"] - len(ratios)
        rows.append(row)
        runs.append({"directory": str(directory.resolve()), "summary": row, "config": config,
                     "chains": chains, "post_node_occupancy": occupancy(r["nodes"] for r in post),
                     "retained_node_occupancy": occupancy(check["retained_node_counts"]),
                     "export_verification": check, "sampling_sha256": digest(sampling_path),
                     "trace_sha256": digest(trace_path), "sampler_source_sha256": record["sampler_source_sha256"]})
    if len(checkpoint_hashes) != 1 or len(source_signatures) != 1 or len(controlled_settings) != 1:
        raise AssertionError("Runs must share checkpoint, sampler implementation, and all non-mixture settings")
    seeds = {variant: sorted(r["seed"] for r in rows if r["variant"] == variant) for variant in VARIANTS}
    if seeds[VARIANTS[0]] != seeds[VARIANTS[1]] or not seeds[VARIANTS[0]]:
        raise AssertionError("Both variants must have matching nonempty sampler seed sets")
    for seed in seeds[VARIANTS[0]]:
        paired = [r for r in runs if r["summary"]["seed"] == seed]
        if paired[0]["export_verification"]["initial_node_counts"] != paired[1]["export_verification"]["initial_node_counts"]:
            raise AssertionError("Paired sampler seeds did not start at the same node counts")
    aggregates = {}
    for variant in VARIANTS:
        subset = [r for r in runs if r["summary"]["variant"] == variant]
        variant_chains = [c for r in subset for c in r["chains"]]
        node_counts = Counter()
        for run in subset:
            node_counts.update({int(n): count for n, count in run["post_node_occupancy"]["counts"].items()})
        observation_count = sum(node_counts.values())
        aggregates[variant] = {
            "seeds": seeds[variant], "run_count": len(subset), "chain_count": len(variant_chains),
            "post_node_occupancy": {"observations": observation_count, "counts": dict(sorted(node_counts.items())),
                                     "fractions": {n: c / observation_count for n, c in sorted(node_counts.items())}},
            "post_node_range": descriptive(c["post_node_range"] for c in variant_chains),
            "changed_fraction_all": descriptive(r["summary"]["changed_fraction_all"] for r in subset),
            "changed_fraction_post": descriptive(r["summary"]["changed_fraction_post"] for r in subset),
            "runtime_seconds": descriptive(r["summary"]["runtime_seconds"] for r in subset),
            "node_transitions_all": sum(r["summary"]["node_transitions_all"] for r in subset),
            "node_transitions_post": sum(r["summary"]["node_transitions_post"] for r in subset),
            "retained": sum(r["summary"]["retained"] for r in subset),
            "refresh_accepted": sum(r["summary"]["refresh_accepted"] for r in subset),
            "ess_fraction": {scalar: {**descriptive(c[f"{scalar}_ess_fraction"] for c in variant_chains
                                                       if c[f"{scalar}_ess_fraction"] is not None),
                                       "undefined_chains": sum(c[f"{scalar}_ess_fraction"] is None for c in variant_chains)}
                             for scalar in SCALARS}}
    comparison = {
        "checkpoint_sha256": next(iter(checkpoint_hashes)), "same_sampler_source": True,
        "controlled_settings": json.loads(next(iter(controlled_settings))), "paired_sampler_seeds": seeds[VARIANTS[0]],
        "verified_graph_count": sum(check["retained"] for check in verification.values()),
        "raw_membership_flips": sum(check["membership_flips"] for check in verification.values()),
        "variants": aggregates, "runs": runs,
        "definitions": {
            "node_occupancy": "Histogram of all post-burn transition states, including repeated states; not an IID sample count.",
            "node_range": "Per-chain maximum minus minimum N among the post-burn transition states.",
            "ess_fraction": "Stored scalar ESS divided by the post-burn transition count per chain.",
            "undefined_ess": "Constant or too-short traces have undefined ESS. They are not assigned ESS=0 or treated as evidence of good mixing.",
            "runtime": "Sampling elapsed seconds reported by the CLI; excludes model restore and export.",
            "changed_fraction": "Accepted proposals that alter X or A, divided by all proposals; all and post-burn versions are distinct.",
            "comparison_scope": "Same fixed prefix and Q; mixture weights differ. Local node moves replace some pCN/edge-refresh probability.",
            "limitations": "Paired sampler runs are descriptive. N movement and scalar ESS do not prove global convergence or agreement with the conditional target distribution.",
        }}
    return rows, chain_rows, comparison


def plot(comparison, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    colors = {"global_refresh": "#3767AD", "nodes": "#C65A2D"}
    labels = {"global_refresh": "Refresh-only N moves", "nodes": "+ local birth/death"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 180})
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    settings = comparison["runs"][0]["summary"]
    chains = comparison["variants"][VARIANTS[0]]["chain_count"]
    node_support = [int(n) for variant in VARIANTS
                    for n in comparison["variants"][variant]["post_node_occupancy"]["fractions"]]
    nodes = list(range(min(node_support), max(node_support) + 1))
    for variant in VARIANTS:
        histogram = {int(n): value for n, value in comparison["variants"][variant]["post_node_occupancy"]["fractions"].items()}
        axes[0, 0].plot(nodes, [histogram.get(n, 0.) for n in nodes], drawstyle="steps-mid",
                        color=colors[variant], linewidth=1.7, label=labels[variant])
    axes[0, 0].set(title="A. Post-burn node-count occupancy", xlabel="Number of nodes N", ylabel="Fraction of recorded transition states")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(frameon=False, fontsize=9)
    for index, variant in enumerate(VARIANTS):
        values = [c["post_node_range"] for run in comparison["runs"] if run["summary"]["variant"] == variant for c in run["chains"]]
        positions = [index + ((i % 12) - 5.5) * .025 for i in range(len(values))]
        axes[0, 1].scatter(positions, values, color=colors[variant], s=28, alpha=.65)
        median = statistics.median(values)
        axes[0, 1].hlines(median, index - .22, index + .22, color="black", linewidth=2)
        axes[0, 1].text(index + .25, median, f"median {median:g}", va="center", fontsize=9)
    axes[0, 1].set(title=f"B. Within-chain N movement ({chains} chains per variant)", ylabel="Post-burn max(N) - min(N)", xticks=[0, 1],
                   xticklabels=["Refresh only", "+ node moves"], xlim=(-.45, 1.8))
    ess_axis = axes[1, 0]
    for scalar_index, scalar in enumerate(SCALARS):
        for variant_index, variant in enumerate(VARIANTS):
            values = [c[f"{scalar}_ess_fraction"] for run in comparison["runs"] if run["summary"]["variant"] == variant
                      for c in run["chains"] if c[f"{scalar}_ess_fraction"] is not None]
            position = scalar_index + (-.17 if variant_index == 0 else .17)
            if values:
                box = ess_axis.boxplot([values], positions=[position], widths=.27, patch_artist=True,
                                      manage_ticks=False, showfliers=True, medianprops={"color": "black"},
                                      flierprops={"markersize": 3, "markeredgecolor": colors[variant], "alpha": .5})
                box["boxes"][0].set(facecolor=colors[variant], alpha=.7)
            else:
                ess_axis.annotate("undefined", (position, .7), xycoords=("data", "axes fraction"),
                                  ha="center", va="bottom", fontsize=8, color=colors[variant])
    ess_axis.set(title=f'C. Scalar ESS / {settings["post_transitions_per_chain"]} post-burn states',
                 ylabel="Per-chain ESS fraction", xticks=range(4),
                 xticklabels=["Nodes", "Edges", "Attribute\nmean", "Attribute\nRMS"], xlim=(-.6, 3.6))
    ess_axis.set_ylim(bottom=0)
    ess_axis.yaxis.set_major_formatter(PercentFormatter(1))
    for variant in VARIANTS:
        selected = [run["summary"] for run in comparison["runs"] if run["summary"]["variant"] == variant]
        axes[1, 1].scatter([row["runtime_seconds"] for row in selected], [row["changed_fraction_all"] for row in selected],
                           s=65, color=colors[variant], label=labels[variant])
        for row in selected:
            axes[1, 1].annotate(str(row["seed"]), (row["runtime_seconds"], row["changed_fraction_all"]),
                                xytext=(4, 5), textcoords="offset points", fontsize=8)
    axes[1, 1].set(title="D. Sampling cost and actual graph changes", xlabel="Sampling time (seconds)", ylabel="Changed proposals / all proposals")
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].margins(x=.2, y=.2)
    for axis in axes.flat:
        axis.grid(alpha=.18)
    figure.suptitle("Testing local node-count moves with the same frozen GIN prefix\n"
                    f'Heads 0–{settings["depth"] - 1}, {settings["gate_mode"]} threshold '
                    f'{settings["generation_gate_threshold"]:.6g}, {len(comparison["paired_sampler_seeds"])} paired seeds',
                    fontsize=15, fontweight="bold")
    figure.supxlabel("Fixed-time states include repeats. Occupancy and scalar ESS do not establish global convergence.", fontsize=9)
    paths = []
    for suffix in ("png", "pdf"):
        path = output / f"fixed_prefix_comparison.{suffix}"
        figure.savefig(path)
        paths.append(str(path.resolve()))
    plt.close(figure)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--torch-python", default=sys.executable, help="Interpreter with the experiment's PyTorch environment")
    parser.add_argument("--verify-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify_exports(args.runs), allow_nan=False))
        return
    if args.output is None:
        parser.error("--output is required")
    process = subprocess.run([args.torch_python, str(Path(__file__).resolve()), "--runs", str(args.runs.resolve()), "--verify-only"],
                             capture_output=True, text=True, check=True)
    verification = json.loads(process.stdout)
    rows, chains, comparison = summarize(args.runs, verification)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, values in (("summary.csv", rows), ("chain_metrics.csv", chains)):
        with (args.output / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    comparison["analysis_script_sha256"] = digest(__file__)
    comparison["figures"] = [] if args.no_plots else plot(comparison, args.output)
    write_json(args.output / "comparison.json", comparison)
    print(json.dumps({"runs": len(rows), "verified_graphs": comparison["verified_graph_count"],
                      "variants": comparison["variants"], "output": str(args.output.resolve()),
                      "figures": comparison["figures"]}, indent=2))


if __name__ == "__main__":
    main()
