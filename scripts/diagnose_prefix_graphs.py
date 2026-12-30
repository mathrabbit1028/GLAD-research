#!/usr/bin/env python3
"""Audit saved contrasts against fit normals without opening validation or test data.

Each row summarizes one seed, depth and stream. Means give equal weight to
graphs. Each cue's separability is max(AUROC, 1-AUROC) against all fit normals
with half credit for ties. This is a descriptive, in-sample diagnostic.
The out-of-range cue uses extrema from the same fit normals by construction.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import torch
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generation.prefix_conditional import Graph, graph_hash, validate_graph
from src.generation.prefix_conditional.model import PrefixGIN, PrefixGate


def graph_cues(graphs, minimum, maximum):
    rows = []
    for graph in graphs:
        validate_graph(graph)
        degree = graph.a.sum(1)
        outside = ((graph.x < minimum) | (graph.x > maximum)).any(1)
        components = connected_components(graph.a.numpy(), directed=False, return_labels=False)
        rows.append(dict(nodes=graph.num_nodes, mean_degree=float(degree.double().mean()),
                         isolate_fraction=float((degree == 0).double().mean()),
                         disconnected=int(components > 1),
                         attribute_rms=float(graph.x.double().square().mean().sqrt()),
                         outside_node_fraction=float(outside.double().mean())))
    return {key: torch.tensor([row[key] for row in rows], dtype=torch.float64) for key in rows[0]}


def separation(fit, generated):
    """Pairwise ranking with generated graphs as the positive class."""
    diff = generated[:, None] - fit[None, :]
    auc = float(((diff > 0).double() + .5 * (diff == 0)).mean())
    return max(auc, 1 - auc)


def audit_stage(directory, manifest, depth):
    stage = directory / f'depth_{depth}'
    checkpoint = torch.load(stage / 'prefix.pt', map_location='cpu', weights_only=True)
    model = PrefixGIN(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state'])
    gate = PrefixGate.from_checkpoint(model, checkpoint, depth)
    if model.trained_depth != depth - 1:
        raise ValueError(f'Unexpected prefix depth at {stage}')
    fit = [Graph.from_state_dict(state) for state in checkpoint['seed_graphs']]
    if not fit or len(fit) != manifest['fit_normals']:
        raise ValueError(f'Expected all fit normals at {stage}')
    fit_hashes = {graph_hash(graph) for graph in fit}
    minimum, maximum = torch.aminmax(torch.cat([graph.x for graph in fit]), dim=0)
    normal = graph_cues(fit, minimum, maximum)
    for stream in ('training', 'evaluation'):
        path = stage / f'{stream}_graphs.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['generation_gate'] != gate.to_dict() or saved['depth'] != depth:
            raise ValueError(f'Gate metadata mismatch at {path}')
        graphs = [Graph.from_state_dict(state) for state in saved['standardized_graphs']]
        if not graphs or len(graphs) != saved['diagnostics']['retained']:
            raise ValueError(f'Unexpected sample count at {path}')
        passed = int(gate(graphs).sum())
        if passed != len(graphs):
            raise ValueError(f'Only {passed}/{len(graphs)} saved graphs passed at {path}')
        hashes = [graph_hash(graph) for graph in graphs]
        row = dict(dataset=manifest['dataset'], seed=manifest['seed'], depth=depth, stream=stream,
                   method=saved['diagnostics']['method'], threshold=gate.threshold if depth else None,
                   fit_count=len(fit), generated_count=len(graphs), passed=passed,
                   unique=len(set(hashes)), exact_fit_matches=sum(h in fit_hashes for h in hashes))
        for key, values in graph_cues(graphs, minimum, maximum).items():
            row[f'fit_{key}'] = float(normal[key].mean())
            row[f'generated_{key}'] = float(values.mean())
            row[f'separation_{key}'] = separation(normal[key], values)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True, help='Run roots or seed directories')
    parser.add_argument('--output', type=Path, required=True, help='Destination CSV')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    manifests = set()
    for root in args.runs:
        paths = list(root.resolve().rglob('manifest.json'))
        if not paths:
            parser.error(f'No manifests in {root}')
        manifests.update(paths)
    for path in sorted(manifests):
        manifest = json.loads(path.read_text())
        if manifest['status'] != 'completed':
            raise ValueError(f'Incomplete run at {path}')
        for depth in range(manifest['heads']):
            rows.extend(audit_stage(path.parent, manifest, depth))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}, rechecked {sum(r['passed'] for r in rows)} graphs")


if __name__ == '__main__':
    main()
