#!/usr/bin/env python3
"""Verify the Q95 recombination experiment using fit and calibration normals only."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import GraphFeatures, load_tu_dataset
from src.generation.prefix_conditional import Graph, AttributeNormalizer, graph_hash, validate_graph
from src.generation.prefix_conditional.experiment import from_pyg, write_json
from src.generation.prefix_conditional.model import PrefixGIN, PrefixGate

STREAMS = ('training', 'evaluation')


def check(condition, path, message):
    if not condition:
        raise ValueError(f'{path}: {message}')


def exact(left, right, path):
    """Compare nested tensor collections including tensor dtypes."""
    torch.testing.assert_close(left, right, rtol=0, atol=0, msg=lambda error: f'{path}: {error}')


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def read_reference(run, meta, split, config):
    fit, cal = split['fit_indices'], split['gate_calibration_indices']
    train = set(split['train_indices'])
    check(len(set(fit)) == len(fit) == meta['fit_normals'] and
          len(set(cal)) == len(cal) == meta['calibration_normals'] and
          set(fit).isdisjoint(cal) and set(fit + cal) == train and
          train.isdisjoint(split['test_indices'] + split['validation_indices']), run, 'invalid split')
    root = ROOT / config['data_root']
    data_path = root / meta['dataset'] / 'processed/data.pt'
    check(hashlib.sha256(data_path.read_bytes()).hexdigest() == meta['data_sha256'], run, 'dataset hash')
    dataset = GraphFeatures(load_tu_dataset(root, meta['dataset']), 'tu_attributes')
    raw = {}
    for index in fit + cal:
        record = dataset[index]
        check(int(record.y.item()) == int(split['normal_label']), run, 'non-normal training example')
        raw[index] = from_pyg(record, config['max_nodes'])
    normalizer = AttributeNormalizer.fit([raw[index] for index in fit])
    anchors = {index: normalizer.transform(raw[index]) for index in fit}
    return normalizer, anchors, [normalizer.transform(raw[index]) for index in cal]


def restore(state, path, depth):
    check(state['role'] == 'frozen_prefix_generation', path, 'checkpoint role')
    model = PrefixGIN(**state['model_config'])
    model.load_state_dict(state['model_state'])
    model.eval().requires_grad_(False)
    check(model.trained_depth == depth and len(state['prefix_gates']) == depth + 2, path, 'depth')
    check(state['config']['gate'] == {'mode': 'composite', 'quantile': .95}, path, 'Q95 config')
    check(str(model.score_dtype) == 'torch.' + state['config']['model']['score_dtype'], path, 'score dtype')
    gate = PrefixGate.from_checkpoint(model, state, depth + 1)
    check(gate.mode == 'composite', path, 'gate mode')
    return gate


def verify_q95(gate, calibration, path):
    depth = gate.depth - 1
    if depth < 0:
        check(gate(calibration).all(), path, 'unconditional gate')
        return
    scores = gate.model.scores(calibration, depth)
    check(torch.isfinite(scores).all() and scores.dtype == gate.model.score_dtype, path, 'invalid scores')
    combined = 1 - (1 - scores).prod(dim=1)
    expected = float(torch.quantile(combined, .95, interpolation='linear'))
    check(expected == gate.threshold, path, f'expected {expected}, saved {gate.threshold}')
    exact(gate(calibration), combined <= expected, path)
    return expected


def degree_attributes(graph):
    return Counter(zip(graph.a.sum(1).tolist(), map(tuple, graph.x.tolist())))


def verify_stream(stage, name, before, after, normalizer, anchors):
    path = stage / f'{name}_graphs.pt'
    data = load(path)
    trace = json.loads((stage / f'{name}_trace.json').read_text())
    depth = before.depth
    check(data['generation_gate'] == before.to_dict() and data['depth'] == depth and
          data['required_prefix_heads'] == list(range(depth)), path, 'generation gate metadata')
    exact(data['normalization'], normalizer.state_dict(), path)
    check(0 < len(trace) == len(data['graphs']) == len(data['standardized_graphs']) ==
          data['diagnostics']['retained'], path, 'sample and trace lengths')
    standard, restored = [], []
    counts = Counter()
    max_error = 0.
    unchanged = 0
    for i, (entry, graph, original) in enumerate(zip(trace, data['standardized_graphs'], data['graphs'])):
        index = entry['anchor_id']
        check(index in anchors, path, f'sample {i} has non-fit anchor {index}')
        counts[index] += 1
        anchor = anchors[index]
        graph = validate_graph(Graph.from_state_dict(graph))
        raw = validate_graph(Graph.from_state_dict(original))
        exact(graph.a, anchor.a, path)
        exact(raw.state_dict(), normalizer.inverse_transform(graph).state_dict(), path)
        if depth == 0:
            exact(graph.x.sort(dim=0).values, anchor.x.sort(dim=0).values, path)
        else:
            check(degree_attributes(graph) == degree_attributes(anchor), path,
                  f'sample {i} changed the degree-attribute multiset')
        # Verify the moment that rules out a permutation of the entire graph.
        x = torch.stack((anchor.x, graph.x)).double()
        moment = x.transpose(1, 2) @ (x if depth == 0 else anchor.a.double() @ x)
        check(not torch.allclose(moment[0], moment[1], rtol=1e-9, atol=1e-10), path,
              f'sample {i} has unchanged moment')
        unchanged += int(torch.equal(anchor.x, graph.x))
        standard.append(graph)
        restored.append(normalizer.transform(raw))
        max_error = max(max_error, float((graph.x - restored[-1].x).abs().max()))
    check(before(standard).all() and after(standard).all(), path, 'standardized sample failed prefix')
    unique = len({graph_hash(g) for g in standard})
    check(unique == len(standard), path, 'duplicate contrast in stream')
    raw_pass = before(restored)
    exact(raw_pass, after(restored), path)
    if depth:
        exact(before.model.scores(standard, depth - 1), after.model.scores(standard, depth - 1), path)
    # A paired check avoids treating small changes in the source pool as signal.
    sources = [anchors[t['anchor_id']] for t in trace]
    delta = after.model.scores(standard, depth)[:, depth] - after.model.scores(sources, depth)[:, depth]
    return dict(samples=len(standard), unique=unique, current_head_increases=int((delta > 0).sum()),
                current_head_ties=int((delta == 0).sum()),
                unchanged_anchors=unchanged, distinct_anchors=len(counts), anchor_counts=dict(sorted(counts.items())),
                standardized_passed=len(standard), raw_roundtrip_passed=int(raw_pass.sum()),
                raw_boundary_flips=int((~raw_pass).sum()), max_raw_roundtrip_feature_error=max_error)


def audit_run(run):
    meta = json.loads((run / 'manifest.json').read_text())
    split = json.loads((run / 'split.json').read_text())
    check(meta['status'] == 'completed' and len(meta['stages']) == meta['heads'], run, 'incomplete run')
    first = load(run / 'depth_0/prefix.pt')
    normalizer, anchors, calibration = read_reference(run, meta, split, first['config']['dataset'])
    indices = split['fit_indices']
    middle = len(indices) // 2
    pools = {'training': set(indices[:middle]), 'evaluation': set(indices[middle:])}
    targets = dict(training=first['config']['sampler']['draws'],
                   evaluation=first['config']['evaluation']['independent_draws'])
    used = {key: set() for key in STREAMS}
    stages = []
    previous = None
    for depth, results in enumerate(meta['stages']):
        stage = run / f'depth_{depth}'
        prefix, saved = load(stage / 'prefix.pt'), load(stage / 'model.pt')
        before = restore(prefix, stage, depth - 1)
        current = restore(saved, stage, depth)
        after = PrefixGate.from_checkpoint(current.model, saved, depth)
        for state in (prefix, saved):
            check(state['config'] == first['config'] and state['model_config'] == first['model_config'],
                  stage, 'configuration changed')
            check(state['seed_graph_ids'] == list(anchors), stage, 'fit indices changed')
            exact(state['seed_graphs'], [g.state_dict() for g in anchors.values()], stage)
            exact(state['normalization'], normalizer.state_dict(), stage)
        if previous is not None:
            exact(prefix['model_state'], previous['model_state'], stage)
            check(prefix['prefix_gates'] == previous['prefix_gates'], stage, 'previous gates changed')
        check(saved['prefix_gates'][:-1] == prefix['prefix_gates'], stage, 'frozen gate changed')
        check(results['generation_gate'] == before.to_dict() == after.to_dict() and
              results['next_gate'] == current.to_dict(), stage, 'manifest gates')
        update = ('input.' if depth == 0 else f'blocks.{depth - 1}.', f'heads.{depth}.')
        for key, value in prefix['model_state'].items():
            final = saved['model_state'][key]
            if key == 'offsets':
                exact(value[:depth], final[:depth], stage)
                exact(value[depth + 1:], final[depth + 1:], stage)
            elif key != '_trained_depth' and not key.startswith(update):
                exact(value, final, stage)
        verify_q95(before, calibration, stage)
        q95 = verify_q95(current, calibration, stage)
        streams = {key: verify_stream(stage, key, before, after, normalizer, anchors) for key in STREAMS}
        feasible = {idx for idx, ok in zip(anchors, before(list(anchors.values())).tolist()) if ok}
        for key in STREAMS:
            check(streams[key]['samples'] == targets[key], stage, f'{key} draw count')
            check((feasible & pools[key]).issuperset(streams[key]['anchor_counts']), stage,
                  f'anchor outside the passing {key} pool')
            used[key].update(streams[key]['anchor_counts'])
        check(used['training'].isdisjoint(used['evaluation']), stage, 'overlapping anchor pools')
        stages.append(dict(depth=depth, generation_gate=before.to_dict(), next_gate=current.to_dict(),
                           calibration_q95=q95, streams=streams))
        previous = saved
    return dict(dataset=meta['dataset'], seed=meta['seed'], run=str(run), score_dtype=str(current.model.score_dtype),
                fit_normals=len(anchors), calibration_normals=len(calibration),
                distinct_anchors={k: len(v) for k, v in used.items()}, stages=stages)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    directories = set()
    for root in args.runs:
        found = {path.parent for path in root.resolve().rglob('manifest.json')}
        if not found:
            parser.error(f'No run manifests in {root}')
        directories.update(found)
    runs = [audit_run(directory) for directory in sorted(directories)]
    stages = [stage for run in runs for stage in run['stages']]
    streams = [stream for stage in stages for stream in stage['streams'].values()]
    totals = dict(runs=len(runs), stages=len(stages), checkpoints=2 * len(stages))
    totals.update({key: sum(stage['streams'][key]['samples'] for stage in stages) for key in STREAMS})
    for key in ('samples', 'standardized_passed', 'raw_roundtrip_passed', 'raw_boundary_flips', 'unchanged_anchors'):
        totals[key] = sum(stream[key] for stream in streams)
    totals['max_raw_roundtrip_feature_error'] = max(s['max_raw_roundtrip_feature_error'] for s in streams)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(device='cpu', calibration_source='gate_calibration_indices',
               quantile=.95, interpolation='linear', frozen_prefix_exact=True, anchor_invariants_verified=True,
               disjoint_training_evaluation_anchors=True, totals=totals, runs=runs))
    print(json.dumps(totals, indent=2))
    check(totals['raw_boundary_flips'] == 0, args.output, 'raw roundtrip changed gate membership')


if __name__ == '__main__':
    main()
