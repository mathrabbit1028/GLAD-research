"""Normal-only experiments for the conditional graph sampler, not a benchmark adapter."""
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import traceback

import torch
import yaml

from src.data.dataset import GraphFeatures, load_tu_dataset, make_split
from src.utils.seed import set_seed
from . import (Graph, AttributeNormalizer, BaseGraphDistribution, SamplerConfig,
               SamplingResult, sample_conditional, sample_rejection, validate_graph)
from .model import PrefixGIN, PrefixGate, fit_stage
from .recombination import RecombinationConfig, sample_recombined


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def from_pyg(graph, max_nodes):
    n = int(graph.num_nodes)
    if n > max_nodes:
        raise ValueError(f'Graph with {n} nodes exceeds max_nodes={max_nodes}; no truncation')
    a = torch.zeros(n, n)
    if graph.edge_index.numel():
        if torch.unique(graph.edge_index.T, dim=0).shape[0] != graph.edge_index.shape[1]:
            raise ValueError('Duplicate directed entries in edge_index')
        a[graph.edge_index[0], graph.edge_index[1]] = 1
    return validate_graph(Graph(graph.x.detach().cpu().float(), a))


def graph_summary(graphs):
    if not graphs:
        return {'count': 0}
    columns = {'nodes': [g.num_nodes for g in graphs],
               'edges': [float(g.a.sum()) / 2 for g in graphs],
               'density': [float(g.a.sum()) / max(1, g.num_nodes * (g.num_nodes - 1)) for g in graphs],
               'feature_mean': [float(g.x.mean()) for g in graphs],
               'feature_rms': [float(g.x.square().mean().sqrt()) for g in graphs]}
    result = {'count': len(graphs)}
    for key, values in columns.items():
        t = torch.tensor(values, dtype=torch.float64)
        result[key] = dict(mean=float(t.mean()), std=float(t.std(unbiased=False)),
                           min=float(t.min()), max=float(t.max()))
    return result


def gate_options(config):
    # Configs made before the composite-gate change retain their original meaning.
    if 'gate' not in config and config.get('version', 1) >= 2:
        raise ValueError('Config version 2 or later requires an explicit gate definition')
    return config.get('gate', {'mode': 'all_heads', 'threshold': .5})


@torch.no_grad()
def score_summary(model, graphs, depth, gate):
    if not graphs:
        return {'count': 0}
    scores = model.scores(graphs, depth).cpu()
    return dict(count=len(graphs), mean_by_depth=scores.mean(0).tolist(),
                pass_fraction_by_depth=(scores <= .5).float().mean(0).tolist(),
                joint_pass_fraction=float((scores <= .5).all(1).float().mean()),
                normal_gate=gate.to_dict(),
                prefix_pass_fraction=float(gate(graphs).float().mean()),
                combined_score_mean=float(model.combine_scores(scores).mean()))


@torch.no_grad()
def learning_diagnostics(model, depth, fit, validation, background, evaluation, gate):
    """Held-out normals and fresh samples describe utility; never affect generation."""
    from sklearn.metrics import roc_auc_score
    valid = [g for g, passed in zip(validation, gate(validation).cpu().tolist()) if passed]
    out = dict(normal_validation_count=len(validation), prefix_passing_validation_count=len(valid),
               current_head_auc=None, lower_readout_mean_shift=None,
               note='Readout shift is descriptive; Generated examples may share an anchor or chain.')
    if not valid or not evaluation:
        return out
    left = model.scores(valid, depth)[:, depth].cpu().tolist()
    right = model.scores(evaluation, depth)[:, depth].cpu().tolist()
    out['current_head_auc'] = float(roc_auc_score([0] * len(left) + [1] * len(right), left + right))
    out['current_head_background_alarm_fraction'] = sum(v > .5 for v in right) / len(right)
    out['current_head_normal_alarm_fraction'] = sum(v > .5 for v in left) / len(left)
    if depth and len(valid) >= 2:
        reference = model.features(valid, depth - 1).cpu()
        generated = model.features(evaluation, depth - 1).cpu()
        # Fixed fit-normal scale avoids fitting a noisy 10-graph scale on validation.
        scale = model.features(fit, depth - 1).cpu().std(0, unbiased=False).clamp_min(.01)
        shift = ((generated.mean(0) - reference.mean(0)) / scale).square().mean(-1).sqrt()
        out['lower_readout_mean_shift'] = shift.tolist()
        out['readout_scale_floor'] = .01
    return out


def save_samples(path, result, normalizer, depth, prefix_checkpoint, gate_definition=None):
    torch.save(dict(version=2 if gate_definition is not None else 1,
                    role='conditional_contrastive_background', depth=depth,
                    required_prefix_heads=list(range(depth)), prefix_checkpoint=str(prefix_checkpoint),
                    generation_gate=gate_definition,
                    graphs=[normalizer.inverse_transform(g).state_dict() for g in result.samples],
                    standardized_graphs=[g.state_dict() for g in result.samples],
                    final_states=[g.state_dict() for g in result.final_states],
                    normalization=normalizer.state_dict(), diagnostics=result.diagnostics), path)


def checkpoint(path, model, base, normalizer, fit, ids, config, gates):
    torch.save(dict(version=2, role='frozen_prefix_generation', model_config=model.get_config(),
                    prefix_gates=[gate.to_dict() for gate in gates],
                    model_state=model.state_dict(), base=base.state_dict() if base else None, normalization=normalizer.state_dict(),
                    seed_graphs=[g.state_dict() for g in fit], seed_graph_ids=ids, config=config), path)


def run_seed(config, dataset_name, seed, output, device, root, log=print):
    output, root = Path(output), Path(root)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite experiment: {output}')
    output.mkdir(parents=True)
    set_seed(seed)
    start = time.monotonic()
    dataset_cfg = config['dataset']
    data_root = Path(dataset_cfg['data_root'])
    data_root = data_root if data_root.is_absolute() else root / data_root
    dataset = GraphFeatures(load_tu_dataset(data_root, dataset_name), 'tu_attributes')
    split = make_split(dataset, seed, dataset_cfg['normal_train_fraction'],
                       'remaining_normals_plus_all_anomalies', dataset_cfg['normal_validation_fraction'],
                       dataset_cfg['normal_label'])
    # Split construction reads labels through the shared loader. Test graph
    # features are never used for fitting, generation, calibration or evaluation.
    train_ids = split['train_indices']
    order = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(seed + 1001)).tolist()
    n_cal = max(2, int(len(train_ids) * dataset_cfg['internal_calibration_fraction']))
    if len(train_ids) - n_cal < 4:
        raise ValueError('Need at least four fit normals and two calibration normals')
    calibration_ids = [train_ids[i] for i in order[:n_cal]]
    fit_ids = [train_ids[i] for i in order[n_cal:]]
    def read(ids):
        return [from_pyg(dataset[i], dataset_cfg['max_nodes']) for i in ids]
    raw_fit, raw_cal, raw_val = read(fit_ids), read(calibration_ids), read(split['validation_indices'])
    normalizer = AttributeNormalizer.fit(raw_fit)
    fit, calibration, validation = [[normalizer.transform(g) for g in graphs] for graphs in (raw_fit, raw_cal, raw_val)]
    recombine = config['sampler'].get('method') == 'recombination'
    base = None if recombine else BaseGraphDistribution.fit(fit, max_nodes=dataset_cfg['max_nodes'], **config['base'])
    model = PrefixGIN(dataset.num_features, **config['model']).to(device)
    # Validate the selected definition before saving any checkpoints or generating.
    gates = [PrefixGate.for_next_stage(model, calibration, **gate_options(config))]
    sampler_type = RecombinationConfig if recombine else SamplerConfig
    sampler_cfg = sampler_type(**config['sampler']).validate()
    eval_cfg = replace(sampler_cfg, draws=config['evaluation']['independent_draws'])
    write_json(output / 'split.json', {**split, 'fit_indices': fit_ids, 'gate_calibration_indices': calibration_ids})
    (output / 'resolved_config.yaml').write_text(yaml.safe_dump({**config, 'dataset_name': dataset_name,
                                                               'seed': seed, 'device': str(device)}, sort_keys=False))
    sources = [*sorted((root / 'src/generation').rglob('*.py')),
               root / 'src/data/dataset.py', root / 'src/utils/seed.py', root / 'src/utils/device.py',
               root / 'scripts/run_prefix_conditional.py', root / 'scripts/sample_prefix_graphs.py',
               root / 'configs/generation/prefix_conditional.yaml',
               root / 'docs/gin_scale_controlled_anomaly_proposal.md']
    if recombine:
        sources.extend([root / 'configs/generation/prefix_recombination.yaml',
                        root / 'docs/gin_prefix_recombination.md'])
    hashes = {}
    for source in sources:
        relative = source.relative_to(root)
        target = output / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = dict(status='running', dataset=dataset_name, seed=seed, input_dim=dataset.num_features,
                    fit_normals=len(fit), calibration_normals=len(calibration), validation_normals=len(validation),
                    layers=model.layers, heads=model.layers + 1, device=str(device),
                    generation_gate=gate_options(config),
                    gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None, torch=str(torch.__version__),
                    source_sha256=hashes,
                    data_sha256=hashlib.sha256((data_root / dataset_name / 'processed/data.pt').read_bytes()).hexdigest(),
                    base=base.metadata if base else None, base_node_support=[base.n_min, base.n_max] if base else None,
                    generator='recombination' if recombine else 'prefix_conditional_mcmc',
                    test_graph_features_used=False, actual_anomalies_used=False,
                    sampling_graph_operations='cpu', prefix_and_training_device=str(device), stages=[])
    write_json(output / 'manifest.json', manifest)
    try:
        for depth in range(model.layers + 1):
            stage_start = time.monotonic()
            directory = output / f'depth_{depth}'
            directory.mkdir()
            prefix_path = directory / 'prefix.pt'
            checkpoint(prefix_path, model, base, normalizer, fit, fit_ids, config, gates)
            gate = gates[depth]
            passed = gate(fit).cpu().tolist()
            split_at = len(fit) // 2
            train_seeds = [g for g, ok in zip(fit[:split_at], passed[:split_at]) if ok]
            eval_seeds = [g for g, ok in zip(fit[split_at:], passed[split_at:]) if ok]
            overlap = not train_seeds or not eval_seeds
            feasible = [g for g, ok in zip(fit, passed) if ok]
            if depth and not feasible:
                raise RuntimeError(f'No fit-normal starting graph passes prefix at depth {depth}')
            if overlap and recombine:
                raise RuntimeError('Recombination needs disjoint nonempty train and evaluation anchor pools')
            if overlap:
                train_seeds = eval_seeds = feasible
            log(f'PREFIX {dataset_name} seed={seed} depth={depth} generating; threshold={gate.threshold} '
                f'feasible_normals={sum(passed)}/{len(fit)}', flush=True)
            if recombine:
                anchor_ids = [idx for idx, ok in zip(fit_ids[:split_at], passed[:split_at]) if ok]
                eval_ids = [idx for idx, ok in zip(fit_ids[split_at:], passed[split_at:]) if ok]
                training = sample_recombined(gate, train_seeds, anchor_ids, sampler_cfg, seed + 2001 + depth * 100)
                evaluation = sample_recombined(gate, eval_seeds, eval_ids, eval_cfg, seed + 3001 + depth * 100)
            elif depth == 0:
                training = sample_rejection(base, gate, sampler_cfg.draws, config['evaluation']['batch_size'],
                                            'cpu', seed + 2001)
                evaluation = sample_rejection(base, gate, eval_cfg.draws, config['evaluation']['batch_size'],
                                              'cpu', seed + 3001)
            else:
                training = sample_conditional(base, gate, train_seeds, sampler_cfg, 'cpu', seed + 2001 + depth * 100)
                evaluation = sample_conditional(base, gate, eval_seeds, eval_cfg, 'cpu', seed + 3001 + depth * 100)
            streams = dict(training=training, evaluation=evaluation)
            if not recombine:
                streams['rejection'] = sample_rejection(base, gate, config['evaluation']['rejection_proposals'],
                                                        config['evaluation']['batch_size'], 'cpu', seed + 4001)
            for name, result in streams.items():
                save_samples(directory / f'{name}_graphs.pt', result, normalizer, depth, prefix_path, gate.to_dict())
                write_json(directory / f'{name}_trace.json', result.trace)
                write_json(directory / f'{name}_sampling.json', result.diagnostics)
            sampling_seconds = time.monotonic() - stage_start
            log(f'PREFIX {dataset_name} seed={seed} depth={depth} samples={len(training.samples)} '
                f'proposals={training.diagnostics["proposals"]}; training current head', flush=True)
            t = config['training']
            fitted = fit_stage(model, depth, fit, training.samples, calibration, epochs=t['epochs'],
                               lr=t['learning_rate'], batch_size=t['batch_size'], seed=seed + 5001 + depth,
                               quantile=t['calibration_quantile'])
            # Recheck every retained graph after training the new layer, with the same prefix.
            recheck = bool(gate(training.samples).all()) and bool(gate(evaluation.samples).all())
            if not recheck:
                raise AssertionError('A later training stage changed generated-prefix membership')
            full_gate = PrefixGate.for_next_stage(model, calibration, **gate_options(config))
            gates.append(full_gate)
            checkpoint(directory / 'model.pt', model, base, normalizer, fit, fit_ids, config, gates)
            restored = PrefixGIN(**model.get_config()).to(device)
            saved_state = torch.load(directory / 'model.pt', map_location=device, weights_only=True)
            restored.load_state_dict(saved_state['model_state'])
            torch.testing.assert_close(model.scores(fit[:8]), restored.scores(fit[:8]), rtol=0, atol=0)
            restored_gate = PrefixGate.from_checkpoint(restored, saved_state, depth)
            if restored_gate.to_dict() != gate.to_dict() or not bool(restored_gate(training.samples).all()):
                raise AssertionError('Checkpoint changed the frozen generation gate')
            if PrefixGate.from_checkpoint(restored, saved_state, depth + 1).to_dict() != full_gate.to_dict():
                raise AssertionError('Checkpoint changed the next generation gate')
            result = dict(depth=depth, required_prefix_heads=list(range(depth)), feasible_fit_normals=sum(passed),
                          generation_gate=gate.to_dict(),
                          next_gate=full_gate.to_dict(),
                          train_seed_count=len(train_seeds), evaluation_seed_count=len(eval_seeds), seed_pools_overlap=overlap,
                          sampling=training.diagnostics, independent_sampling=evaluation.diagnostics,
                          rejection=streams['rejection'].diagnostics if 'rejection' in streams else {},
                          fit=fitted, prefix_recheck_after_training=recheck,
                          checkpoint_roundtrip='passed', graph_statistics={
                              'fit_normal': graph_summary(fit),
                              **{name: graph_summary(stream.samples) for name, stream in streams.items()}},
                          scores={name: score_summary(model, graphs, depth, full_gate) for name, graphs in
                              [('fit_normal', fit), ('calibration_normal', calibration), ('validation_normal', validation),
                               ('training_background', training.samples), ('evaluation_background', evaluation.samples)]},
                          diagnostics=learning_diagnostics(model, depth, fit, validation, training.samples, evaluation.samples, gate),
                          sampling_seconds=sampling_seconds, total_seconds=time.monotonic() - stage_start)
            write_json(directory / 'results.json', result)
            manifest['stages'].append(result)
            manifest['elapsed_seconds'] = time.monotonic() - start
            write_json(output / 'manifest.json', manifest)
            log(f'PREFIX {dataset_name} seed={seed} depth={depth} done; '
                f'prefix_unchanged={fitted["prefix_score_max_change"]} '
                f'validation_gate_pass={result["scores"]["validation_normal"].get("prefix_pass_fraction")} '
                f'current_auc={result["diagnostics"]["current_head_auc"]}', flush=True)
        manifest['status'] = 'completed'
    except Exception as error:
        manifest.update(status='failed', error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        manifest['elapsed_seconds'] = time.monotonic() - start
        write_json(output / 'manifest.json', manifest)
    return manifest
