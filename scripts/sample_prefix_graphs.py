#!/usr/bin/env python3
"""Generate graphs from a saved frozen GIN prefix without training any model."""
import argparse
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--depth', type=int, help='Apply the saved gate using heads 0 through depth-1; default all trained heads')
    parser.add_argument('--draws', type=int, default=256)
    parser.add_argument('--burn-in', type=int)
    parser.add_argument('--seed', type=int, default=10001)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--sampler-config', type=Path, help='Optional YAML sampler settings; model, Q and gate stay fixed')
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    import torch
    import yaml
    from src.utils.device import require_cuda
    from src.utils.seed import set_seed
    from src.generation.prefix_conditional import (Graph, AttributeNormalizer, BaseGraphDistribution,
                                                  SamplerConfig, sample_conditional, sample_rejection)
    from src.generation.prefix_conditional.recombination import RecombinationConfig, sample_recombined
    from src.generation.prefix_conditional.model import PrefixGIN, PrefixGate
    from src.generation.prefix_conditional.experiment import save_samples, write_json
    torch.set_num_threads(1)
    set_seed(args.seed)
    device = torch.device("cpu") if args.device == "cpu" else require_cuda(args.device)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if state.get('role') != 'frozen_prefix_generation' or state.get('version') not in (1, 2):
        raise ValueError('Expected a prefix generation checkpoint')
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    model = PrefixGIN(**state['model_config']).to(device)
    model.load_state_dict(state['model_state'])
    model.eval().requires_grad_(False)
    depth = model.trained_depth + 1 if args.depth is None else args.depth
    gate = PrefixGate.from_checkpoint(model, state, depth)
    normalizer = AttributeNormalizer.from_state_dict(state['normalization'])
    sampling = (yaml.safe_load(args.sampler_config.read_text())['sampler'] if args.sampler_config
                else state['config']['sampler'])
    seeds = [Graph.from_state_dict(g) for g in state['seed_graphs']]
    passed = gate(seeds).cpu().tolist()
    feasible = [g for g, ok in zip(seeds, passed) if ok]
    start = time.monotonic()
    if sampling.get('method') == 'recombination':
        if args.burn_in is not None:
            parser.error('Recombination has no burn-in')
        ids = [idx for idx, ok in zip(state['seed_graph_ids'], passed) if ok]
        cfg = replace(RecombinationConfig(**sampling), draws=args.draws).validate()
        result = sample_recombined(gate, feasible, ids, cfg, args.seed)
    else:
        if not state.get('base'):
            parser.error('MCMC requires a checkpoint with a base graph distribution')
        base = BaseGraphDistribution.from_state_dict(state['base'])
        cfg = replace(SamplerConfig(**sampling), draws=args.draws,
                      burn_in=256 if args.burn_in is None else args.burn_in).validate()
        result = (sample_conditional(base, gate, feasible, cfg, 'cpu', args.seed) if depth else
                  sample_rejection(base, gate, args.draws, 32, 'cpu', args.seed))
    elapsed = time.monotonic() - start
    args.output.mkdir(parents=True)
    save_samples(args.output / 'graphs.pt', result, normalizer, depth, args.checkpoint.resolve(), gate.to_dict())
    write_json(args.output / 'trace.json', result.trace)
    write_json(args.output / 'sampling.json', {**result.diagnostics, 'depth': depth,
               'generation_gate': gate.to_dict(),
               'checkpoint': str(args.checkpoint.resolve()),
               'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               'elapsed_seconds': elapsed, 'feasible_seed_count': len(feasible),
               'sampler_source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted((ROOT / 'src/generation/prefix_conditional').glob('*.py'))}})
    print(f'Saved {len(result.samples)} prefix-normal contrastive graphs to {args.output}; gate={gate.to_dict()}')


if __name__ == '__main__':
    main()
