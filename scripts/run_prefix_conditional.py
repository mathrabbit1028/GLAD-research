#!/usr/bin/env python3
"""Generate prefix-normal graph backgrounds and audit one sequential five-layer GIN."""
import argparse
import copy
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/generation/prefix_recombination.yaml')
    parser.add_argument('--dataset', default='ENZYMES')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quick', action='store_true', help='Small six-stage integration run, not the main experiment')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--burn-in', type=int)
    parser.add_argument('--draws', type=int)
    parser.add_argument('--rejection-proposals', type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error('Seeds must be unique nonnegative integers')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    import torch
    import yaml
    from src.utils.device import require_cuda
    from src.generation.prefix_conditional.experiment import run_seed, write_json
    torch.set_num_threads(1)
    config = yaml.safe_load(args.config.read_text())
    if config['dataset']['feature_policy'] != 'tu_attributes':
        parser.error('This experiment requires continuous tu_attributes')
    recombine = config['sampler'].get('method') == 'recombination'
    if recombine and (args.burn_in is not None or args.rejection_proposals is not None):
        parser.error('Burn-in and independent Q rejection apply only to the MCMC experiment')
    if args.quick:
        config['training']['epochs'] = 3
        config['sampler']['draws'] = 32
        config['evaluation']['independent_draws'] = 16
        if not recombine:
            config['sampler'].update(chains=4, burn_in=16, thin=2)
            config['evaluation']['rejection_proposals'] = 64
    for value, section, key in ((args.epochs, 'training', 'epochs'), (args.burn_in, 'sampler', 'burn_in'),
                                (args.draws, 'sampler', 'draws'), (args.rejection_proposals, 'evaluation', 'rejection_proposals')):
        if value is not None:
            if value < (0 if key == 'burn_in' else 1):
                parser.error(f'Invalid {key}')
            config[section][key] = value
    device = torch.device("cpu") if args.device == "cpu" else require_cuda(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    completed = []
    for seed in args.seeds:
        with (args.output / f'seed_{seed}.log').open('x') as handle:
            def log(message, **kwargs):
                print(message, **kwargs)
                handle.write(message + '\n')
                handle.flush()
            result = run_seed(copy.deepcopy(config), args.dataset, seed, args.output / f'seed_{seed}', device, ROOT, log)
        completed.append(dict(seed=seed, status=result['status'], elapsed_seconds=result['elapsed_seconds'],
                              stages=[dict(depth=s['depth'], retained=s['sampling']['retained'],
                                           changed_rate=s['sampling'].get('changed_rate'),
                                           rejection_accepted=s['rejection'].get('retained'),
                                           prefix_recheck=s['prefix_recheck_after_training']) for s in result['stages']]))
        write_json(args.output / 'summary.json', {'dataset': args.dataset, 'runs': completed})


if __name__ == '__main__':
    main()
