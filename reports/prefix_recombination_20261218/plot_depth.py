"""Reproduce the depth-wise test diagnostics from the saved predictions, without refitting."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import roc_auc_score

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[1] / 'outputs/prefix_conditional'
RUNS = {
    'MCMC': ROOT / 'q95_20261218/test',
    'Permutation': ROOT / 'recombination_20261218/test_random',
    'Permutation + rank matching': ROOT / 'recombination_20261218/test',
}


def read_scores():
    for name, directory in RUNS.items():
        for run in json.loads((directory / 'results.json').read_text())['runs']:
            with (directory / Path(run['predictions_csv']).name).open() as handle:
                rows = list(csv.DictReader(handle))
            labels = [int(row['is_anomaly']) for row in rows]
            heads = np.array([[float(row[f's_{d}']) for d in range(6)] for row in rows])
            combined = 1 - np.cumprod(1 - heads, axis=1)
            for d in range(6):
                auc = roc_auc_score(labels, combined[:, d])
                if d == 5 and abs(auc - run['auroc']) > 1e-10:
                    raise ValueError('Mismatch with reported test AUROC')
                yield dict(generator=name, dataset=run['dataset'], seed=run['seed'], depth=d,
                           composite_auroc=auc, head_auroc=run['head_auroc'][d])


def main():
    rows = list(read_scores())
    with (REPORT / 'test_depth.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for panel, dataset in zip(axes, ('ENZYMES', 'BZR')):
        group = [row for row in rows if row['dataset'] == dataset]
        for name, color, symbol in zip(RUNS, ('#475569', '#c2410c', '#087b80'), ('o', 's', 'D')):
            values = [np.mean([r['composite_auroc'] for r in group if r['generator'] == name
                               and r['depth'] == d]) for d in range(6)]
            panel.plot(range(6), values, label=name, color=color, marker=symbol, linewidth=2,
                       markersize=5, markeredgewidth=1.5, markerfacecolor='white')
        panel.axhline(.5, color='#94a3b8', linestyle='--', linewidth=1)
        panel.set(xlabel='Last head included in composite score', ylim=(.30, .85), xticks=range(6))
        panel.set_title(dataset + ('  ·  mean of 3 seeds' if dataset == 'ENZYMES' else '  ·  seed 0'),
                        loc='left', fontweight='bold', pad=12)
        panel.grid(axis='y', alpha=.16)
        panel.yaxis.set_major_formatter(PercentFormatter(1))
        panel.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Test AUROC')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='lower center', frameon=False)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig(REPORT / 'test_depth.png', dpi=170)


if __name__ == '__main__':
    main()
