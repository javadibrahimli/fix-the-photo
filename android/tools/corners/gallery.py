"""Plot paired detector outputs from the 381 folder produced by check.sh."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

source, target = map(Path, sys.argv[1:])
target.mkdir(exist_ok=True, parents=True)
scores = {}
with Path(__file__).with_name('results.csv').open() as f:
    for row in csv.DictReader(f):
        if row['seed'] == '381':
            scores[row['case']] = row
for phase in ('before', 'after'):
    with (source / (phase + '.csv')).open() as f:
        runs = {r['id']: r for r in csv.DictReader(f)}
    for name in ('white_01', 'folded_03', 'creased_07', 'combined_01'):
        fig = plt.figure(figsize=(6, 4.8), dpi=120)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis('off')
        ax.imshow(plt.imread(source / (name+'.jpg')), cmap='gray', vmin=0, vmax=255)
        row = runs[name]
        field = 'old' if phase == 'before' else 'new'
        assert row['found'].lower() == scores[name][field+'_found'].lower()
        if row['found'] == 'true':
            points = np.fromstring(row['corners'], sep=' ').reshape(4, 2)
            loop = np.vstack([points, points[0]])
            ax.plot(*loop.T, color='#00393e', lw=3.2)
            ax.plot(*loop.T, color='#14e4bc', lw=1.6, marker='o', ms=7,
                    markeredgecolor='#00393e', markeredgewidth=1.4)
        fig.savefig(target / (name+'-'+phase+'.png'))
        plt.close(fig)
