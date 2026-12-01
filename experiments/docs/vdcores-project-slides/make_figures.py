"""Draw deck figures from the included, reviewed raw benchmark samples."""
from pathlib import Path
import json
import math
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CHAIN = HERE / 'data/chain.json'
COMPONENTS = HERE / 'data/components.json'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'text.color': '#162C40', 'axes.labelcolor': '#162C40',
                     'xtick.color': '#526573', 'ytick.color': '#526573',
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})

def summary(samples):
    return {'median_ns': statistics.median(samples),
            'p95_ns': sorted(samples)[math.ceil(.95*len(samples))-1]}

def paired(name, runs):
    fig, ax = plt.subplots(figsize=(8, 2.75), layout='constrained')
    x = np.arange(len(runs))
    colors = ['#526573', '#007F7A']
    for j, method in enumerate(['traditional', 'custom']):
        values = [summary(r[method]['latency_ns']) for r in runs]
        med = [v['median_ns']/1000 for v in values]
        p95 = [v['p95_ns']/1000 for v in values]
        pos = x + (j-.5)*.30
        bars = ax.bar(pos, med, width=.28, color=colors[j], label=method.capitalize())
        ax.scatter(pos, p95, c=colors[j], s=25, zorder=4, edgecolors='white', linewidths=.5)
        ax.bar_label(bars, labels=[f'{m:.2f}' for m in med], label_type='center', color='white', fontsize=11)
    maximum = max(summary(r[m]['latency_ns'])['p95_ns']/1000 for r in runs for m in ['traditional','custom'])
    ax.set_ylim(0, maximum*1.23)
    ax.set_xticks(x, [f'Trial {r["trial"]}' for r in runs])
    ax.set_ylabel('Latency (µs)')
    ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.5,1.19))
    ax.spines[['top','right','bottom']].set_visible(False)
    ax.spines['left'].set_color('#C9D2D8')
    ax.yaxis.grid(True, color='#E6ECEF', linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', length=0)
    fig.savefig(HERE/'figures'/f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    chain=json.loads(CHAIN.read_text())
    comp=json.loads(COMPONENTS.read_text())
    paired('chain',chain['runs'])
    for name, data in comp['experiments'].items():
        paired(name,data['runs'])
