"""Format saved wildfire fits and benchmark means as LaTeX tables."""
import argparse
import csv
import re
from itertools import zip_longest
from pathlib import Path

import numpy as np
from scipy.io import loadmat

here = Path(__file__).resolve().parent
generated = here.parent / 'generated'


def select_run(kind, folder):
    if folder is not None:
        return folder.resolve()
    runs = [p for p in (generated / kind).glob('*') if p.is_dir()]
    if len(runs) != 1:
        raise ValueError(f'Specify --{kind} when there is no unique run.')
    return runs[0]


def timing_table(folder):
    labels = {
        'alpha=0.95': r'Elastic net ($\alpha=0.95$)',
        'alpha=0.4': r'Elastic net ($\alpha=0.40$)',
        'nogl': 'Non-overlapping group lasso',
        'linf': r'$\ell_{\infty}$-regularization',
    }
    with (folder / 'timings.csv').open() as f:
        rows = list(csv.DictReader(f))
    means = {(r['model'], r['method']): float(r['meanSeconds']) for r in rows}
    if len(rows) != 10 or len(means) != 10 or not all(np.isfinite(t) for t in means.values()):
        raise ValueError('Expected ten complete benchmark means.')
    runs = [k for k in rows[0] if k.startswith('run')]
    if runs != ['run1', 'run2', 'run3', 'run4', 'run5']:
        raise ValueError('The paper table requires five repetitions.')
    for row in rows:
        avg = np.mean([float(row[k]) for k in runs])
        if not np.isclose(avg, float(row['meanSeconds']), rtol=1e-12, atol=0):
            raise ValueError('A saved mean disagrees with the individual path times.')

    lines = [f'% {folder.name}/timings.csv, meanSeconds.',
             r'\begin{table}[htbp]', r'\centering', r'\small', r'\setlength{\tabcolsep}{3.5pt}',
             r'\begin{tabular}{@{}lrrr@{}}', r'\toprule',
             r'Model & STRUCTMAXENT2 & \shortstack[r]{Forward-backward\\splitting} & NPDHG \\',
             r'\midrule']
    for model, label in labels.items():
        best = min(t for (m, _), t in means.items() if m == model)
        values = []
        for method in ('cdescent', 'fista', 'npdhg'):
            if method == 'cdescent' and not model.startswith('alpha='):
                values.append('N/A')
            else:
                t = means[model, method]
                values.append(r'\textbf{%.2f}' % t if t == best else f'{t:.2f}')
        lines.append(' & '.join([label, *values]) + r' \\')
    log = folder / 'run.log'
    header = log.read_text()[:2048] if log.is_file() else ''
    hardware = ' on one computational thread' if ', 1 computational thread(s),' in header else ''
    cpu = re.search(r'^machdep\.cpu\.brand_string: ([a-zA-Z0-9 .+-]+)$', header, re.M)
    if cpu:
        hardware += f' ({cpu[1]})'
    lines += [r'\bottomrule', r'\end{tabular}',
              rf'\caption{{Mean time in seconds for a full regularization path over five runs{hardware}. Times include setup.}}',
              r'\label{tab:numres1}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def feature_label(name):
    name = name.replace('Avgprec', 'AvgPrec').replace('Antprec', 'AntPrec')
    prefix, _, suffix = name.partition('_')
    if not suffix or suffix in ('dist', 'num'):
        return name.replace('_', r'\_')
    return rf'$\mathrm{{{prefix}}}_{{\mathrm{{{suffix}}}}}$'


def feature_table(folder):
    # The CSV lists every row of sol_w in display order, with MATLAB indices.
    with (here / 'features.csv').open() as f:
        features = list(csv.DictReader(f))
    if sorted(int(r['index']) for r in features) != list(range(1, 36)):
        raise ValueError('Expected each of the 35 MATLAB indices once.')
    groups = {}
    for row in features:
        groups.setdefault(row['group'], []).append((int(row['index']) - 1, feature_label(row['feature'])))
    selected = []
    for model in ('elastic_net_alpha_095', 'elastic_net_alpha_005'):
        path = folder / model
        grid = loadmat(path / 'regularization_path.mat')['lambda'].ravel()
        w = loadmat(path / 'coefficients.mat')['sol_w']
        if (w.shape != (35, 141) or grid.size != 141 or not np.isfinite(w).all()
                or not np.isclose(grid[-1] / grid[0], 0.05, rtol=0, atol=1e-14)):
            raise ValueError(f'Unexpected coefficient path in {path}')
        selected.append(w[:, -1] != 0)

    lines = [f'% {folder.name}, final column of sol_w in coefficients.mat.',
             r'\begin{table}[htbp]', r'\centering', r'\begin{tabular}{@{}llll@{}}', r'\toprule',
             r'Feature group & $\alpha=0.95$ & \multicolumn{2}{c}{$\alpha=0.05$} \\']
    for group, items in groups.items():
        left, right = [[label for i, label in items if mask[i]] for mask in selected]
        if not left and not right:
            continue
        lines.append(r'\midrule')
        split = (len(right) + 1) // 2
        if len(right) > len(left) and right[:len(left)] == left:
            split = max(split, len(left))
        columns = zip_longest(left, right[:split], right[split:], fillvalue='')
        for i, cells in enumerate(columns):
            lines.append(' & '.join([group if i == 0 else '', *cells]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'\caption{Features with nonzero coefficients at the end of each elastic net path ($t/t_{\max}=0.05$).}',
              r'\label{tab:feature_selection}', r'\end{table}']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', type=Path)
    parser.add_argument('--benchmarks', type=Path)
    args = parser.parse_args()
    timings = timing_table(select_run('benchmarks', args.benchmarks))
    features = feature_table(select_run('fits', args.fits))
    out = generated / 'tables'
    out.mkdir(exist_ok=True, parents=True)
    (out / 'timings.tex').write_text(timings)
    (out / 'feature_selection.tex').write_text(features)
