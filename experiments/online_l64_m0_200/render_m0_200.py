"""Render the m0=200 Fig. 3 from the independent experiment directory only."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE']:
    assert os.environ.get(key) == '1'

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MaxNLocator
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--data-dir', type=Path, default=ROOT/'data/online_l64_m0_200')
parser.add_argument('--output-dir', type=Path, default=ROOT/'reproduction-runs/fig3_m0_200/online')
parser.add_argument('--figure-dir', type=Path, default=ROOT/'reproduction-runs/fig3_m0_200/figures')
args = parser.parse_args()
O = args.data_dir.resolve()
D = args.output_dir.resolve()
W = D.parent
OUT = args.figure_dir.resolve()
SPEC = importlib.util.spec_from_file_location('paper_style', ROOT / 'plotting/style.py')
style = importlib.util.module_from_spec(SPEC)
sys.modules['paper_style'] = style
SPEC.loader.exec_module(style)
style.OUT = OUT

TA = '#1B7837'
UNI = '#4D4D4D'
OFF = '#111111'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def clear_legend(ax, labels):
    """Choose an in-frame legend position that misses every plotted line."""
    choices = ['upper left', 'upper right', 'lower left', 'lower right']
    checked = {}
    for loc in choices:
        leg = ax.legend(loc=loc, frameon=False, fontsize=6.1,
                        handlelength=1.15, handletextpad=.35,
                        labelspacing=.15, borderaxespad=.25)
        if [t.get_text() for t in leg.get_texts()] != labels:
            raise AssertionError('legend labels changed unexpectedly')
        ax.figure.canvas.draw()
        box = leg.get_window_extent(ax.figure.canvas.get_renderer()).padded(2)
        hits = []
        for line in ax.lines:
            if line.get_label().startswith('_'):
                continue
            vertices = ax.transData.transform(line.get_xydata())
            if len(vertices) and MplPath(vertices).intersects_bbox(box, filled=False):
                hits.append(line.get_label())
        for collection in ax.collections:
            for path in collection.get_paths():
                if collection.get_transform().transform_path(path).intersects_bbox(box):
                    hits.append('confidence band')
        checked[loc] = hits
        if not hits:
            return {'location': loc, 'line_intersections': hits, 'attempts': checked}
    raise RuntimeError(f'No clear in-frame legend location: {checked}')


def load_data():
    meta = json.loads((D / 'pilot_metadata.json').read_text())
    assert meta['m0'] == 200 and meta['K'] == 69 and meta['nshards'] in (1, 2)
    expected_gpus = {str(x['physical_gpu']) for x in meta['shards']}
    validation = json.loads((D / 'online_validation.json').read_text())
    assert validation == dict(complete_targets=100, bootstrap_per_target=400,
                              budget=69000, paired_denominators_equal=True,
                              ess_upper_bound_ok=True, fresh_pilot_excluded=True)
    baseline_path = D / 'baselines.csv'
    source_baseline_path = O / 'baselines.csv'
    assert sha256(baseline_path) == sha256(source_baseline_path)

    base = read_csv(baseline_path)
    methods = ['Uni-MIS', 'Uni-MIS independent-target check',
               'Offline Uni-MIS (690k)']
    baseline = {}
    for method in methods:
        rows = sorted((r for r in base if r['method'] == method),
                      key=lambda r: int(r['target']))
        assert len(rows) == 100 and [int(r['target']) for r in rows] == list(range(100))
        baseline[method] = rows

    ta = sorted(read_csv(D / 'online_ta_100.csv'), key=lambda r: int(r['target']))
    assert len(ta) == 100 and [int(r['target']) for r in ta] == list(range(100))
    ref = np.load(O / 'reference.npz')
    beta = np.asarray(ref['beta'], dtype=np.float64)
    np.testing.assert_array_equal(beta, np.linspace(.1, 1., 100))
    alpha_z = np.load(D / 'fresh_allocation.npz')
    alpha = np.asarray(alpha_z['alpha'], dtype=np.float64)
    counts = np.asarray(alpha_z['counts'], dtype=np.int64)
    np.testing.assert_allclose(alpha_z['beta'], beta, atol=1e-14, rtol=0)
    assert alpha.shape == counts.shape == (100, 69)
    np.testing.assert_allclose(alpha.sum(axis=1), 1., atol=1e-12, rtol=0)
    np.testing.assert_array_equal(counts.sum(axis=1), np.full(100, 69000))

    ta_median = np.empty(100)
    ta_low = np.empty(100)
    ta_high = np.empty(100)
    for i, row in enumerate(ta):
        assert int(row['n_eval']) == 69000 and row['physical_gpu'] in expected_gpus
        assert int(row['active']) == int(np.count_nonzero(counts[i]))
        with np.load(D / 'targets' / f'bootstrap_{i:03d}.npz') as z:
            assert int(z['nboot']) == 400 and len(z['relative_error']) == 400
            assert np.isfinite(z['relative_error']).all()
            q = np.quantile(z['relative_error'], [.16, .5, .84])
            ta_low[i], ta_median[i], ta_high[i] = q

    return beta, ta, ta_median, ta_low, ta_high, baseline, alpha


def main():
    beta, ta, ta_median, ta_low, ta_high, baseline, alpha = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = style.layout('B')
    a, b, c = axes

    # (a) Fresh TA-MIS sampling is summarized by the median and central 68% of
    # its 400 stratified bootstrap replicates. Existing Uni-MIS baselines are
    # plotted as the saved point estimates from the same target grid.
    a.fill_between(beta, ta_low, ta_high, color=TA, alpha=.20, linewidth=0,
                   label='_nolegend_')
    a.plot(beta, ta_median, color=TA, marker='o', markevery=8, ms=2.0,
           lw=1.05, label='Online TA-MIS')
    for name, color, ls, label in [
        ('Uni-MIS', UNI, '-', 'Online Uni-MIS'),
        ('Offline Uni-MIS (690k)', OFF, '--', 'Offline Uni-MIS (690k)')]:
        y = np.array([float(r['f_rel']) for r in baseline[name]])
        assert np.isfinite(y).all() and np.all(y > 0)
        a.plot(beta, y, color=color, ls=ls, lw=.9, label=label)
    a.set_yscale('log')
    a.set(xlabel=r'Inverse temperature, $\beta$', ylabel='Rel. Error',
          xlim=(.1, 1.0))
    baseline_errors = [
        np.array([float(r['f_rel']) for r in baseline[name]])
        for name in ['Uni-MIS', 'Offline Uni-MIS (690k)']]
    positive = np.concatenate([ta_low[ta_low > 0], ta_high, *baseline_errors])
    a.set_ylim(float(positive.min()) / 1.7, float(positive.max()) * 2.2)
    a.set_xticks([.2, .4, .6, .8, 1.0])
    legend_audit = clear_legend(a, ['Online TA-MIS', 'Online Uni-MIS',
                                    'Offline Uni-MIS (690k)'])

    # (b) Absolute Kish ESS averaged over the 100 target points. The bars show
    # target-to-target standard deviations, not bootstrap uncertainty.
    series = [
        ('Online TA-MIS', np.array([float(r['ess']) for r in ta]), TA),
        ('Online Uni-MIS', np.array([float(r['ess']) for r in baseline['Uni-MIS']]), UNI),
        ('Offline Uni-MIS', np.array([float(r['ess']) for r in baseline['Offline Uni-MIS (690k)']]), '#A0A0A0')]
    xpos = np.arange(3)
    means = np.array([v.mean() for _, v, _ in series])
    stds = np.array([v.std(ddof=0) for _, v, _ in series])
    bars = b.bar(xpos, means, yerr=stds, capsize=2.2, width=.62,
                 color=[color for _, _, color in series], edgecolor='black',
                 linewidth=.45, error_kw={'elinewidth': .65, 'capthick': .65})
    assert len(bars) == 3 and np.all(means > 0)
    b.set_ylabel('Mean ESS')
    b.set_xticks(xpos)
    b.set_xticklabels(['TA-MIS\n69k', 'Online Uni-MIS\n69k', 'Offline Uni-MIS\n690k'])
    b.tick_params(axis='x', labelsize=6.3)
    b.set_ylim(0, float((means + stds).max()) * 1.22)
    b.yaxis.set_major_locator(MaxNLocator(4))

    anchors = np.loadtxt(O / 'anchors.txt', dtype=np.float64).ravel()
    assert len(anchors) == 69 and np.all(np.diff(anchors) > 0)
    def edges(x):
        return np.r_[x[0] - (x[1] - x[0]) / 2,
                     (x[1:] + x[:-1]) / 2,
                     x[-1] + (x[-1] - x[-2]) / 2]
    pc = c.pcolormesh(edges(beta), edges(anchors), np.maximum(alpha.T, 1e-6),
                      cmap='inferno', norm=LogNorm(1e-6, 1),
                      rasterized=True, shading='flat')
    c.set(xlabel=r'Target inverse temperature, $\beta^\star$',
          ylabel=r'Reference inverse temperature, $\beta_k$',
          xlim=(.1, 1.0), ylim=(.1, 1.0))
    c.set_xticks([.2, .4, .6, .8, 1.0])
    cb = style.colorbar(fig, c, pc, ticks=[1e-6, 1e-4, 1e-2, 1.])
    cb.set_label(r'$\alpha_k(\beta^\star)$', labelpad=2)

    for label, ax in zip('abc', axes):
        style.label(ax, label)
    style.finish(fig, 'fig3_efficiency')
    im = Image.open(OUT / 'fig3_efficiency.png')
    assert im.size == (1680, 540)
    assert all(abs(d - 240) < .02 for d in im.info['dpi'])
    report = {
        'm0': 200, 'target_rows': 100, 'bootstrap_replicates_per_target': 400,
        'baseline_sha256_matches_source': sha256(D / 'baselines.csv') == sha256(O / 'baselines.csv'),
        'legend': legend_audit,
        'mean_ess': {name: {'mean': float(values.mean()), 'std_across_targets': float(values.std(ddof=0))}
                     for name, values, _ in series},
        'png_pixels': list(im.size), 'png_dpi': list(im.info['dpi']),
        'pdf_path': str(OUT / 'fig3_efficiency.pdf'),
        'png_path': str(OUT / 'fig3_efficiency.png'),
        'status': 'automated geometry checks passed; visual review still required'
    }
    (OUT / 'fig3_m0_200_quality.json').write_text(json.dumps(report, indent=2))

    rows_by_method = {'Online TA-MIS': ta}
    for method, rows in baseline.items():
        if method in ['Uni-MIS', 'Offline Uni-MIS (690k)']:
            rows_by_method[method] = rows
    summary = []
    for method, rows in rows_by_method.items():
        err = np.array([float(r['f_rel']) for r in rows])
        ess = np.array([float(r['ess']) for r in rows])
        frac = np.array([float(r['ess_fraction']) for r in rows])
        active = np.array([float(r.get('active', 69)) for r in rows])
        summary.append({
            'method': method, 'n_eval': int(rows[0]['n_eval']),
            'f_rel_median': float(np.median(err)),
            'f_rel_rms': float(np.sqrt(np.mean(err ** 2))),
            'f_rel_max': float(err.max()),
            'ess_mean': float(ess.mean()), 'ess_std_across_targets': float(ess.std(ddof=0)),
            'ess_fraction_mean': float(frac.mean()), 'ess_fraction_min': float(frac.min()),
            'active_mean': float(active.mean())
        })
    by_name = {r['method']: r for r in summary}
    multipliers = {
        'ta_mean_ess_over_online_uni': by_name['Online TA-MIS']['ess_mean'] / by_name['Uni-MIS']['ess_mean'],
        'ta_mean_ess_over_offline_uni': by_name['Online TA-MIS']['ess_mean'] / by_name['Offline Uni-MIS (690k)']['ess_mean'],
        'ta_error_rms_over_online_uni': by_name['Online TA-MIS']['f_rel_rms'] / by_name['Uni-MIS']['f_rel_rms'],
        'ta_error_rms_over_offline_uni': by_name['Online TA-MIS']['f_rel_rms'] / by_name['Offline Uni-MIS (690k)']['f_rel_rms']
    }
    (W / 'online_summary.json').write_text(json.dumps({'methods': summary, 'multipliers': multipliers}, indent=2))
    with open(W / 'online_summary.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    lines = [
        '# Fig. 3 m0=200 在线结果', '',
        '在线 TA-MIS 使用新的 m0=200/态 Pilot 和每目标 69,000 个新样本。每点 400 次分层 bootstrap。Uni-MIS 与 Offline Uni-MIS 行从既有基线 CSV 原样复制，不重采样。', '',
        '| 方法 | N | 相对误差中位数 | RMS | 最大值 | 平均 ESS | ESS 标准差 | 平均 ESS/N | 最小 ESS/N | 平均活跃态 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    ]
    for r in summary:
        lines.append('| {method} | {n_eval} | {f_rel_median:.8g} | {f_rel_rms:.8g} | {f_rel_max:.8g} | {ess_mean:.3f} | {ess_std_across_targets:.3f} | {ess_fraction_mean:.6f} | {ess_fraction_min:.6f} | {active_mean:.2f} |'.format(**r))
    lines += ['', 'ESS 提升倍数 TA-MIS / Online Uni-MIS = {:.4f}，TA-MIS / Offline Uni-MIS = {:.4f}。'.format(multipliers['ta_mean_ess_over_online_uni'], multipliers['ta_mean_ess_over_offline_uni']),
              '自由能误差 RMS 比 TA-MIS / Online Uni-MIS = {:.4f}，TA-MIS / Offline Uni-MIS = {:.4f}。'.format(multipliers['ta_error_rms_over_online_uni'], multipliers['ta_error_rms_over_offline_uni']),
              '', '本表相对误差直接取在线逐点估计。图 (a) 对 TA-MIS 使用 400 次 bootstrap 的中位数和 16%–84% 区间。图 (b) 的误差棒是 100 个目标间的标准差。']
    (W / 'm0_200_results.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
