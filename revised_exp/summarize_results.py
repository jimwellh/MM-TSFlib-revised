"""Write Markdown result tables from notes/results/runs.jsonl into notes/summary_exp*.md.

Tables live between <!-- AUTO:<block> START/END --> markers, so regenerating
them leaves hand-written observations elsewhere in the file untouched. With 22
backbones the per-(dataset, model) and per-config tables run to hundreds of
rows, so they go to a separate notes/summary_exp*_detail.md; the main file keeps
the tables pooled by model and by dataset.

    python -m revised_exp.summarize_results --exp exp1 --exp_tag main
    python -m revised_exp.summarize_results --exp exp2 --exp_tag main
    python -m revised_exp.summarize_results --exp repro --exp_tag repro
"""
import argparse
import gzip
import json
import logging
import os
import re

import pandas as pd
from scipy.stats import binomtest

logger = logging.getLogger('summarize')

EXP_MODES = {
    'exp1': ['legacy_unimodal', 'legacy_prior_only', 'legacy_text_only', 'legacy_text_null', 'legacy_full',
             'legacy_full_null'],
    'exp2': ['legacy_unimodal', 'fit_residual_stage1', 'fit_residual', 'fit_residual_zero_text',
             'fit_full', 'fit_full_zero_text'],
    'repro': ['legacy_unimodal', 'legacy_full'],
}
DEFAULT_OUTPUT = {'exp1': 'notes/summary_exp1.md', 'exp2': 'notes/summary_exp2.md',
                  'repro': 'notes/summary_exp1.md'}
DETAIL_OUTPUT = {'exp1': 'notes/summary_exp1_detail.md', 'exp2': 'notes/summary_exp2_detail.md'}
BASELINE_MODE = 'legacy_unimodal'
GROUP_KEYS = ['data', 'model', 'seq_len', 'pred_len']

# (treatment, reference, question answered). Each contrast isolates one ingredient,
# so the attribution argument reads directly off one table per experiment.
CONTRASTS = {
    'exp1': [
        ('legacy_prior_only', 'legacy_unimodal', 'B alone'),
        ('legacy_text_only', 'legacy_unimodal', 'text term alone'),
        ('legacy_full', 'legacy_prior_only', 'text term on top of B'),
        ('legacy_text_only', 'legacy_text_null', 'text content (real vs empty text), without B'),
        ('legacy_full', 'legacy_full_null', 'text content (real vs empty text), paper configuration with B'),
    ],
    'exp2': [
        ('fit_residual', 'fit_residual_zero_text', 'text content, fitResidual'),
        ('fit_full', 'fit_full_zero_text', 'text content, fitFull'),
        ('fit_residual_zero_text', 'fit_residual_stage1', 'G(0, A) capacity, no text'),
        ('fit_residual_stage1', 'legacy_unimodal', 'revised vs legacy training loop for f'),
    ],
}

# Time-MMD paper, Health (US), DLinear, MSE (scaled space).
PAPER_HEALTH_DLINEAR = {
    'legacy_unimodal': {12: 2.37, 24: 2.61, 36: 2.50, 48: 2.48},
    'legacy_full': {12: 1.62, 24: 1.67, 36: 1.68, 48: 1.78},
}


def load_runs(path, exp_tags):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Results log not found: {path}')
    # Transparently support compressed archives such as artifacts/runs_paper.jsonl.gz.
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise ValueError(f'{path} contains no runs')
    df = df[df['exp_tag'].isin(exp_tags)]
    if df.empty:
        raise ValueError(f'No runs with exp_tag in {exp_tags} in {path}')
    return df


def dedup(df, modes):
    df = df[df['mode'].isin(modes)]
    # Identical (config, mode, seed) rows are reruns, not extra seeds: Exp 1 and Exp 2 both run
    # legacy_unimodal, and fitResidual's full / zero_text runs share one stage-1 model.
    return df.drop_duplicates(subset=GROUP_KEYS + ['mode', 'seed', 'config_hash'], keep='last')


def aggregate(df):
    mixed = df.groupby(GROUP_KEYS + ['mode'])['config_hash'].nunique()
    for key in mixed[mixed > 1].index:
        logger.warning('Group %s mixes %d configurations; its mean/std pools different hyperparameters',
                       key, mixed[key])
    grouped = df.groupby(GROUP_KEYS + ['mode'])
    agg = grouped.agg(mse_mean=('test_mse', 'mean'), mse_std=('test_mse', 'std'),
                      mae_mean=('test_mae', 'mean'), mae_std=('test_mae', 'std'),
                      n=('test_mse', 'size'))
    # Variants are only comparable if they scored the same test windows.
    agg['windows'] = grouped['n_test_windows'].agg(lambda s: '/'.join(str(v) for v in sorted(set(s))))
    return agg.reset_index()


def _cell(mean, std, n):
    if n > 1:
        return f'{mean:.4f} ± {std:.4f} (n={n})'
    return f'{mean:.4f}'


def _markdown(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join('---' for _ in header) + ' |']
    lines += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(lines)


def _per_config_tables(agg, present, metric):
    rows, delta_rows = [], []
    for key, group in agg.groupby(GROUP_KEYS):
        by_mode = group.set_index('mode')
        windows = sorted(set('/'.join(by_mode['windows']).split('/')))
        row = list(key) + [_cell(by_mode.at[m, f'{metric}_mean'], by_mode.at[m, f'{metric}_std'],
                                 by_mode.at[m, 'n']) if m in by_mode.index else '—' for m in present]
        rows.append(row + ['/'.join(windows) + (' ⚠' if len(windows) > 1 else '')])
        if BASELINE_MODE in by_mode.index:
            base = by_mode.at[BASELINE_MODE, f'{metric}_mean']
            delta_rows.append(list(key) + [
                f'{(base - by_mode.at[m, f"{metric}_mean"]) / base * 100:+.1f}%' if m in by_mode.index else '—'
                for m in present if m != BASELINE_MODE])
    sections = [f'### Test {metric.upper()} (scaled space, mean ± std over seeds)\n\n'
                + _markdown(GROUP_KEYS + present + ['test windows'], rows)]
    if delta_rows:
        sections.append(f'### {metric.upper()} reduction vs `{BASELINE_MODE}` (positive = better)\n\n'
                        + _markdown(GROUP_KEYS + [m for m in present if m != BASELINE_MODE], delta_rows))
    return sections


def _reductions(agg, metric):
    """Per-config relative reduction (base - mode) / base in %, from seed-averaged metrics."""
    wide = agg.pivot_table(index=GROUP_KEYS, columns='mode', values=f'{metric}_mean')
    base = wide.pop(BASELINE_MODE)
    return wide.rsub(base, axis=0).div(base, axis=0) * 100


def _with_overall(frame, levels, reducer, overall_only=False):
    """Rows per (data, model) followed by one ('ALL', model) row per model."""
    overall = frame.groupby(level='model').apply(reducer)
    overall.index = [('ALL', model) for model in overall.index]
    if overall_only:
        return list(overall.iterrows())
    per_dataset = frame.groupby(level=levels).apply(reducer)
    return list(per_dataset.iterrows()) + list(overall.iterrows())


def _horizon_average_table(agg, present, metric, overall_only=False):
    others = [m for m in present if m != BASELINE_MODE]
    reductions = _reductions(agg, metric)[others]
    rows = []
    for (data, model), values in _with_overall(reductions, ['data', 'model'], lambda g: g.mean(), overall_only):
        rows.append([data, model] + ['—' if v != v else f'{v:+.1f}%' for v in values])
    scope = 'mean over every dataset and horizon' if overall_only else 'ALL = mean over every dataset and horizon'
    return (f'### {metric.upper()} reduction vs `{BASELINE_MODE}`, averaged over horizons '
            f'(mean of per-horizon reductions; {scope})\n\n'
            + _markdown(['data', 'model'] + others, rows))


def _win_table(raw, present, metric):
    """How often each mode beats the baseline on the same (config, seed), as wins/pairs."""
    others = [m for m in present if m != BASELINE_MODE]
    wide = raw.pivot_table(index=GROUP_KEYS + ['seed'], columns='mode', values=f'test_{metric}')
    wide = wide[wide[BASELINE_MODE].notna()]
    pairs = wide[others]
    # Encode each pair as 1 (win), 0 (loss) or NaN (mode missing) so counts survive groupby.
    wins = pairs.lt(wide[BASELINE_MODE], axis=0).astype(float).where(pairs.notna())

    def count(group):
        return group.apply(lambda col: f'{int(col.sum())}/{int(col.notna().sum())}')

    rows = [[data, model] + list(values)
            for (data, model), values in _with_overall(wins, ['data', 'model'], count)]
    return (f'### Paired wins vs `{BASELINE_MODE}` ({metric.upper()}; one pair = same config and seed)\n\n'
            + _markdown(['data', 'model'] + others, rows))


def _contrast_cell(treatment, reference):
    """Mean paired relative change and a two-sided sign test; ties are excluded from the test."""
    pairs = pd.concat([treatment, reference], axis=1, keys=['t', 'r']).dropna()
    if pairs.empty:
        return '—'
    change = ((pairs['r'] - pairs['t']) / pairs['r'] * 100).mean()
    wins, losses = int((pairs['t'] < pairs['r']).sum()), int((pairs['t'] > pairs['r']).sum())
    p_value = binomtest(wins, wins + losses).pvalue if wins + losses else float('nan')
    return f'{change:+.1f}% ({wins}–{losses}, p={p_value:.2g})'


def _contrast_scopes(wide, by):
    """(row key, pairs) for each row of a contrast table.

    by='model': pooled over datasets per model, then over everything;
    by='data': pooled over models per dataset; by='cell': one row per (data, model).
    """
    if by == 'model':
        scopes = [(('ALL', model), wide.xs(model, level='model', drop_level=False))
                  for model in sorted(wide.index.get_level_values('model').unique())]
        return scopes + [(('ALL', 'ALL'), wide)]
    if by == 'data':
        return [((data, 'ALL'), wide.xs(data, level='data', drop_level=False))
                for data in sorted(wide.index.get_level_values('data').unique())]
    return [((data, model), wide.xs((data, model), level=('data', 'model'), drop_level=False))
            for data, model in sorted(wide.index.droplevel(['seq_len', 'pred_len', 'seed']).unique())]


_CONTRAST_TITLES = {
    'model': 'by model (pooled over datasets, horizons and seeds)',
    'data': 'by dataset (pooled over models, horizons and seeds)',
    'cell': 'by dataset and model (pooled over horizons and seeds)',
}


def _contrast_table(raw, contrasts, metric, by):
    contrasts = [c for c in contrasts if {c[0], c[1]} <= set(raw['mode'])]
    if not contrasts:
        return None
    wide = raw.pivot_table(index=GROUP_KEYS + ['seed'], columns='mode', values=f'test_{metric}')
    rows = [list(key) + [_contrast_cell(frame[t], frame[r]) for t, r, _ in contrasts]
            for key, frame in _contrast_scopes(wide, by)]
    header = ['data', 'model'] + [f'{t} vs {r}' for t, r, _ in contrasts]
    legend = '\n'.join(f'- `{t}` vs `{r}`: {question}' for t, r, question in contrasts)
    return (f'### Paired contrasts {_CONTRAST_TITLES[by]} ({metric.upper()}): mean of (ref − treatment) / ref '
            f'over paired (config, seed) runs; positive = treatment better; (wins–losses, two-sided sign test p)'
            f'\n\n{legend}\n\n' + _markdown(header, rows))


def experiment_tables(raw, modes, contrasts=()):
    """(summary, detail) Markdown: pooled tables for the main file, the rest for the detail file."""
    agg = aggregate(raw)
    present = [m for m in modes if m in set(agg['mode'])]
    summary, detail = [], []
    for by, target in (('model', summary), ('data', summary), ('cell', detail)):
        table = _contrast_table(raw, contrasts, 'mse', by)
        if table:
            target.append(table)
    if BASELINE_MODE in present and len(present) > 1:
        summary += [_horizon_average_table(agg, present, 'mse', overall_only=True),
                    _horizon_average_table(agg, present, 'mae', overall_only=True)]
        detail += [_horizon_average_table(agg, present, 'mse'), _win_table(raw, present, 'mse'),
                   _horizon_average_table(agg, present, 'mae')]
    for metric in ('mse', 'mae'):
        detail += _per_config_tables(agg, present, metric)
    return '\n\n'.join(summary), '\n\n'.join(detail)


def repro_table(agg):
    rows = []
    health = agg[(agg['data'] == 'Public_Health') & (agg['model'] == 'DLinear')]
    for (seq_len, pred_len), group in health.groupby(['seq_len', 'pred_len']):
        by_mode = group.set_index('mode')
        row = [seq_len, pred_len]
        ours = {}
        for mode in ('legacy_unimodal', 'legacy_full'):
            paper = PAPER_HEALTH_DLINEAR[mode].get(pred_len)
            if mode in by_mode.index:
                ours[mode] = by_mode.at[mode, 'mse_mean']
                row += [_cell(ours[mode], by_mode.at[mode, 'mse_std'], by_mode.at[mode, 'n']), paper,
                        f'{ours[mode] / paper:.2f}' if paper else '—']
            else:
                row += ['—', paper, '—']
        paper_uni, paper_full = (PAPER_HEALTH_DLINEAR[m].get(pred_len) for m in ('legacy_unimodal', 'legacy_full'))
        our_red = (f'{(ours["legacy_unimodal"] - ours["legacy_full"]) / ours["legacy_unimodal"] * 100:.1f}%'
                   if len(ours) == 2 else '—')
        row += [our_red, f'{(paper_uni - paper_full) / paper_uni * 100:.1f}%' if paper_uni else '—']
        rows.append(row)
    header = ['L', 'H', 'uni (ours)', 'uni (paper)', 'ratio', 'multi (ours)', 'multi (paper)', 'ratio',
              'MSE reduction (ours)', 'MSE reduction (paper)']
    return ('### Health (US), DLinear: reproduction vs Time-MMD paper (MSE, scaled space)\n\n'
            + _markdown(header, rows))


def write_block(path, block, content):
    start, end = f'<!-- AUTO:{block} START -->', f'<!-- AUTO:{block} END -->'
    new_block = f'{start}\n{content}\n{end}'
    existing = open(path, encoding='utf-8').read() if os.path.isfile(path) else ''
    pattern = re.compile(re.escape(start) + r'.*?' + re.escape(end), re.DOTALL)
    if pattern.search(existing):
        updated = pattern.sub(lambda _: new_block, existing)
    else:
        updated = (existing.rstrip() + '\n\n' if existing.strip() else '') + new_block + '\n'
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(updated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp', required=True, choices=sorted(EXP_MODES))
    parser.add_argument('--exp_tag', nargs='+', required=True, help='exp_tag values to include')
    parser.add_argument('--results_log', default='notes/results/runs.jsonl')
    parser.add_argument('--output', default=None, help='Markdown file (default depends on --exp)')
    parser.add_argument('--detail_output', default=None,
                        help='Markdown file for per-(dataset, model) and per-config tables (exp1/exp2)')
    cli = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')

    raw = dedup(load_runs(cli.results_log, cli.exp_tag), EXP_MODES[cli.exp])
    if cli.exp == 'repro':
        outputs = {cli.output or DEFAULT_OUTPUT[cli.exp]: repro_table(aggregate(raw))}
    else:
        summary, detail = experiment_tables(raw, EXP_MODES[cli.exp], CONTRASTS.get(cli.exp, ()))
        outputs = {cli.output or DEFAULT_OUTPUT[cli.exp]: summary,
                   cli.detail_output or DETAIL_OUTPUT[cli.exp]: detail}
    block = f'{cli.exp}_{"_".join(cli.exp_tag)}'
    provenance = f'_Generated from `{cli.results_log}` (exp_tag: {", ".join(cli.exp_tag)})._\n\n'
    for output, content in outputs.items():
        write_block(output, block, provenance + content)
        logger.info('Wrote block %s to %s', block, output)


if __name__ == '__main__':
    main()
