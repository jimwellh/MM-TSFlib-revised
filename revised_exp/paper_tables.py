"""Reproduce the main paper tables (Table 1 and Table 2) and Figure 1.

Reads a JSONL or gzipped JSONL results log (default: ``artifacts/runs_paper.jsonl.gz``),
computes pair-averaged relative MSE reductions and descriptive two-sided binomial
sign-test p-values, prints Markdown tables matching Tables 1 and 2 of the paper,
and optionally generates Figure 1.

Example:
    uv run python -m revised_exp.paper_tables \\
        --results_log artifacts/runs_paper.jsonl.gz \\
        --exp_tag main \\
        --fig_out fig_main_summary.pdf
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
from collections import defaultdict
from statistics import median
from typing import Iterable

import numpy as np
from scipy.stats import binomtest

logger = logging.getLogger('paper_tables')

DEFAULT_RESULTS_LOG = 'artifacts/runs_paper.jsonl.gz'

REVIN_MODELS = frozenset({
    'iTransformer',
    'PatchTST',
    'TimesNet',
    'FiLM',
    'TimeMixer',
    'Nonstationary_Transformer',
    'Koopa',
    'TiDE',
})

DEFECT_FREE_DOMAINS = frozenset({'Energy', 'SocialGood', 'Traffic'})

EXP1_MODES = (
    ('Prior only', '0.1', 'Yes', '0', 'legacy_prior_only'),
    ('Text only (no B)', '0.1', 'No', 'Real', 'legacy_text_only'),
    ('Original Full', '0.1', 'Yes', 'Real', 'legacy_full'),
    ('Empty-text, no B', '0.1', 'No', 'Empty', 'legacy_text_null'),
    ('Empty-text Full', '0.1', 'Yes', 'Empty', 'legacy_full_null'),
)

EXP1_CONTRASTS = (
    ('Original Full vs. Empty-text Full (text content w/ B)', 'legacy_full_null', 'legacy_full'),
    ('Text only vs. Empty-text, no B (text content w/o B)', 'legacy_text_null', 'legacy_text_only'),
    ('Original Full vs. Prior only (text branch on B)', 'legacy_prior_only', 'legacy_full'),
)

TABLE2_DOMAINS = (
    ('Traffic', 'Traffic', 'domain'),
    ('SocialGood', 'SocialGood', 'domain'),
    ('Energy', 'Energy', 'domain'),
    ('Public_Health', 'Public Health*', 'domain'),
    ('Algriculture', 'Agriculture*', 'domain'),
    ('Climate', 'Climate\u2020', 'domain'),
    ('Economy', 'Economy\u2020', 'domain'),
    ('Security', 'Security\u2020', 'domain'),
)

TABLE2_CONTRASTS = (
    ('Pure capacity: G(0, A) vs. stage 1', 'fit_residual_stage1', 'fit_residual_zero_text', 'cap'),
    ('Net text: fitResidual vs. zero-text', 'fit_residual_zero_text', 'fit_residual', 'text'),
    ('Net text: fitFull vs. zero-text', 'fit_full_zero_text', 'fit_full', 'text'),
)


def load_runs(path: str, exp_tag: str) -> dict[tuple, dict[str, float]]:
    """Load test_mse keyed by (data, model, seq_len, pred_len, seed), keeping latest rerun."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f'Results log not found: {path}')
    opener = gzip.open if path.endswith('.gz') else open
    by_key: dict[tuple, dict[str, float]] = defaultdict(dict)
    total_rows = 0
    matched_rows = 0
    with opener(path, 'rt', encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            total_rows += 1
            row = json.loads(line)
            if row.get('exp_tag') != exp_tag:
                continue
            matched_rows += 1
            key = (
                row['data'],
                row['model'],
                int(row['seq_len']),
                int(row['pred_len']),
                int(row['seed']),
            )
            # Keep the latest record when a (config, seed, mode) cell was rerun.
            by_key[key][row['mode']] = float(row['test_mse'])
    if total_rows == 0:
        raise ValueError(f'{path} contains no run records')
    if matched_rows == 0:
        raise ValueError(f'No runs with exp_tag={exp_tag!r} found in {path}')
    return by_key


def paired_contrast(
    by_key: dict[tuple, dict[str, float]],
    ref_mode: str,
    treat_mode: str,
    keys: Iterable[tuple] | None = None,
) -> dict[str, float | int]:
    """Compute pair-averaged relative MSE reduction (ref - treat) / ref and sign test."""
    if keys is None:
        keys = sorted(by_key.keys())
    diffs: list[float] = []
    wins = 0
    losses = 0
    ties = 0
    for key in keys:
        modes = by_key[key]
        if ref_mode not in modes or treat_mode not in modes:
            continue
        ref = modes[ref_mode]
        treat = modes[treat_mode]
        if ref == 0.0:
            logger.warning('Skipping zero reference MSE for key=%s mode=%s', key, ref_mode)
            continue
        diffs.append((ref - treat) / ref * 100.0)
        if treat < ref:
            wins += 1
        elif treat > ref:
            losses += 1
        else:
            ties += 1

    if not diffs:
        return {
            'n': 0,
            'mean': float('nan'),
            'median': float('nan'),
            'wins': 0,
            'losses': 0,
            'ties': 0,
            'p': float('nan'),
        }

    p_val = float(binomtest(wins, wins + losses).pvalue) if (wins + losses) > 0 else 1.0
    return {
        'n': len(diffs),
        'mean': float(np.mean(diffs)),
        'median': float(median(diffs)),
        'wins': wins,
        'losses': losses,
        'ties': ties,
        'p': p_val,
    }


def _markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(header) + ' |',
        '| ' + ' | '.join('---' for _ in header) + ' |',
    ]
    lines += ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows]
    return '\n'.join(lines)


def _fmt_pct(val: float, decimals: int = 1) -> str:
    if np.isnan(val):
        return '—'
    return f'{val:+.{decimals}f}%'


def _fmt_all_cell(stats: dict[str, float | int]) -> str:
    if stats['n'] == 0:
        return '—'
    return f"{stats['mean']:+.1f}% ({stats['wins']}-{stats['losses']})"


def _fmt_contrast_cell(stats: dict[str, float | int], alpha: float) -> str:
    if stats['n'] == 0:
        return '—'
    text = f"{stats['mean']:+.1f}% ({stats['wins']}-{stats['losses']}, p={stats['p']:.2g})"
    if not np.isnan(stats['p']) and stats['p'] < alpha:
        return f'**{text}**'
    return text


def render_markdown(by_key: dict[tuple, dict[str, float]], results_log: str, exp_tag: str) -> str:
    """Format Table 1 and Table 2 in Markdown matching the paper layout."""
    all_keys = sorted(by_key.keys())
    revin_keys = [k for k in all_keys if k[1] in REVIN_MODELS]
    non_revin_keys = [k for k in all_keys if k[1] not in REVIN_MODELS]
    dlinear_keys = [k for k in all_keys if k[1] == 'DLinear']

    models_present = sorted({k[1] for k in all_keys})
    domains_present = sorted({k[0] for k in all_keys})
    revin_count = len({k[1] for k in revin_keys})
    non_revin_count = len({k[1] for k in non_revin_keys})

    lines = [
        f'_Generated from `{results_log}` (`exp_tag={exp_tag}`): '
        f'{len(all_keys)} paired keys, {len(models_present)} backbones, {len(domains_present)} domains._',
        '',
        '## Table 1: Experiment 1 Ablation Summary (Pair-Averaged MSE Reduction vs. Unimodal)',
        '',
    ]

    t1_header = [
        'Configuration',
        'w',
        'B',
        'Text',
        f'All {len(models_present)} (wins-losses)',
        f'{revin_count} RevIN',
        f'{non_revin_count} Non-RevIN',
        'DLinear',
    ]
    t1_rows = [
        ['Unimodal', '0', '—', '—', '0.0% (ref)', '0.0%', '0.0%', '0.0%'],
    ]
    for label, w_str, b_str, text_str, mode in EXP1_MODES:
        s_all = paired_contrast(by_key, 'legacy_unimodal', mode, all_keys)
        s_rev = paired_contrast(by_key, 'legacy_unimodal', mode, revin_keys)
        s_non = paired_contrast(by_key, 'legacy_unimodal', mode, non_revin_keys)
        s_dl = paired_contrast(by_key, 'legacy_unimodal', mode, dlinear_keys)
        t1_rows.append([
            label,
            w_str,
            b_str,
            text_str,
            _fmt_all_cell(s_all),
            _fmt_pct(s_rev['mean']),
            _fmt_pct(s_non['mean']),
            _fmt_pct(s_dl['mean']),
        ])
    lines.append(_markdown_table(t1_header, t1_rows))
    lines.append('')

    lines.append('### Direct Paired Contrasts (Experiment 1)')
    lines.append('')
    c_header = ['Contrast', 'Mean (Median)', 'Wins-Losses', 'Descriptive p']
    c_rows = []
    for label, ref_m, treat_m in EXP1_CONTRASTS:
        s = paired_contrast(by_key, ref_m, treat_m, all_keys)
        if s['n'] == 0:
            c_rows.append([label, '—', '—', '—'])
            continue
        mean_dec = 2 if abs(s['mean']) < 0.1 else 1
        med_dec = 3 if abs(s['median']) < 0.05 else 1
        wl = f"{s['wins']}-{s['losses']}" + (f" ({s['ties']} ties)" if s['ties'] else '')
        c_rows.append([
            label,
            f"{_fmt_pct(s['mean'], mean_dec)} ({_fmt_pct(s['median'], med_dec)})",
            wl,
            f"{s['p']:.2g}",
        ])
    lines.append(_markdown_table(c_header, c_rows))
    lines.append('')

    lines.append('## Table 2: Experiment 2 Per-Domain and Pooled Paired MSE Comparisons')
    lines.append('')
    lines.append(
        '_Bold indicates descriptive Bonferroni thresholds '
        '(`alpha=0.05/8` for per-domain capacity, `alpha=0.05/16` for per-domain text, '
        '`alpha=0.05` for pooled summary rows)._'
    )
    lines.append('')

    t2_header = ['Domain / Subset'] + [col_title for col_title, _, _, _ in TABLE2_CONTRASTS]
    t2_rows = []
    for dom_key, dom_label, scope in TABLE2_DOMAINS:
        dkeys = [k for k in all_keys if k[0] == dom_key]
        row = [dom_label]
        for _, ref_m, treat_m, kind in TABLE2_CONTRASTS:
            alpha = 0.05 / 8 if kind == 'cap' else 0.05 / 16
            row.append(_fmt_contrast_cell(paired_contrast(by_key, ref_m, treat_m, dkeys), alpha))
        t2_rows.append(row)

    defect_free_keys = [k for k in all_keys if k[0] in DEFECT_FREE_DOMAINS]
    for label, sub_keys in (
        (f'All {len(domains_present)} domains ({len(all_keys)} keys)', all_keys),
        (f'3 defect-free domains ({len(defect_free_keys)} keys)', defect_free_keys),
    ):
        row = [label]
        for _, ref_m, treat_m, _ in TABLE2_CONTRASTS:
            row.append(_fmt_contrast_cell(paired_contrast(by_key, ref_m, treat_m, sub_keys), 0.05))
        t2_rows.append(row)

    lines.append(_markdown_table(t2_header, t2_rows))
    return '\n'.join(lines) + '\n'


def make_figure(
    by_key: dict[tuple, dict[str, float]],
    fig_out: str | None,
    fig_png: str | None,
) -> None:
    """Create the two-panel Figure 1 matching the paper's fig_main_summary."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Suppress verbose glyph-subsetting INFO logs when saving vector PDFs.
    logging.getLogger('fontTools').setLevel(logging.WARNING)

    all_keys = sorted(by_key.keys())
    revin_keys = [k for k in all_keys if k[1] in REVIN_MODELS]
    non_revin_keys = [k for k in all_keys if k[1] not in REVIN_MODELS]
    dlinear_keys = [k for k in all_keys if k[1] == 'DLinear']

    groups = [
        ('DLinear\n(single linear)', dlinear_keys),
        ('14 Non-RevIN\nbackbones', non_revin_keys),
        ('8 Instance-Norm\n(RevIN) backbones', revin_keys),
        ('All 22\nbackbones', all_keys),
    ]
    series_a = [
        ('legacy_prior_only', 'Prior only ($\\mathbf{B}$)', '#0072B2'),
        ('legacy_full', 'Original Full ($\\mathbf{B}$ + text)', '#009E73'),
        ('legacy_full_null', 'Empty-text Full ($\\mathbf{B}$ + "")', '#56B4E9'),
        ('legacy_text_only', 'Text only (no $\\mathbf{B}$)', '#D55E00'),
    ]

    domain_specs = [
        ('Security', 'Security\u2020'),
        ('Economy', 'Economy\u2020'),
        ('Climate', 'Climate\u2020'),
        ('Algriculture', 'Agriculture*'),
        ('Public_Health', 'Public Health*'),
        ('Energy', 'Energy'),
        ('SocialGood', 'SocialGood'),
        ('Traffic', 'Traffic'),
    ]
    series_b = [
        ('cap', 'fit_residual_stage1', 'fit_residual_zero_text', 'Pure capacity $G(\\mathbf{0}, \\mathbf{A})$', '#0072B2'),
        ('res', 'fit_residual_zero_text', 'fit_residual', 'Net text (fitResidual)', '#D55E00'),
        ('full', 'fit_full_zero_text', 'fit_full', 'Net text (fitFull)', '#CC79A7'),
    ]

    # Guard against partial subset logs that lack domains or model groups needed by Figure 1.
    for _, g_keys in groups:
        for mode, _, _ in series_a:
            if paired_contrast(by_key, 'legacy_unimodal', mode, g_keys)['n'] == 0:
                raise ValueError('Figure 1 requires DLinear, RevIN, Non-RevIN, and all Exp 1 modes in the results log')
    for dom, _ in domain_specs:
        dkeys = [k for k in all_keys if k[0] == dom]
        for _, ref_m, treat_m, _, _ in series_b:
            if paired_contrast(by_key, ref_m, treat_m, dkeys)['n'] == 0:
                raise ValueError(f'Figure 1 requires all 8 domains and Exp 2 modes (missing {dom}: {treat_m} vs {ref_m})')

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 8.0,
        'axes.titlesize': 8.8,
        'axes.labelsize': 8.0,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'legend.fontsize': 7.0,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.25), gridspec_kw={'width_ratios': [1.0, 1.15]})

    y_pos = np.arange(len(groups))
    bar_h = 0.19
    offsets = [1.5 * bar_h, 0.5 * bar_h, -0.5 * bar_h, -1.5 * bar_h]
    x_min_a, x_max_a = -29.5, 22.8

    for (mode, label, color), off in zip(series_a, offsets):
        vals = [paired_contrast(by_key, 'legacy_unimodal', mode, g_keys)['mean'] for _, g_keys in groups]
        for idx, val in enumerate(vals):
            clipped = max(val, x_min_a + 1.8) if val < x_min_a else val
            ax1.barh(
                y_pos[idx] + off,
                clipped,
                height=bar_h * 0.90,
                color=color,
                edgecolor='white',
                linewidth=0.4,
                label=label if idx == 0 else None,
            )
            if val < x_min_a:
                bx = x_min_a + 3.4
                by = y_pos[idx] + off
                ax1.plot([bx - 0.6, bx + 0.5], [by - 0.07, by + 0.07], color='white', lw=1.4, zorder=4)
                ax1.plot([bx + 0.6, bx + 1.7], [by - 0.07, by + 0.07], color='white', lw=1.4, zorder=4)
                ax1.text(
                    x_min_a + 6.2,
                    by,
                    f'{val:.1f}%',
                    va='center',
                    ha='left',
                    fontsize=6.7,
                    fontweight='bold',
                    color='white',
                    zorder=5,
                )
            elif abs(val) >= 0.5 or idx in (0, 3):
                if val >= 0:
                    ax1.text(val + 0.45, y_pos[idx] + off, f'+{val:.1f}%', va='center', ha='left', fontsize=6.4, color='#222222')
                else:
                    ax1.text(val - 0.45, y_pos[idx] + off, f'{val:.1f}%', va='center', ha='right', fontsize=6.4, color='#222222')

    ax1.axvline(0, color='#333333', linewidth=0.8, linestyle='--', zorder=2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([g[0] for g in groups])
    ax1.set_xlim(x_min_a, x_max_a)
    ax1.set_xlabel('Pair-averaged MSE reduction vs. unimodal (%)')
    ax1.set_title('(a) Exp 1: Seasonal prior vs. text & shrinkage', fontweight='bold', pad=6)
    ax1.grid(axis='x', linestyle=':', alpha=0.45, zorder=0)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(loc='lower left', frameon=True, framealpha=0.92, edgecolor='#dddddd', handlelength=1.2)

    y_pos_b = np.arange(len(domain_specs))
    bar_hb = 0.25
    offsets_b = [bar_hb, 0.0, -bar_hb]

    for (key_b, ref_m, treat_m, label, color), off in zip(series_b, offsets_b):
        vals = []
        for dom, _ in domain_specs:
            dkeys = [k for k in all_keys if k[0] == dom]
            vals.append(paired_contrast(by_key, ref_m, treat_m, dkeys)['mean'])
        ax2.barh(
            y_pos_b + off,
            vals,
            height=bar_hb * 0.88,
            color=color,
            edgecolor='white',
            linewidth=0.4,
            label=label,
        )
        if key_b == 'cap':
            for idx, val in enumerate(vals):
                if val >= 0:
                    ax2.text(val + 0.35, y_pos_b[idx] + off, f'+{val:.1f}%', va='center', ha='left', fontsize=6.3, color='#1a1a1a')
                else:
                    ax2.text(val - 0.35, y_pos_b[idx] + off, f'{val:.1f}%', va='center', ha='right', fontsize=6.3, color='#1a1a1a')

    ax2.axhline(2.5, color='#bbbbbb', linewidth=0.7, linestyle='-')
    ax2.axhline(4.5, color='#bbbbbb', linewidth=0.7, linestyle='-')
    ax2.axvline(0, color='#333333', linewidth=0.8, linestyle='--', zorder=2)

    ax2.set_yticks(y_pos_b)
    ax2.set_yticklabels([lbl for _, lbl in domain_specs])
    ax2.set_xlim(-7.2, 24.5)
    ax2.set_xlabel('Pair-averaged MSE reduction (%)')
    ax2.set_title('(b) Exp 2: Capacity gain vs. net text effect', fontweight='bold', pad=6)
    ax2.grid(axis='x', linestyle=':', alpha=0.45, zorder=0)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(loc='center right', bbox_to_anchor=(1.0, 0.50), frameon=True, framealpha=0.94, edgecolor='#dddddd', handlelength=1.2)

    plt.tight_layout(pad=0.6, w_pad=1.1)
    if fig_out:
        parent = os.path.dirname(fig_out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(fig_out, bbox_inches='tight')
        logger.info('Saved Figure 1 to %s', fig_out)
    if fig_png:
        parent = os.path.dirname(fig_png)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(fig_png, dpi=300, bbox_inches='tight')
        logger.info('Saved Figure 1 PNG preview to %s', fig_png)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results_log', default=DEFAULT_RESULTS_LOG,
                        help='Path to runs.jsonl or runs_paper.jsonl.gz')
    parser.add_argument('--exp_tag', default='main', help='exp_tag to summarize')
    parser.add_argument('--md_out', default=None, help='Optional output path for Markdown tables')
    parser.add_argument('--fig_out', default=None, help='Optional output path for Figure 1 (e.g. PDF)')
    parser.add_argument('--fig_png', default=None, help='Optional output path for Figure 1 PNG preview')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    cli = parse_args(argv)
    by_key = load_runs(cli.results_log, cli.exp_tag)
    md_text = render_markdown(by_key, cli.results_log, cli.exp_tag)
    print(md_text)
    if cli.md_out:
        parent = os.path.dirname(cli.md_out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(cli.md_out, 'w', encoding='utf-8') as fh:
            fh.write(md_text)
        logger.info('Wrote Markdown tables to %s', cli.md_out)
    if cli.fig_out or cli.fig_png:
        make_figure(by_key, cli.fig_out, cli.fig_png)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
