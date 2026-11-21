"""Append one JSON line per finished run to notes/results/runs.jsonl.

The log is the single source for summary tables, so each row carries the code
version and every field needed to regroup runs without re-parsing setting names.
"""
import datetime
import json
import logging
import os
import subprocess

import numpy as np

from revised_exp.modes import mode_name
from revised_exp.setting import config_hash

logger = logging.getLogger(__name__)

_REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_state():
    """Return (commit, dirty); dirty matters because runs often precede commits."""
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=_REPO_DIR, capture_output=True,
                                text=True, check=True).stdout.strip()
        status = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=_REPO_DIR,
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.error('Could not read git state: %s', exc)
        return 'unknown', None
    return commit, bool(status)


def legacy_metrics(setting):
    """Read metrics that legacy Exp_Long_Term_Forecast.test() wrote to ./results/<setting>/."""
    folder = os.path.join('./results', setting)
    try:
        mae, mse, rmse, mape, mspe = np.load(os.path.join(folder, 'metrics.npy')).tolist()
        n_windows = int(np.load(os.path.join(folder, 'pred.npy'), mmap_mode='r').shape[0])
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'Legacy test outputs missing or malformed in {folder}: {exc}') from exc
    return {'exp_id': setting, 'stage': None, 'mse': mse, 'mae': mae, 'rmse': rmse,
            'mape': mape, 'mspe': mspe, 'n_test_windows': n_windows}


def build_record(args, metrics, train_sigma, git):
    commit, dirty = git
    stage = metrics.get('stage')
    w = args.prompt_weight if args.fusion_mode == 'legacy' else None
    return {
        'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
        'git_commit': commit,
        'git_dirty': dirty,
        'exp_tag': args.exp_tag,
        'exp_id': metrics['exp_id'],
        'mode': mode_name(args.fusion_mode, args.ablation_mode, stage),
        'fusion_mode': args.fusion_mode,
        'ablation_mode': args.ablation_mode,
        'stage': stage,
        'model': args.model,
        'data': os.path.basename(os.path.normpath(args.root_path)),
        'data_path': args.data_path,
        'seq_len': args.seq_len,
        'label_len': args.label_len,
        'pred_len': args.pred_len,
        'seed': args.seed,
        'w': w,
        'llm': args.llm_model,
        'text_len': args.text_len,
        'config_hash': config_hash(args),
        'test_mse': metrics['mse'],
        'test_mae': metrics['mae'],
        'test_rmse': metrics['rmse'],
        'n_test_windows': metrics['n_test_windows'],
        'train_sigma': train_sigma,
        # Metrics are computed in the StandardScaler space fit on the train split;
        # these rescale them to the original units (MAPE/MSPE are not convertible).
        'test_mse_orig': metrics['mse'] * train_sigma ** 2,
        'test_mae_orig': metrics['mae'] * train_sigma,
    }


def log_run(record, path):
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(record) + '\n')
    except OSError as exc:
        logger.error('Failed to append run record %s to %s: %s', record.get('exp_id'), path, exc)
        raise
    logger.info('Logged %s mse=%.6f mae=%.6f -> %s', record['mode'], record['test_mse'],
                record['test_mae'], path)
