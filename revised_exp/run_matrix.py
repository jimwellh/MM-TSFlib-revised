"""Run the full Exp 1 + Exp 2 matrix with parallel, resumable run.py workers.

Every (dataset, model, horizon, seed) cell runs ten variants once: the six
legacy Exp 1 variants and four revised Exp 2 variants (Exp 2's unimodal baseline
is Exp 1's legacy_unimodal run, so it is not trained twice). Both summaries are
then built from the same exp_tag:

    python -m revised_exp.run_matrix --exp_tag main --workers 8
    python -m revised_exp.summarize_results --exp exp1 --exp_tag main
    python -m revised_exp.summarize_results --exp exp2 --exp_tag main

A job is skipped when its exp_id is already in the results log, so the driver
can simply be restarted after an interruption. Workers write their records to
per-job files and only this process appends to the shared log: Windows append
mode seeks then writes, which is not atomic across processes.
"""
import argparse
import contextlib
import io
import itertools
import json
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

logger = logging.getLogger('run_matrix')

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class DatasetSpec:
    csv: str
    seq_len: int
    label_len: int
    horizons: tuple


# Paper App. K.4 windows: L=8 for monthly, L=36 for weekly data. Environment
# (daily, shipped as .rar, L=96, H up to 336) is left out: it costs more than the
# other eight domains combined and its prior_history_avg was never audited.
#
# --freq is not passed, so every run uses run.py's default 'h' like the shipped
# week_health.sh. 'w' is not an option: WeekOfYear in utils/timefeatures.py yields
# a pandas UInt32 column under pandas 1.5.3, data_stamp becomes an object array and
# default_collate raises TypeError.
_MONTHLY = dict(seq_len=8, label_len=4, horizons=(6, 8, 10, 12))
_WEEKLY = dict(seq_len=36, label_len=18, horizons=(12, 24, 36, 48))
DATASETS = {
    'Algriculture': DatasetSpec('US_RetailBroilerComposite_Month.csv', **_MONTHLY),
    'Climate': DatasetSpec('US_precipitation_month.csv', **_MONTHLY),
    'Economy': DatasetSpec('US_TradeBalance_Month.csv', **_MONTHLY),
    'Security': DatasetSpec('US_FEMAGrant_Month.csv', **_MONTHLY),
    'SocialGood': DatasetSpec('Unadj_UnemploymentRate_ALL_processed.csv', **_MONTHLY),
    'Traffic': DatasetSpec('US_VMT_Month.csv', **_MONTHLY),
    'Energy': DatasetSpec('US_GasolinePrice_Week.csv', **_WEEKLY),
    'Public_Health': DatasetSpec('US_FLURATIO_Week.csv', **_WEEKLY),
}

# (fusion_mode, ablation_mode)
VARIANTS = (
    ('legacy', 'unimodal'), ('legacy', 'prior_only'), ('legacy', 'text_only'),
    ('legacy', 'text_null'), ('legacy', 'full'), ('legacy', 'full_null'),
    ('fit_residual', 'full'), ('fit_residual', 'zero_text'),
    ('fit_full', 'full'), ('fit_full', 'zero_text'),
)


@dataclass(frozen=True)
class Job:
    data: str
    model: str
    pred_len: int
    seed: int
    fusion_mode: str
    ablation_mode: str

    @property
    def name(self):
        # Short on purpose: per-job files sit next to the long setting-named checkpoints.
        return f'{self.data}_{self.model}_H{self.pred_len}_sd{self.seed}_{self.fusion_mode}_{self.ablation_mode}'

    @property
    def expected_records(self):
        # fitResidual also logs its stage-1 model (f trained alone).
        return 2 if self.fusion_mode == 'fit_residual' else 1


def job_argv(job, cfg, files):
    spec = DATASETS[job.data]
    weight = cfg.w if job.fusion_mode == 'legacy' else 0.0
    return [
        '--task_name', 'long_term_forecast', '--is_training', '1',
        '--root_path', f'./data/{job.data}', '--data_path', spec.csv,
        '--model_id', f'{job.data}_{job.seed}_{spec.seq_len}_{job.pred_len}',
        '--model', job.model, '--data', 'custom', '--features', 'M',
        '--seq_len', str(spec.seq_len), '--label_len', str(spec.label_len), '--pred_len', str(job.pred_len),
        '--des', 'Exp', '--seed', str(job.seed),
        '--text_len', str(cfg.text_len), '--prompt_weight', f'{weight:g}', '--pool_type', 'avg',
        '--llm_model', 'BERT', '--use_fullmodel', '0',
        '--train_epochs', str(cfg.train_epochs), '--num_workers', '0',
        '--fusion_mode', job.fusion_mode, '--ablation_mode', job.ablation_mode, '--exp_tag', cfg.exp_tag,
        '--save_name', files['txt'], '--results_log', files['jsonl'],
    ]


def expected_exp_id(argv, fusion_mode):
    """The exp_id run.py will log for this argv, derived with run.py's own parser."""
    import run as run_entry  # heavy (torch, transformers); only needed once per driver
    from revised_exp.setting import build_setting, stage_setting

    with contextlib.redirect_stdout(io.StringIO()):  # finalize_args prints an upstream banner
        args = run_entry.finalize_args(run_entry.build_parser().parse_args(argv))
    setting = build_setting(args, 0)
    return stage_setting(setting, 2) if fusion_mode == 'fit_residual' else setting


def logged_exp_ids(path, exp_tag):
    # Only this exp_tag counts: an identical run logged under another tag (e.g. repro)
    # would be invisible to `summarize_results --exp_tag <this tag>`.
    if not os.path.isfile(path):
        return set()
    with open(path, encoding='utf-8') as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    return {r['exp_id'] for r in records if r.get('exp_tag') == exp_tag}


def job_files(cfg, job):
    folder = os.path.join('notes', 'raw', cfg.exp_tag)
    return {ext: os.path.join(folder, f'{job.name}.{ext}').replace('\\', '/') for ext in ('log', 'jsonl', 'txt')}


def build_jobs(cfg):
    jobs = []
    # Seed outermost: after the first seed finishes, every table already has one complete column.
    for seed, data, model in itertools.product(cfg.seeds, cfg.datasets, cfg.models):
        for pred_len in DATASETS[data].horizons:
            for fusion_mode, ablation_mode in cfg.variants:
                jobs.append(Job(data, model, pred_len, seed, fusion_mode, ablation_mode))
    return jobs


class Runner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.log_lock = threading.Lock()
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                        OMP_NUM_THREADS=str(cfg.threads_per_job), MKL_NUM_THREADS=str(cfg.threads_per_job))

    def run(self, job, argv, files):
        for path in (files['jsonl'], files['txt']):
            if os.path.exists(path):
                os.remove(path)  # leftovers of an interrupted attempt would be merged twice
        start = time.monotonic()
        with open(files['log'], 'w', encoding='utf-8') as log_fh:
            try:
                proc = subprocess.run([sys.executable, '-u', 'run.py', *argv], cwd=REPO_DIR, env=self.env,
                                      stdout=log_fh, stderr=subprocess.STDOUT, timeout=self.cfg.job_timeout)
            except subprocess.TimeoutExpired:
                return False, time.monotonic() - start, f'timed out after {self.cfg.job_timeout}s'
        elapsed = time.monotonic() - start
        if proc.returncode != 0:
            return False, elapsed, f'exit code {proc.returncode}; see {files["log"]}'

        with open(files['jsonl'], encoding='utf-8') as fh:
            records = [line for line in fh if line.strip()]
        if len(records) != job.expected_records:
            return False, elapsed, f'{len(records)} records, expected {job.expected_records}'
        with self.log_lock:
            with open(self.cfg.results_log, 'a', encoding='utf-8') as fh:
                fh.writelines(line if line.endswith('\n') else line + '\n' for line in records)
        return True, elapsed, json.loads(records[-1])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp_tag', default='main')
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument('--models', nargs='+', default=['DLinear', 'iTransformer'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[2021, 2022, 2023])
    parser.add_argument('--variants', nargs='+', default=[f'{f}:{a}' for f, a in VARIANTS],
                        choices=[f'{f}:{a}' for f, a in VARIANTS], help='fusion_mode:ablation_mode pairs')
    parser.add_argument('--w', type=float, default=0.1, help='legacy prompt weight (shipped scripts: 0.1)')
    parser.add_argument('--text_len', type=int, default=4)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--threads_per_job', type=int, default=3,
                        help='OMP/MKL threads per run.py, so workers do not oversubscribe the CPU')
    parser.add_argument('--job_timeout', type=int, default=3600, help='seconds before a hung run is killed')
    parser.add_argument('--max_failures', type=int, default=10, help='stop scheduling after this many failures')
    parser.add_argument('--results_log', default='notes/results/runs.jsonl')
    parser.add_argument('--dry_run', action='store_true', help='list pending jobs and exit')
    cfg = parser.parse_args(argv)
    cfg.variants = [tuple(v.split(':')) for v in cfg.variants]
    return cfg


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    # expected_exp_id replays finalize_args per job; its w-override notice is noise here.
    logging.getLogger('revised_exp.modes').setLevel(logging.WARNING)
    cfg = parse_args(argv)
    os.chdir(REPO_DIR)
    os.makedirs(os.path.join('notes', 'raw', cfg.exp_tag), exist_ok=True)
    os.makedirs(os.path.dirname(cfg.results_log) or '.', exist_ok=True)
    try:
        # Fail before hours of training rather than at the first merge.
        open(cfg.results_log, 'a', encoding='utf-8').close()
    except OSError as exc:
        raise SystemExit(f'Results log {cfg.results_log} is not writable: {exc}') from exc

    done = logged_exp_ids(cfg.results_log, cfg.exp_tag)
    pending = []
    for job in build_jobs(cfg):
        files = job_files(cfg, job)
        argv_job = job_argv(job, cfg, files)
        if expected_exp_id(argv_job, job.fusion_mode) not in done:
            pending.append((job, argv_job, files))
    total = len(build_jobs(cfg))
    logger.info('%d jobs in matrix, %d already logged, %d pending (workers=%d)',
                total, total - len(pending), len(pending), cfg.workers)
    if cfg.dry_run:
        for job, _, _ in pending:
            logger.info('pending %s', job.name)
        return 0

    runner = Runner(cfg)
    failures = []
    finished = 0
    start = time.monotonic()
    # Submit lazily so that hitting max_failures stops new launches instead of draining a full queue.
    queue = iter(pending)
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        futures = {pool.submit(runner.run, *item): item[0] for item in itertools.islice(queue, cfg.workers)}
        while futures:
            future = next(as_completed(futures))
            job = futures.pop(future)
            try:
                ok, elapsed, info = future.result()
            except Exception as exc:  # a driver-side bug must not silently drop the job
                ok, elapsed, info = False, 0.0, f'driver error: {type(exc).__name__}: {exc}'
            finished += 1
            rate = (time.monotonic() - start) / finished
            eta_h = rate * (len(pending) - finished) / 3600
            if ok:
                logger.info('[%d/%d] %s %.0fs | mse %.4f mae %.4f | ETA %.1fh', finished, len(pending),
                            job.name, elapsed, info['test_mse'], info['test_mae'], eta_h)
            else:
                failures.append((job.name, info))
                logger.error('[%d/%d] FAILED %s after %.0fs: %s', finished, len(pending), job.name, elapsed, info)
            if len(failures) >= cfg.max_failures:
                logger.error('Reached %d failures; not launching further jobs', len(failures))
                continue
            for item in itertools.islice(queue, 1):
                futures[pool.submit(runner.run, *item)] = item[0]

    logger.info('Finished %d jobs in %.1fh with %d failures', finished, (time.monotonic() - start) / 3600,
                len(failures))
    for name, info in failures:
        logger.error('failed: %s (%s)', name, info)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
