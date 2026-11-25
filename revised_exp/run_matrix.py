"""Run the full Exp 1 + Exp 2 matrix with parallel, resumable run.py workers.

Every (dataset, model, horizon, seed) cell runs ten variants once: the six
legacy Exp 1 variants and four revised Exp 2 variants (Exp 2's unimodal baseline
is Exp 1's legacy_unimodal run, so it is not trained twice). Both summaries are
then built from the same exp_tag:

    python -m revised_exp.run_matrix --exp_tag main --workers 8
    python -m revised_exp.summarize_results --exp exp1 --exp_tag main
    python -m revised_exp.summarize_results --exp exp2 --exp_tag main

All 22 backbones in models/ are covered. A few need non-default arguments to
run at the paper windows (model_overrides), and a few cannot run some windows at
all because of constructor defaults in models/ (unsupported_reason); those cells
are skipped for every variant, so paired comparisons stay complete.

A job is skipped when its exp_id is already in the results log, so the driver
can simply be restarted after an interruption. To pause without losing running
jobs, create notes/raw/<exp_tag>/PAUSE: the driver lets them finish, logs them,
and exits; delete the file and rerun the same command to resume. Workers write their records to
per-job files and only this process appends to the shared log: Windows append
mode seeks then writes, which is not atomic across processes.

GPU memory, not the worker count, limits the heavier backbones (12 Crossformer
runs fill 12 GB). A GPU job is therefore launched only once enough device memory
is free, and a run that still dies of CUDA OOM is retried after a backoff.

On Windows the driver also keeps the machine and display awake while it runs
(keep_awake): on a Modern Standby laptop the display-off idle timeout enters
standby even with sleep set to "never", and standby caps the GPU at a low power
state that made jobs ~30x slower.
"""
import argparse
import contextlib
import io
import itertools
import json
import logging
import math
import os
import random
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

# Every backbone registered in exp/exp_basic.py (Exp_Basic.model_dict).
MODELS = (
    'DLinear', 'iTransformer', 'Autoformer', 'Crossformer', 'ETSformer', 'FEDformer', 'FiLM', 'FreTS',
    'Informer', 'Koopa', 'LightTS', 'MICN', 'Nonstationary_Transformer', 'PatchTST', 'Pyraformer',
    'Reformer', 'SegRNN', 'TSMixer', 'TiDE', 'TimeMixer', 'TimesNet', 'Transformer',
)

# ETSformer's FourierLayer indexes the CPU tensor rfftfreq(t) with CUDA top-k indices,
# which raises on any GPU run; on CPU the identical code works, so it runs there.
CPU_ONLY_MODELS = frozenset({'ETSformer'})


def model_overrides(model, spec, pred_len):
    """run.py arguments a backbone needs to run at the paper windows at all.

    Every other model keeps run.py's defaults (d_model 512, d_ff 2048, ...), as the
    shipped scripts do. Each override was found with a forward/backward probe at
    L=8/H 6-12 and L=36/H 12-48, or by a run that crashed in the loader; none is a
    tuned hyperparameter.
    """
    if model == 'LightTS':
        # run.py clamps seq_len to pred_len when H < L, so weekly H12 gets a 12-step
        # lookback, shorter than label_len 18: the decoder slice then starts before
        # the series and default_collate fails on empty rows. LightTS never reads the
        # decoder input and the loss uses only the last pred_len steps, so label_len
        # just has to fit (half the clamped lookback, the L/2 convention).
        seq_len = pred_len if pred_len < spec.seq_len else spec.seq_len
        return {'--label_len': str(seq_len // 2)} if spec.label_len > seq_len else {}
    if model == 'ETSformer':
        # Asserts e_layers == d_layers. Its FourierLayer keeps top_k of the t/2 - 1
        # non-DC, non-Nyquist bins of the lookback: L=8 has only 3.
        return {'--d_layers': '2', '--top_k': str(min(5, spec.seq_len // 2 - 1))}
    if model == 'MICN':
        # Builds the decoder over seq_len + pred_len steps, so the decoder input
        # (label_len + pred_len) must have the same length.
        return {'--label_len': str(spec.seq_len)}
    if model == 'SegRNN':
        # seq_len and pred_len must be whole numbers of segments (default 48 > L).
        return {'--seg_len': str(math.gcd(spec.seq_len, *spec.horizons))}
    if model == 'TimeMixer':
        # down_sampling_method=None crashes in forecast(). Two avg levels is the most
        # L=36 allows: the marks are sliced (36->18->9->5) while values are pooled (->4).
        return {'--down_sampling_method': 'avg', '--down_sampling_layers': '2', '--down_sampling_window': '2'}
    if model == 'TimesNet':
        # At d_model 512 / d_ff 2048 the six-kernel Inception blocks hold ~1.2B
        # parameters (OOM on 12 GB); TSLib's own small-dataset (ETTh1) setting.
        return {'--d_model': '16', '--d_ff': '32'}
    return {}


def unsupported_reason(model, spec, pred_len):
    """Why a backbone cannot run a (seq_len, pred_len) cell, or None if it can.

    These limits come from constructor defaults in models/, which must stay
    byte-identical to upstream, so the cell is skipped rather than worked around.
    """
    if model == 'Koopa' and math.ceil(spec.seq_len / pred_len) < 2:
        return 'Koopa uses seg_len = pred_len and needs >= 2 lookback segments (H < L)'
    if model == 'LightTS':
        seq_len = pred_len if pred_len < spec.seq_len else spec.seq_len  # run.py's LightTS clamp
        if seq_len % min(pred_len, seq_len, 24) != 0:
            return 'LightTS needs seq_len divisible by its chunk size min(H, L, 24)'
    if model == 'Pyraformer' and spec.seq_len < 16:
        return 'Pyraformer window_size [4, 4] needs L >= 16 for its two pyramid convolutions'
    return None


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
    args = {
        '--task_name': 'long_term_forecast', '--is_training': '1',
        '--root_path': f'./data/{job.data}', '--data_path': spec.csv,
        '--model_id': f'{job.data}_{job.seed}_{spec.seq_len}_{job.pred_len}',
        '--model': job.model, '--data': 'custom', '--features': 'M',
        '--seq_len': str(spec.seq_len), '--label_len': str(spec.label_len), '--pred_len': str(job.pred_len),
        '--des': 'Exp', '--seed': str(job.seed),
        '--text_len': str(cfg.text_len), '--prompt_weight': f'{weight:g}', '--pool_type': 'avg',
        '--llm_model': 'BERT', '--use_fullmodel': '0',
        '--train_epochs': str(cfg.train_epochs), '--num_workers': '0',
        '--fusion_mode': job.fusion_mode, '--ablation_mode': job.ablation_mode, '--exp_tag': cfg.exp_tag,
        '--save_name': files['txt'], '--results_log': files['jsonl'],
    }
    # Overrides replace keys in place, so every flag appears exactly once.
    args.update(model_overrides(job.model, spec, job.pred_len))
    return [token for pair in args.items() for token in pair]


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
    """(jobs, skipped) where skipped maps (model, data, pred_len) to the reason."""
    jobs, skipped = [], {}
    # Seed outermost: after the first seed finishes, every table already has one complete column.
    for seed, data, model in itertools.product(cfg.seeds, cfg.datasets, cfg.models):
        for pred_len in DATASETS[data].horizons:
            if cfg.horizons and pred_len not in cfg.horizons:
                continue
            reason = unsupported_reason(model, DATASETS[data], pred_len)
            if reason:
                skipped[(model, data, pred_len)] = reason
                continue
            for fusion_mode, ablation_mode in cfg.variants:
                jobs.append(Job(data, model, pred_len, seed, fusion_mode, ablation_mode))
    return jobs, skipped


def prune_checkpoints(records):
    """Delete the checkpoint files of a finished, logged job.

    Each run's checkpoint is read back only by its own test(); keeping all of them
    for 22 backbones would need ~600 GB. Only the named file and its then-empty
    directory are removed.
    """
    for record in records:
        ckpt_dir = os.path.join('checkpoints', record['exp_id'])
        ckpt = os.path.join(ckpt_dir, 'checkpoint.pth')
        if os.path.isfile(ckpt):
            os.remove(ckpt)
        with contextlib.suppress(OSError):  # not empty or already gone: leave it
            os.rmdir(ckpt_dir)


# Allocation failures seen under device-memory pressure (torch, cuBLAS, cuDNN).
OOM_MARKERS = ('out of memory', 'CUBLAS_STATUS_ALLOC_FAILED', 'CUDNN_STATUS_ALLOC_FAILED')


def gpu_free_mib():
    """Free memory of GPU 0 in MiB, or None when nvidia-smi cannot tell."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


@contextlib.contextmanager
def keep_awake():
    """Hold off idle standby and display-off for as long as the block runs (Windows only).

    The request belongs to the calling thread and lapses when it ends or the process
    exits, so no power setting is changed. The lid and power button still sleep.
    """
    if sys.platform != 'win32':
        yield
        return
    import ctypes
    es_continuous, es_system_required, es_display_required = 0x80000000, 0x00000001, 0x00000002
    kernel32 = ctypes.windll.kernel32
    if not kernel32.SetThreadExecutionState(es_continuous | es_system_required | es_display_required):
        logger.warning('SetThreadExecutionState failed; the machine may idle into standby mid-run')
    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(es_continuous)


def hit_oom(log_path):
    with contextlib.suppress(OSError), open(log_path, encoding='utf-8', errors='replace') as fh:
        text = fh.read()
        return any(marker in text for marker in OOM_MARKERS)
    return False


class Runner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.log_lock = threading.Lock()
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                        OMP_NUM_THREADS=str(cfg.threads_per_job), MKL_NUM_THREADS=str(cfg.threads_per_job))

    def wait_for_gpu_memory(self):
        """Hold a launch until min_free_gpu_mib is free (or gpu_wait_timeout passes).

        A run's memory grows only after it starts, so this gate cannot prevent every
        OOM; it caps how many heavy backbones share the GPU, and the retry in run()
        covers the races. Poll intervals are jittered so that waiting workers do not
        all see the same freed memory and launch together.
        """
        if self.cfg.min_free_gpu_mib <= 0:
            return
        deadline = time.monotonic() + self.cfg.gpu_wait_timeout
        while time.monotonic() < deadline:
            free = gpu_free_mib()
            if free is None or free >= self.cfg.min_free_gpu_mib:
                return
            time.sleep(random.uniform(10, 20))

    def attempt(self, argv, files, env):
        """One run.py process; returns an error string, or None when it exited cleanly."""
        for path in (files['jsonl'], files['txt']):
            if os.path.exists(path):
                os.remove(path)  # leftovers of an interrupted attempt would be merged twice
        with open(files['log'], 'w', encoding='utf-8') as log_fh:
            try:
                proc = subprocess.run([sys.executable, '-u', 'run.py', *argv], cwd=REPO_DIR, env=env,
                                      stdout=log_fh, stderr=subprocess.STDOUT, timeout=self.cfg.job_timeout)
            except subprocess.TimeoutExpired:
                return f'timed out after {self.cfg.job_timeout}s'
        return None if proc.returncode == 0 else f'exit code {proc.returncode}; see {files["log"]}'

    def run(self, job, argv, files):
        gpu_job = job.model not in CPU_ONLY_MODELS
        # run.py sets use_gpu from torch.cuda.is_available(); hiding the GPU is the only switch.
        # '-1', not '': on Windows an empty CUDA_VISIBLE_DEVICES still exposes the GPU.
        env = self.env if gpu_job else dict(self.env, CUDA_VISIBLE_DEVICES='-1')
        start = time.monotonic()
        for attempt in range(self.cfg.oom_retries + 1):
            if gpu_job:
                self.wait_for_gpu_memory()
            error = self.attempt(argv, files, env)
            if error is None or not gpu_job or not hit_oom(files['log']) or attempt == self.cfg.oom_retries:
                break
            delay = min(60 * (attempt + 1), 300)
            logger.warning('%s hit CUDA OOM (attempt %d of %d); retrying in %ds',
                           job.name, attempt + 1, self.cfg.oom_retries + 1, delay)
            time.sleep(delay)
        elapsed = time.monotonic() - start
        if error is not None:
            return False, elapsed, error

        with open(files['jsonl'], encoding='utf-8') as fh:
            records = [line for line in fh if line.strip()]
        if len(records) != job.expected_records:
            return False, elapsed, f'{len(records)} records, expected {job.expected_records}'
        with self.log_lock:
            with open(self.cfg.results_log, 'a', encoding='utf-8') as fh:
                fh.writelines(line if line.endswith('\n') else line + '\n' for line in records)
        parsed = [json.loads(line) for line in records]
        if self.cfg.prune_checkpoints:
            prune_checkpoints(parsed)  # only after the records are safely in the shared log
        return True, elapsed, parsed[-1]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp_tag', default='main')
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument('--models', nargs='+', default=list(MODELS), choices=list(MODELS))
    parser.add_argument('--horizons', nargs='+', type=int, default=None,
                        help="restrict to these pred_lens (default: each dataset's paper horizons)")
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
    parser.add_argument('--oom_retries', type=int, default=8, help='reruns of a GPU job that died of CUDA OOM')
    parser.add_argument('--min_free_gpu_mib', type=int, default=1536,
                        help='free device memory required to launch a GPU job (0 disables the gate)')
    parser.add_argument('--gpu_wait_timeout', type=int, default=1800,
                        help='seconds a launch waits for free GPU memory before going ahead anyway')
    parser.add_argument('--results_log', default='notes/results/runs.jsonl')
    parser.add_argument('--prune_checkpoints', action='store_true',
                        help="delete each job's checkpoint.pth once its records are logged")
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
    jobs, skipped = build_jobs(cfg)
    for (model, data, pred_len), reason in sorted(skipped.items()):
        logger.info('skip %s %s H=%d (all seeds and variants): %s', model, data, pred_len, reason)
    pending = []
    for job in jobs:
        files = job_files(cfg, job)
        argv_job = job_argv(job, cfg, files)
        if expected_exp_id(argv_job, job.fusion_mode) not in done:
            pending.append((job, argv_job, files))
    total = len(jobs)
    logger.info('%d jobs in matrix (%d cells skipped), %d already logged, %d pending (workers=%d)',
                total, len(skipped), total - len(pending), len(pending), cfg.workers)
    if cfg.dry_run:
        for job, _, _ in pending:
            logger.info('pending %s', job.name)
        return 0
    pause_path = os.path.join('notes', 'raw', cfg.exp_tag, 'PAUSE')
    if os.path.exists(pause_path):
        raise SystemExit(f'{pause_path} exists: delete it to resume the matrix')

    runner = Runner(cfg)
    failures = []
    finished = 0
    paused = False
    start = time.monotonic()
    # Submit lazily so that hitting max_failures stops new launches instead of draining a full queue.
    queue = iter(pending)
    with keep_awake(), ThreadPoolExecutor(max_workers=cfg.workers) as pool:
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
            # Graceful pause: running jobs finish and are logged, nothing new starts.
            if paused or os.path.exists(pause_path):
                if not paused:
                    logger.warning('%s found: draining %d running jobs, launching no more', pause_path, len(futures))
                paused = True
                continue
            for item in itertools.islice(queue, 1):
                futures[pool.submit(runner.run, *item)] = item[0]

    logger.info('Finished %d jobs in %.1fh with %d failures', finished, (time.monotonic() - start) / 3600,
                len(failures))
    if paused:
        logger.warning('Paused with %d jobs not started; delete %s and rerun the same command to resume',
                       len(pending) - finished, pause_path)
    for name, info in failures:
        logger.error('failed: %s (%s)', name, info)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
