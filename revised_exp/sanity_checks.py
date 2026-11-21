"""Fast correctness checks for the Exp 1 / Exp 2 pipeline; no full training.

Covers dimensions, scaling, look-ahead leakage, text alignment, the legacy
ablation patches, fitResidual freezing, checkpoint round-trips and setting
uniqueness on Agriculture (monthly, L=8). Exits non-zero on the first failure.

    python -m revised_exp.sanity_checks --models DLinear iTransformer
"""
import argparse
import contextlib
import io
import logging
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

import exp.exp_long_term_forecasting as legacy_exp
import run as run_entry
from data_provider.data_factory import data_provider
from data_provider.data_loader import Dataset_Custom
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from revised_exp import legacy_ablation
from revised_exp.exp_fit_full import Exp_FitFull
from revised_exp.exp_fit_residual import Exp_FitResidual
from revised_exp.modes import FUSION_MODES, LEGACY_ABLATION_MODES, REVISED_ABLATION_MODES
from revised_exp.setting import build_setting, stage_setting
from revised_exp.trainer import load_checkpoint, prepare_batch, run_model
from revised_models_common.text_encoder import render_prompt
from utils.tools import EarlyStopping

logger = logging.getLogger('sanity')

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(REPO_DIR, 'data', 'Algriculture').replace('\\', '/')
DATA_FILE = 'US_RetailBroilerComposite_Month.csv'
SEQ_LEN, LABEL_LEN = 8, 4
SEED = 2021
MAX_SETTING_LEN = 160


def quiet():
    # Legacy code reports progress with print(); keep the check log readable.
    return contextlib.redirect_stdout(io.StringIO())


class CheckFailed(AssertionError):
    pass


_passed = []


def check(condition, message):
    if not condition:
        raise CheckFailed(message)
    _passed.append(message)
    logger.info('PASS  %s', message)


def make_args(workdir, model, fusion_mode, ablation_mode, pred_len=6, w=0.1):
    argv = [
        '--task_name', 'long_term_forecast', '--is_training', '1',
        '--root_path', DATA_ROOT, '--data_path', DATA_FILE, '--model_id', 'sanity',
        '--model', model, '--data', 'custom',
        '--seq_len', str(SEQ_LEN), '--label_len', str(LABEL_LEN), '--pred_len', str(pred_len),
        '--seed', str(SEED), '--text_len', '4', '--prompt_weight', str(w), '--llm_model', 'BERT',
        '--num_workers', '0', '--fusion_mode', fusion_mode, '--ablation_mode', ablation_mode,
        '--save_name', os.path.join(workdir, 'save_name.txt'),
        '--checkpoints', os.path.join(workdir, 'checkpoints'),
    ]
    with quiet():
        args = run_entry.finalize_args(run_entry.build_parser().parse_args(argv))
    args.use_gpu = torch.cuda.is_available()
    return args


def build_exp(exp_cls, args, seed=SEED):
    run_entry.seed_everything(seed)
    with quiet():
        return exp_cls(args)


def first_batch(split):
    return next(iter(split.loader))


def randomize_head(model, seed=7):
    # A zero-initialized G would make text/leakage checks pass trivially.
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.g.parameters():
            param.copy_(torch.randn(param.shape, generator=gen).to(param.device) * 0.2)


# --------------------------------------------------------------------------- checks

def check_settings(workdir, models):
    settings = []
    for model in models:
        for pred_len in (6, 12):
            for fusion in FUSION_MODES:
                modes = LEGACY_ABLATION_MODES if fusion == 'legacy' else REVISED_ABLATION_MODES
                for ablation in modes:
                    base = build_setting(make_args(workdir, model, fusion, ablation, pred_len), 0)
                    settings.extend([base] if fusion != 'fit_residual'
                                    else [stage_setting(base, 1), stage_setting(base, 2)])
    check(len(settings) == len(set(settings)), f'{len(settings)} settings are pairwise distinct')
    longest = max(settings, key=len)
    check(len(longest) <= MAX_SETTING_LEN, f'longest setting is {len(longest)} <= {MAX_SETTING_LEN} chars')


def check_scaler_and_prior(workdir):
    args = make_args(workdir, 'DLinear', 'legacy', 'full')
    with quiet():
        dataset = data_provider(args, 'test')[0]
    df = pd.read_csv(os.path.join(DATA_ROOT, DATA_FILE))
    train_ot = df['OT'].values[:int(len(df) * 0.7)]
    check(np.isclose(dataset.scaler.mean_[0], train_ot.mean()) and
          np.isclose(dataset.scaler.scale_[0], train_ot.std(ddof=0)),
          'StandardScaler is fit on the train split of OT only')
    scaled_prior = (df['prior_history_avg'].values - train_ot.mean()) / train_ot.std(ddof=0)
    border1 = len(df) - int(len(df) * 0.2) - SEQ_LEN
    check(np.allclose(dataset.data_prior[:, 0], scaled_prior[border1:]),
          'B uses the same scaler as OT (same z-space as f(A) and targets)')
    ot, prior = df['OT'].values, df['prior_history_avg'].values
    check(np.abs(prior[12:] - ot[:-12]).max() < 1e-9,
          'Agriculture B[t] == OT[t-12]: for H <= 12, B never uses data after the forecast origin')


def check_text_alignment_and_dates(workdir, model):
    args = make_args(workdir, model, 'fit_full', 'full')
    exp = build_exp(Exp_FitFull, args)
    split = exp.splits.get('train')  # shuffled loader: index order is random
    batch_x, batch_y, _, _, index = first_batch(split)
    rows = split.text_cache.rows(index)
    expected_rows = index.numpy() % split.dataset.tot_len + SEQ_LEN
    check(np.array_equal(rows, expected_rows), f'[{model}] text row == s_end under a shuffled loader')
    first_target = batch_y[:, LABEL_LEN, 0].numpy()
    check(np.allclose(split.dataset.data_y[rows, 0], first_target),
          f'[{model}] text row is the first forecast step of its window')
    prompts = [render_prompt(t) for t in split.dataset.get_text(index)]
    direct = exp.splits.encoder.encode(prompts)
    check(torch.allclose(split.text_cache.lookup(index), direct, atol=1e-6),
          f'[{model}] cached text features equal direct encoding of get_text() prompts')

    df = pd.read_csv(os.path.join(DATA_ROOT, DATA_FILE))
    late = [i for i, (text, start) in enumerate(zip(df['Final_Search_4'], df['start_date']))
            if max(re.findall(r'(\d{4}-\d{2}-\d{2}):', str(text)) or ['0000-00-00']) >= start]
    check(not late, f'every dated fact in Final_Search_4 precedes its row start_date ({len(late)} violations)')


def check_revised_shapes_and_leakage(workdir, model, pred_len):
    for fusion, exp_cls in (('fit_full', Exp_FitFull), ('fit_residual', Exp_FitResidual)):
        args = make_args(workdir, model, fusion, 'full', pred_len)
        exp = build_exp(exp_cls, args)
        if fusion == 'fit_residual':
            exp.model.enter_stage2()
        split = exp.splits.get('test')
        raw = first_batch(split)
        exp.model.eval()
        with torch.no_grad():
            batch = prepare_batch(raw, split, args, exp.device)
            parts = run_model(exp.model, batch)
        shape = (args.batch_size, pred_len, 1)
        check(all(tuple(t.shape) == shape for t in (*parts, batch.target)),
              f'[{model}/{fusion}/H{pred_len}] f, G, total, y are all {shape}')
        check(torch.count_nonzero(parts.text) == 0 and torch.equal(parts.total, parts.base),
              f'[{model}/{fusion}/H{pred_len}] zero-init G: initial prediction == f(A)')
        check(all(torch.isfinite(t).all() and 0.05 < t.std().item() < 20 for t in (parts.base, batch.target)),
              f'[{model}/{fusion}/H{pred_len}] f(A) and y are finite and O(1) in z-space')

        randomize_head(exp.model)
        batch_x, batch_y, x_mark, y_mark, index = raw
        tampered_y = batch_y.clone()
        tampered_y[:, LABEL_LEN:, :] = torch.randn_like(tampered_y[:, LABEL_LEN:, :]) * 10
        with torch.no_grad():
            clean = run_model(exp.model, prepare_batch(raw, split, args, exp.device)).total
            tampered = run_model(exp.model, prepare_batch((batch_x, tampered_y, x_mark, y_mark, index),
                                                          split, args, exp.device)).total
        check(torch.equal(clean, tampered),
              f'[{model}/{fusion}/H{pred_len}] predictions ignore future targets (no look-ahead)')


def _text_shuffle_changes_output(exp, args):
    split = exp.splits.get('test')
    raw = first_batch(split)
    cache = split.text_cache
    original = cache.features
    exp.model.eval()
    with torch.no_grad():
        before = run_model(exp.model, prepare_batch(raw, split, args, exp.device)).total
        cache.features = original[torch.randperm(original.shape[0], generator=torch.Generator().manual_seed(0))]
        after = run_model(exp.model, prepare_batch(raw, split, args, exp.device)).total
        cache.features = original
    return not torch.equal(before, after)


def check_zero_text(workdir, model):
    args = make_args(workdir, model, 'fit_full', 'full')
    exp = build_exp(Exp_FitFull, args)
    randomize_head(exp.model)
    check(_text_shuffle_changes_output(exp, args),
          f'[{model}] positive control: shuffling text changes fit_full predictions')

    args = make_args(workdir, model, 'fit_full', 'zero_text')
    exp = build_exp(Exp_FitFull, args)
    randomize_head(exp.model)
    split = exp.splits.get('test')
    batch = prepare_batch(first_batch(split), split, args, exp.device)
    check(torch.count_nonzero(batch.text_emb) == 0, f'[{model}] zero_text feeds an all-zero text embedding')
    check(not _text_shuffle_changes_output(exp, args),
          f'[{model}] zero_text predictions are invariant to the text content')


def check_freeze(workdir, model):
    args = make_args(workdir, model, 'fit_residual', 'full')
    exp = build_exp(Exp_FitResidual, args)
    exp.model.enter_stage2()
    optimizer = exp.build_stage2_optimizer()
    backbone_ids = {id(p) for p in exp.model.f.parameters()}
    check(all(id(p) not in backbone_ids for g in optimizer.param_groups for p in g['params']),
          f'[{model}] stage-2 optimizer holds only G parameters')
    f_before = {k: v.clone() for k, v in exp.model.f.state_dict().items()}
    g_before = {k: v.clone() for k, v in exp.model.g.state_dict().items()}
    exp.model.train()
    check(not exp.model.f.training and exp.model.g.training,
          f'[{model}] model.train() keeps frozen f in eval mode (dropout off)')
    split = exp.splits.get('train')
    batch = prepare_batch(first_batch(split), split, args, exp.device)
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(run_model(exp.model, batch).total, batch.target)
    loss.backward()
    optimizer.step()
    f_after, g_after = exp.model.f.state_dict(), exp.model.g.state_dict()
    check(all(torch.equal(f_before[k], f_after[k]) for k in f_before),
          f'[{model}] f is bitwise unchanged after a stage-2 step')
    check(any(not torch.equal(g_before[k], g_after[k]) for k in g_before),
          f'[{model}] G is updated by the stage-2 step')


def check_checkpoint_roundtrip(workdir, model):
    for fusion, exp_cls in (('fit_full', Exp_FitFull), ('fit_residual', Exp_FitResidual)):
        args = make_args(workdir, model, fusion, 'full')
        setting = f'roundtrip_{model}_{fusion}'
        exp = build_exp(exp_cls, args)
        if fusion == 'fit_residual':
            exp.model.enter_stage2()
        randomize_head(exp.model)
        path = os.path.join(args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)
        with quiet():
            EarlyStopping().save_checkpoint(0.0, exp.model, path)

        fresh = build_exp(exp_cls, args, seed=SEED + 1)  # different init, so equality is meaningful
        if fusion == 'fit_residual':
            fresh.model.enter_stage2()
        load_checkpoint(fresh.model, args, setting, fresh.device)
        split = exp.splits.get('test')
        raw = first_batch(split)
        exp.model.eval()
        fresh.model.eval()
        with torch.no_grad():
            expected = run_model(exp.model, prepare_batch(raw, split, args, exp.device)).total
            actual = run_model(fresh.model, prepare_batch(raw, split, args, fresh.device)).total
        check(torch.equal(expected, actual) and torch.count_nonzero(expected - expected.mean()) > 0,
              f'[{model}/{fusion}] checkpoint restores f and G (identical predictions)')


def _legacy_test_preds(workdir, model, ablation, w, tag):
    legacy_ablation.apply_legacy_ablation(ablation)
    args = make_args(workdir, model, 'legacy', ablation, w=w)
    exp = build_exp(Exp_Long_Term_Forecast, args)
    setting = f'legacy_{tag}_{model}'
    with quiet():
        exp.test(setting, test=0)
    return np.load(os.path.join('results', setting, 'pred.npy')), args


def check_legacy_patches(workdir, model):
    try:
        preds, args = _legacy_test_preds(workdir, model, 'prior_only', 1.0, 'prior_only_w1')
        with quiet():
            dataset, loader = data_provider(args, 'test')
        prior = np.concatenate([legacy_ablation._ORIGINALS['get_prior_y'](dataset, idx)
                                for *_, idx in loader]).astype(np.float32)
        check(np.array_equal(preds, prior), f'[{model}] legacy prior_only, w=1: prediction == B exactly')

        preds, _ = _legacy_test_preds(workdir, model, 'text_only', 1.0, 'text_only_w1')
        check(np.abs(preds.mean(axis=1)).max() < 1e-4 and np.abs(preds.std(axis=1) - 1).max() < 0.05,
              f'[{model}] legacy text_only, w=1: prediction == norm_H(G) (B removed)')

        preds, _ = _legacy_test_preds(workdir, model, 'text_null', 1.0, 'text_null_w1')
        check(np.allclose(preds, preds[:1], atol=1e-6),
              f'[{model}] legacy text_null, w=1: text term identical for every window')
        with quiet():
            dataset, loader = data_provider(args, 'test')
        prompts = {render_prompt(t) for *_, idx in loader for t in dataset.get_text(idx)}
        # Dataset_Custom selects the text column twice (it is in `cols` and appended again),
        # so each row is a (2,) array and the null prompt renders as "['' '']".
        null_row = np.full(dataset.text.shape[1:], '', dtype=object)
        check(prompts == {render_prompt(null_row)},
              f'[{model}] legacy text_null renders one content-free prompt {render_prompt(null_row)[-30:]!r}')

        preds, _ = _legacy_test_preds(workdir, model, 'full_null', 1.0, 'full_null_w1')
        text_term = preds - prior
        check(np.allclose(text_term, text_term[:1], atol=1e-5) and not np.allclose(preds, preds[:1], atol=1e-5),
              f'[{model}] legacy full_null, w=1: prediction == B + one window-invariant text term')

        uni, uni_args = _legacy_test_preds(workdir, model, 'unimodal', 0.1, 'unimodal')
        zero_w, _ = _legacy_test_preds(workdir, model, 'full', 0.0, 'full_w0')
        check(uni_args.prompt_weight == 0 and np.array_equal(uni, zero_w),
              f'[{model}] legacy unimodal forces w=0 and equals full with w=0')
    finally:
        legacy_ablation.restore()
    check(legacy_exp.norm is legacy_ablation._ORIGINALS['norm'] and
          Dataset_Custom.get_prior_y is legacy_ablation._ORIGINALS['get_prior_y'] and
          Dataset_Custom.get_text is legacy_ablation._ORIGINALS['get_text'],
          f'[{model}] restore() reinstates the original legacy callables')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', default=['DLinear', 'iTransformer'])
    cli = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    logging.getLogger('revised_exp.legacy_ablation').setLevel(logging.WARNING)

    original_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix='mmtsf_sanity_', ignore_cleanup_errors=True) as workdir:
        # Legacy test() writes ./results and ./test_results relative to CWD; keep them out of the repo.
        os.chdir(workdir)
        try:
            check_settings(workdir, cli.models)
            check_scaler_and_prior(workdir)
            for model in cli.models:
                check_text_alignment_and_dates(workdir, model)
                for pred_len in (6, 12):
                    check_revised_shapes_and_leakage(workdir, model, pred_len)
                check_zero_text(workdir, model)
                check_freeze(workdir, model)
                check_checkpoint_roundtrip(workdir, model)
                check_legacy_patches(workdir, model)
        except CheckFailed as exc:
            logger.error('FAIL  %s', exc)
            logger.error('%d checks passed before the failure', len(_passed))
            sys.exit(1)
        finally:
            os.chdir(original_cwd)
    logger.info('ALL %d CHECKS PASSED', len(_passed))


if __name__ == '__main__':
    main()
