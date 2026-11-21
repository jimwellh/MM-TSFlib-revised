"""Training / evaluation loop shared by the revised exps.

Reuses the legacy data_provider, EarlyStopping and metric so revised runs score
exactly the same windows (drop_last included), in the same scaled space, as the
legacy Exp 1 variants. AMP is deliberately unsupported (see revised_exp.modes).
"""
import logging
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from data_provider.data_factory import data_provider
from revised_models_common.backbone import build_decoder_input
from revised_models_common.text_encoder import FrozenTextEncoder, TextFeatureCache
from utils.metrics import metric
from utils.tools import EarlyStopping

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Split:
    flag: str
    dataset: object
    loader: object
    text_cache: TextFeatureCache


class SplitProvider:
    """Builds each split once; the frozen encoder is loaded lazily and shared across splits."""

    def __init__(self, args, device):
        self._args = args
        self._device = device
        self._encoder = None
        self._splits = {}

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = FrozenTextEncoder(self._args.llm_model, self._args.use_fullmodel,
                                              self._args.llm_layers, self._device)
        return self._encoder

    def get(self, flag):
        if flag not in self._splits:
            dataset, loader = data_provider(self._args, flag)
            self._splits[flag] = Split(flag, dataset, loader, TextFeatureCache(dataset, self.encoder))
        return self._splits[flag]


@dataclass(frozen=True)
class Batch:
    x: torch.Tensor
    x_mark: torch.Tensor
    dec_inp: torch.Tensor
    y_mark: torch.Tensor
    text_emb: torch.Tensor
    target: torch.Tensor


def prepare_batch(raw, split, args, device):
    batch_x, batch_y, batch_x_mark, batch_y_mark, index = raw
    batch_x = batch_x.float().to(device)
    batch_y = batch_y.float().to(device)
    text_emb = split.text_cache.lookup(index)
    if args.ablation_mode == 'zero_text':
        text_emb = torch.zeros_like(text_emb)
    return Batch(
        x=batch_x,
        x_mark=batch_x_mark.float().to(device),
        dec_inp=build_decoder_input(batch_y, args.label_len, args.pred_len),
        y_mark=batch_y_mark.float().to(device),
        text_emb=text_emb,
        target=batch_y[:, -args.pred_len:, :],
    )


def run_model(model, batch):
    return model(batch.x, batch.x_mark, batch.dec_inp, batch.y_mark, batch.text_emb)


def _log_scales(parts, batch, tag):
    def stats(t):
        return t.mean().item(), t.std().item()
    logger.info('%s first-batch scale | f %.3f/%.3f | G %.3f/%.3f | y %.3f/%.3f (mean/std, z-space)',
                tag, *stats(parts.base), *stats(parts.text), *stats(batch.target))


def train_epoch(model, split, optimizer, criterion, args, device, log_tag=None):
    model.train()
    losses = []
    for i, raw in enumerate(split.loader):
        batch = prepare_batch(raw, split, args, device)
        optimizer.zero_grad()
        parts = run_model(model, batch)
        if log_tag is not None and i == 0:
            _log_scales(parts, batch, log_tag)
        loss = criterion(parts.total, batch.target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.average(losses)) if losses else float('nan')


@torch.no_grad()
def evaluate(model, split, criterion, args, device):
    model.eval()
    losses = [criterion(run_model(model, batch).total, batch.target).item()
              for batch in (prepare_batch(raw, split, args, device) for raw in split.loader)]
    if not losses:
        # Same outcome as legacy vali(): NaN loss, and EarlyStopping then saves every epoch.
        logger.warning('%s split yields zero batches under drop_last=True; loss is NaN', split.flag)
        return float('nan')
    return float(np.average(losses))


def checkpoint_path(args, setting):
    return os.path.join(args.checkpoints, setting, 'checkpoint.pth')


def load_checkpoint(model, args, setting, device):
    path = checkpoint_path(args, setting)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'No checkpoint for setting {setting} at {path}')
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))


def fit_with_early_stopping(model, optimizer, splits, args, device, setting, validate_initial=False):
    """Train until early stopping, then reload the best checkpoint into `model`.

    validate_initial scores the untrained state as an epoch-0 candidate; fitResidual
    stage 2 uses it so "no correction" (G = 0) remains selectable on validation.
    """
    train_split, val_split, test_split = splits.get('train'), splits.get('val'), splits.get('test')
    os.makedirs(os.path.join(args.checkpoints, setting), exist_ok=True)
    early_stopping = EarlyStopping(patience=args.patience, verbose=True)
    criterion = nn.MSELoss()
    ckpt_dir = os.path.join(args.checkpoints, setting)

    if validate_initial:
        vali_loss = evaluate(model, val_split, criterion, args, device)
        logger.info('%s epoch 0 (untrained) | vali %.7f', setting, vali_loss)
        early_stopping(vali_loss, model, ckpt_dir)

    for epoch in range(args.train_epochs):
        train_loss = train_epoch(model, train_split, optimizer, criterion, args, device,
                                 log_tag=setting if epoch == 0 else None)
        vali_loss = evaluate(model, val_split, criterion, args, device)
        test_loss = evaluate(model, test_split, criterion, args, device)
        logger.info('%s epoch %d | train %.7f vali %.7f test %.7f',
                    setting, epoch + 1, train_loss, vali_loss, test_loss)
        early_stopping(vali_loss, model, ckpt_dir)
        if early_stopping.early_stop:
            logger.info('%s early stopping at epoch %d', setting, epoch + 1)
            break

    load_checkpoint(model, args, setting, device)


@torch.no_grad()
def predict(model, split, args, device):
    model.eval()
    preds, trues = [], []
    for raw in split.loader:
        batch = prepare_batch(raw, split, args, device)
        preds.append(run_model(model, batch).total.cpu().numpy())
        trues.append(batch.target.cpu().numpy())
    if not preds:
        raise RuntimeError(f'{split.flag} split yields zero batches; cannot compute test metrics')
    return np.concatenate(preds), np.concatenate(trues)


def test_and_save(model, split, setting, args, device, stage=None):
    """Score the test split and write outputs in the same layout as legacy test()."""
    preds, trues = predict(model, split, args, device)
    mae, mse, rmse, mape, mspe = (float(v) for v in metric(preds, trues))

    folder = os.path.join('./results', setting)
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe]))
    np.save(os.path.join(folder, 'pred.npy'), preds)
    np.save(os.path.join(folder, 'true.npy'), trues)

    parent = os.path.dirname(args.save_name)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(args.save_name, 'a', encoding='utf-8') as fh:
        fh.write(f'{setting}  \nmse:{mse}, mae:{mae}, rmse:{rmse}, mape:{mape}, mspe:{mspe}\n\n')

    logger.info('%s test | mse %.6f mae %.6f | windows %d', setting, mse, mae, preds.shape[0])
    return {'exp_id': setting, 'stage': stage, 'mse': mse, 'mae': mae, 'rmse': rmse,
            'mape': mape, 'mspe': mspe, 'n_test_windows': int(preds.shape[0])}
