"""Exp 1 ablations applied to the unmodified legacy code by swapping two quantities.

Legacy fusion (exp/exp_long_term_forecasting.py, train/vali/test):
    prompt_y = norm(prompt_emb) + prior_y
    outputs  = (1 - w) * outputs + w * prompt_y

The module-level `norm` is only called at those three fusion sites, and
`Dataset_Custom.get_prior_y` / `get_text` are only called by that exp class. All
three are looked up at call time, so replacing them before the Exp is built
changes exactly the text term or B in training, validation and test, while the
legacy files stay byte-identical to upstream.

    prior_only  norm -> zeros                 (1-w) f + w B
    text_only   get_prior_y -> zeros          (1-w) f + w norm_H(G(text))
    text_null   text_only + get_text -> ''    (1-w) f + w norm_H(G(''))
    full_null   get_text -> ''                (1-w) f + w (norm_H(G('')) + B)
    unimodal    no patch (run.py forces w=0)  f
"""
import logging

import numpy as np
import torch

import exp.exp_long_term_forecasting as legacy_exp
from data_provider.data_loader import Dataset_Custom
from revised_exp.modes import LEGACY_ABLATION_MODES

logger = logging.getLogger(__name__)

_ORIGINALS = {
    'norm': legacy_exp.norm,
    'get_prior_y': Dataset_Custom.get_prior_y,
    'get_text': Dataset_Custom.get_text,
}


def _zero_text_term(input_emb):
    # zeros_like carries no graph, so the text MLP receives no gradient and Adam skips it.
    return torch.zeros_like(input_emb)


def _zero_prior(self, indices):
    return np.zeros_like(_ORIGINALS['get_prior_y'](self, indices))


def _null_text(self, indices):
    # Keep the (batch, 1) object layout so the legacy f-string renders "['']",
    # matching the "['<text>']" form of real text in everything but content.
    texts = _ORIGINALS['get_text'](self, indices)
    return np.full(texts.shape, '', dtype=object)


def restore():
    legacy_exp.norm = _ORIGINALS['norm']
    Dataset_Custom.get_prior_y = _ORIGINALS['get_prior_y']
    Dataset_Custom.get_text = _ORIGINALS['get_text']


def apply_legacy_ablation(mode):
    """Install the patches for `mode`; must run before Exp_Long_Term_Forecast is built.

    Returns the names of the replaced callables, for the run log.
    """
    if mode not in LEGACY_ABLATION_MODES:
        raise ValueError(f'Unknown legacy ablation mode {mode!r}; expected one of {LEGACY_ABLATION_MODES}')
    restore()
    patched = []
    if mode == 'prior_only':
        legacy_exp.norm = _zero_text_term
        patched.append('exp_long_term_forecasting.norm -> zeros')
    if mode in ('text_only', 'text_null'):
        Dataset_Custom.get_prior_y = _zero_prior
        patched.append('Dataset_Custom.get_prior_y -> zeros')
    if mode in ('text_null', 'full_null'):
        Dataset_Custom.get_text = _null_text
        patched.append("Dataset_Custom.get_text -> ''")
    # unimodal needs no patch: run.py forces w = 0, and (1 - 0) f + 0 P == f.
    logger.info('Legacy ablation %s: %s', mode, ', '.join(patched) if patched else 'no patches')
    return patched
