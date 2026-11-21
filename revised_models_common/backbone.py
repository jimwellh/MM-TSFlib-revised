"""Backbone invocation shared by the revised models, mirroring the legacy exp loop."""
from typing import NamedTuple

import torch


class ForecastParts(NamedTuple):
    base: torch.Tensor   # f(A), [batch, pred_len, 1]
    text: torch.Tensor   # G(text, A), zeros when G is not used
    total: torch.Tensor  # prediction scored against the target


def build_decoder_input(batch_y, label_len, pred_len):
    # Known history (label_len steps before the origin) followed by zeros for the
    # horizon: the backbone never sees target values after the forecast origin.
    zeros = torch.zeros_like(batch_y[:, -pred_len:, :])
    return torch.cat([batch_y[:, :label_len, :], zeros], dim=1)


def call_backbone(backbone, batch_x, batch_x_mark, dec_inp, batch_y_mark, pred_len, output_attention):
    outputs = backbone(batch_x, batch_x_mark, dec_inp, batch_y_mark)
    if output_attention:
        outputs = outputs[0]
    # run.py forces features='S', so the single channel is the target (f_dim = 0).
    outputs = outputs[:, -pred_len:, :]
    expected = (batch_x.shape[0], pred_len, 1)
    if tuple(outputs.shape) != expected:
        raise ValueError(f'backbone output must be {expected}, got {tuple(outputs.shape)}')
    return outputs
