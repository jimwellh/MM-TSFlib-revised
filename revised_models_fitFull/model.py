"""fitFull: y = f(A) + G(text, A), with f and G trained jointly."""
import torch.nn as nn

from revised_models_common.backbone import ForecastParts, call_backbone


class FitFullModel(nn.Module):
    """f and G in one module so a single state_dict (and EarlyStopping) covers both."""

    def __init__(self, backbone, head, pred_len, output_attention=False):
        super().__init__()
        self.f = backbone
        self.g = head
        self.pred_len = pred_len
        self.output_attention = output_attention

    def forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, text_emb):
        base = call_backbone(self.f, batch_x, batch_x_mark, dec_inp, batch_y_mark,
                             self.pred_len, self.output_attention)
        text = self.g(text_emb, batch_x)
        return ForecastParts(base=base, text=text, total=base + text)
