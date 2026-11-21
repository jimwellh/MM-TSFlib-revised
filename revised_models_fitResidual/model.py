"""fitResidual: stage 1 fits f alone; stage 2 freezes f and fits G to y - f(A)."""
import torch
import torch.nn as nn

from revised_models_common.backbone import ForecastParts, call_backbone


class FitResidualModel(nn.Module):
    """f and G in one module; stage 2 checkpoints therefore contain the frozen f too."""

    def __init__(self, backbone, head, pred_len, output_attention=False):
        super().__init__()
        self.f = backbone
        self.g = head
        self.pred_len = pred_len
        self.output_attention = output_attention
        self.stage = 1
        self._backbone_frozen = False

    def enter_stage2(self):
        for param in self.f.parameters():
            param.requires_grad = False
        self._backbone_frozen = True
        self.stage = 2
        self.f.eval()

    def train(self, mode=True):
        super().train(mode)
        if self._backbone_frozen:
            # model.train() would re-enable f's dropout and make the residual target noisy.
            self.f.eval()
        return self

    def forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark, text_emb):
        if self.stage == 1:
            base = call_backbone(self.f, batch_x, batch_x_mark, dec_inp, batch_y_mark,
                                 self.pred_len, self.output_attention)
            return ForecastParts(base=base, text=torch.zeros_like(base), total=base)
        with torch.no_grad():
            base = call_backbone(self.f, batch_x, batch_x_mark, dec_inp, batch_y_mark,
                                 self.pred_len, self.output_attention)
        text = self.g(text_emb, batch_x)
        return ForecastParts(base=base, text=text, total=base + text)
