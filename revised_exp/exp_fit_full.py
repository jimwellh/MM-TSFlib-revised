"""Exp 2 fitFull: f(A) + G(text, A) with f and G trained jointly."""
from torch import optim

from exp.exp_basic import Exp_Basic
from revised_exp.trainer import SplitProvider, fit_with_early_stopping, load_checkpoint, test_and_save
from revised_models_common.text_head import ResidualTextHead
from revised_models_fitFull.model import FitFullModel


class Exp_FitFull(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)
        self.splits = SplitProvider(args, self.device)
        self.extra_records = []

    def _build_model(self):
        backbone = self.model_dict[self.args.model].Model(self.args).float()
        head = ResidualTextHead(self.args.llm_dim, self.args.seq_len, self.args.pred_len, self.args.g_hidden)
        return FitFullModel(backbone, head, self.args.pred_len, self.args.output_attention)

    def build_optimizer(self):
        # One optimizer, two param groups: f keeps the legacy backbone learning rate.
        return optim.Adam([
            {'params': self.model.f.parameters(), 'lr': self.args.learning_rate},
            {'params': self.model.g.parameters(), 'lr': self.args.g_learning_rate},
        ])

    def train(self, setting):
        fit_with_early_stopping(self.model, self.build_optimizer(), self.splits, self.args, self.device, setting)
        return self.model

    def test(self, setting, test=0):
        if test:
            load_checkpoint(self.model, self.args, setting, self.device)
        return test_and_save(self.model, self.splits.get('test'), setting, self.args, self.device)
