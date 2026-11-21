"""Exp 2 fitResidual: stage 1 fits f(A); stage 2 freezes f and fits G(text, A) to the residual."""
import logging

from torch import optim

from exp.exp_basic import Exp_Basic
from revised_exp.setting import stage_setting
from revised_exp.trainer import SplitProvider, fit_with_early_stopping, load_checkpoint, test_and_save
from revised_models_common.text_head import ResidualTextHead
from revised_models_fitResidual.model import FitResidualModel

logger = logging.getLogger(__name__)


class Exp_FitResidual(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)
        self.splits = SplitProvider(args, self.device)
        # Stage-1 test metrics: f trained alone by the revised loop, a unimodal cross-check.
        self.extra_records = []

    def _build_model(self):
        backbone = self.model_dict[self.args.model].Model(self.args).float()
        head = ResidualTextHead(self.args.llm_dim, self.args.seq_len, self.args.pred_len, self.args.g_hidden)
        return FitResidualModel(backbone, head, self.args.pred_len, self.args.output_attention)

    def build_stage1_optimizer(self):
        return optim.Adam(self.model.f.parameters(), lr=self.args.learning_rate)

    def build_stage2_optimizer(self):
        params = list(self.model.g.parameters())
        backbone_ids = {id(p) for p in self.model.f.parameters()}
        if any(id(p) in backbone_ids for p in params):
            raise RuntimeError('Stage-2 optimizer must not hold backbone parameters')
        return optim.Adam(params, lr=self.args.g_learning_rate)

    def train(self, setting):
        stage1 = stage_setting(setting, 1)
        fit_with_early_stopping(self.model, self.build_stage1_optimizer(), self.splits, self.args,
                                self.device, stage1)
        # The best stage-1 f is now loaded; record it before freezing.
        self.extra_records = [test_and_save(self.model, self.splits.get('test'), stage1, self.args,
                                            self.device, stage=1)]

        self.model.enter_stage2()
        logger.info('%s: backbone frozen; training G on the residual', setting)
        fit_with_early_stopping(self.model, self.build_stage2_optimizer(), self.splits, self.args,
                                self.device, stage_setting(setting, 2), validate_initial=True)
        return self.model

    def test(self, setting, test=0):
        stage2 = stage_setting(setting, 2)
        if self.model.stage != 2:
            self.model.enter_stage2()
        if test:
            load_checkpoint(self.model, self.args, stage2, self.device)
        return test_and_save(self.model, self.splits.get('test'), stage2, self.args, self.device, stage=2)
