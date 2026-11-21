"""Experiment-mode vocabulary shared by run.py, the revised exps, and the summarizer.

Every run is identified by (fusion_mode, ablation_mode[, stage]); keeping the
vocabulary in one place prevents the logger, the setting string, and the
summary tables from drifting apart.
"""
import logging

logger = logging.getLogger(__name__)

FUSION_MODES = ('legacy', 'fit_residual', 'fit_full')

# Legacy fusion: y = (1 - w) f(A) + w (norm_H(G(text)) + B)
# full_null is full with every text replaced by '': it measures the text content's
# contribution in the paper's own configuration, where B is present.
LEGACY_ABLATION_MODES = ('full', 'unimodal', 'prior_only', 'text_only', 'text_null', 'full_null')

# Revised fusion: y = f(A) + G(text, A); zero_text replaces the text embedding with zeros.
REVISED_ABLATION_MODES = ('full', 'zero_text')

ALL_ABLATION_MODES = tuple(dict.fromkeys(LEGACY_ABLATION_MODES + REVISED_ABLATION_MODES))


def validate_mode_args(args):
    """Reject flag combinations that would silently run a different experiment."""
    if args.fusion_mode not in FUSION_MODES:
        raise ValueError(f'--fusion_mode must be one of {FUSION_MODES}, got {args.fusion_mode!r}')
    if args.fusion_mode == 'legacy':
        allowed = LEGACY_ABLATION_MODES
    else:
        allowed = REVISED_ABLATION_MODES
        if args.task_name != 'long_term_forecast':
            raise ValueError(f'--fusion_mode {args.fusion_mode} only supports task_name=long_term_forecast')
        if args.use_amp:
            # The legacy AMP branch only steps the backbone optimizer; the revised
            # exps do not replicate that path, so refuse instead of training half a model.
            raise ValueError('--use_amp is not supported for revised fusion modes')
        if args.use_multi_gpu:
            raise ValueError('--use_multi_gpu is not supported for revised fusion modes')
    if args.ablation_mode not in allowed:
        raise ValueError(
            f'--ablation_mode {args.ablation_mode!r} is invalid for --fusion_mode {args.fusion_mode}; '
            f'allowed: {allowed}')


def resolve_legacy_weight(args):
    """Return the prompt weight a legacy run actually uses.

    unimodal is defined as w = 0 so that (1 - w) f + w P == f exactly; forcing it
    here keeps the logged w consistent with what the model saw.
    """
    if args.fusion_mode == 'legacy' and args.ablation_mode == 'unimodal':
        if args.prompt_weight != 0:
            logger.info('ablation_mode=unimodal: overriding --prompt_weight %s -> 0', args.prompt_weight)
        return 0.0
    return args.prompt_weight


def mode_name(fusion_mode, ablation_mode, stage=None):
    """Human-readable mode label used in the results log and summary tables."""
    if fusion_mode == 'legacy':
        return f'legacy_{ablation_mode}'
    if stage == 1:
        # Stage 1 of fitResidual trains f alone, so the ablation flag does not apply.
        return f'{fusion_mode}_stage1'
    suffix = '' if ablation_mode == 'full' else f'_{ablation_mode}'
    return f'{fusion_mode}{suffix}'
