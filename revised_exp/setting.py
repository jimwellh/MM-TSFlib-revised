"""Run identifiers (setting / exp_id) that encode every knob distinguishing variants.

The upstream setting string omitted w, seed, LLM and text_len, so two Exp 1
variants shared one checkpoint directory: parallel runs and --is_training 0
re-evaluation could load another variant's weights. The new string keeps the
fields that differ between variants readable and folds the rest into a short
hash so paths stay well under Windows' MAX_PATH.
"""
import hashlib
import os

MAX_SETTING_LEN = 200

# Fields that change the trained model but rarely vary between our runs.
_HASHED_FIELDS = (
    'data_path', 'target', 'freq', 'embed', 'd_model', 'n_heads', 'e_layers', 'd_layers',
    'd_ff', 'expand', 'd_conv', 'factor', 'distil', 'dropout', 'moving_avg', 'des',
    'batch_size', 'learning_rate', 'learning_rate2', 'train_epochs', 'patience',
    'pool_type', 'use_fullmodel', 'use_closedllm', 'llm_layers', 'g_learning_rate', 'g_hidden',
)


def config_hash(args):
    payload = '|'.join(f'{name}={getattr(args, name, None)!r}' for name in _HASHED_FIELDS)
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()[:8]


def _format_weight(args):
    # Revised fusion has no w; 'NA' keeps the field position stable for parsing.
    if args.fusion_mode != 'legacy':
        return 'NA'
    return f'{args.prompt_weight:g}'


def build_setting(args, itr_idx):
    domain = os.path.basename(os.path.normpath(args.root_path))
    setting = '_'.join([
        args.task_name,
        args.model_id,
        args.model,
        domain,
        f'sl{args.seq_len}', f'll{args.label_len}', f'pl{args.pred_len}',
        args.fusion_mode,
        args.ablation_mode,
        f'w{_format_weight(args)}',
        f'sd{args.seed}',
        args.llm_model,
        f'tl{args.text_len}',
        config_hash(args),
        str(itr_idx),
    ])
    if len(setting) > MAX_SETTING_LEN:
        raise ValueError(
            f'setting is {len(setting)} chars (> {MAX_SETTING_LEN}); shorten --model_id: {setting}')
    return setting


def stage_setting(base_setting, stage):
    """fitResidual saves stage 1 (f alone) and stage 2 (frozen f + G) separately."""
    if stage not in (1, 2):
        raise ValueError(f'stage must be 1 or 2, got {stage}')
    return f'{base_setting}_s{stage}'
