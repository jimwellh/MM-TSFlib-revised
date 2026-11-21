"""Frozen text features for the revised G(text, A), precomputed once per dataset row.

Matches the legacy text input (frozen BERT input embeddings, same prompt
template, same row s_end) but pools with the attention mask. Legacy averages
over [PAD] positions too, which makes a sample's embedding depend on the longest
text in its batch; masked pooling makes the feature a pure function of the row,
which is also what makes caching valid.
"""
import logging

import numpy as np
import torch
from transformers import BertConfig, BertModel, BertTokenizer

logger = logging.getLogger(__name__)

_BERT_NAME = 'google-bert/bert-base-uncased'
_BERT_MAX_POSITIONS = 512


def render_prompt(text_info):
    # Identical f-string to the legacy exp; text_info is a (1,) object array, so the
    # rendered prompt contains "['...']" exactly as legacy feeds it to the tokenizer.
    return f"<|start_prompt|Make predictions about the future based on the following information: {text_info}<|<end_prompt>|>"


def _load_pretrained(cls, **kwargs):
    # Same local-first fallback as the legacy loader, so offline runs use the HF cache.
    try:
        return cls.from_pretrained(_BERT_NAME, local_files_only=True, **kwargs)
    except EnvironmentError:
        logger.info('%s not in local HF cache; downloading from huggingface.co', _BERT_NAME)
        return cls.from_pretrained(_BERT_NAME, local_files_only=False, **kwargs)


class FrozenTextEncoder:
    """Deterministic prompt -> [llm_dim] encoder; holds no trainable state."""

    def __init__(self, llm_model, use_fullmodel, llm_layers, device, batch_size=64):
        if llm_model != 'BERT':
            raise NotImplementedError(f'Revised text encoder supports only BERT, got {llm_model!r}')
        config = BertConfig.from_pretrained(_BERT_NAME)
        config.num_hidden_layers = llm_layers
        self.model = _load_pretrained(BertModel, config=config).to(device).eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.tokenizer = _load_pretrained(BertTokenizer)
        self.use_fullmodel = bool(use_fullmodel)
        # Input embeddings carry no position limit; a full forward pass is capped by BERT's positions.
        self.max_length = _BERT_MAX_POSITIONS if self.use_fullmodel else 1024
        self.device = device
        self.batch_size = batch_size
        self.dim = config.hidden_size

    @torch.no_grad()
    def encode(self, prompts):
        """Return float32 features [len(prompts), dim] on self.device; duplicates are encoded once."""
        unique = list(dict.fromkeys(prompts))
        position = {p: i for i, p in enumerate(unique)}
        chunks = []
        for start in range(0, len(unique), self.batch_size):
            tokens = self.tokenizer(unique[start:start + self.batch_size], return_tensors='pt', padding=True,
                                    truncation=True, max_length=self.max_length)
            input_ids = tokens.input_ids.to(self.device)
            mask = tokens.attention_mask.to(self.device)
            emb = self.model.get_input_embeddings()(input_ids)
            if self.use_fullmodel:
                emb = self.model(inputs_embeds=emb, attention_mask=mask).last_hidden_state
            weights = mask.unsqueeze(-1).to(emb.dtype)
            chunks.append((emb * weights).sum(dim=1) / weights.sum(dim=1))
        features = torch.cat(chunks, dim=0)
        order = torch.as_tensor([position[p] for p in prompts], device=self.device)
        return features.index_select(0, order).float()


class TextFeatureCache:
    """Per-split lookup from dataset index to the text feature of row s_end."""

    def __init__(self, dataset, encoder):
        self._dataset = dataset
        self.seq_len = dataset.seq_len
        self.tot_len = dataset.tot_len
        self.features = encoder.encode([render_prompt(row) for row in dataset.text])
        self._verified = False

    def rows(self, indices):
        indices = indices.numpy() if isinstance(indices, torch.Tensor) else np.asarray(indices)
        # Same row mapping as Dataset_Custom.get_text: s_end = s_begin + seq_len.
        return indices % self.tot_len + self.seq_len

    def lookup(self, indices):
        rows = self.rows(indices)
        if not self._verified:
            # Compare as strings: NaN text cells would never compare equal as floats.
            expected = self._dataset.get_text(indices).astype(str)
            actual = self._dataset.text[rows].astype(str)
            if expected.shape != actual.shape or not np.array_equal(expected, actual):
                raise RuntimeError('TextFeatureCache row mapping disagrees with Dataset_Custom.get_text')
            self._verified = True
        return self.features.index_select(0, torch.as_tensor(rows, device=self.features.device))
