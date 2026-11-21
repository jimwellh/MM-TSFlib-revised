"""G(text, A): the text-conditioned correction added to the backbone forecast."""
import torch
import torch.nn as nn


class ResidualTextHead(nn.Module):
    """Maps concat(text feature, lookback A) to a [batch, pred_len, 1] correction.

    The output lives in the same StandardScaler space as f(A) because it is added
    to f(A) and trained against the same scaled targets; it never sees B.
    """

    def __init__(self, llm_dim, seq_len, pred_len, hidden, dropout=0.3):
        super().__init__()
        self.llm_dim = llm_dim
        self.seq_len = seq_len
        self.pred_len = pred_len
        text_dim = llm_dim // 8  # same bottleneck as the legacy text MLP
        self.text_proj = nn.Sequential(
            # Mean-pooled BERT input embeddings are ~0.05 in scale while A is z-scored;
            # LayerNorm puts both inputs of the fusion layer on a comparable scale.
            nn.LayerNorm(llm_dim),
            nn.Linear(llm_dim, text_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Linear(text_dim + seq_len, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, pred_len),
        )
        # Zero-init the output so training starts from y = f(A): fitFull begins at the
        # unimodal forecast and fitResidual stage 2 begins at the stage-1 forecast.
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, text_emb, x_enc):
        batch = x_enc.shape[0]
        if text_emb.shape != (batch, self.llm_dim):
            raise ValueError(f'text_emb must be [{batch}, {self.llm_dim}], got {tuple(text_emb.shape)}')
        if x_enc.shape[1:] != (self.seq_len, 1):
            raise ValueError(f'x_enc must be [batch, {self.seq_len}, 1], got {tuple(x_enc.shape)}')
        features = torch.cat([self.text_proj(text_emb), x_enc[..., 0]], dim=-1)
        return self.fuse(features).unsqueeze(-1)
