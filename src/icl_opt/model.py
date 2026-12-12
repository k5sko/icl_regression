"""4-layer GPT-2 decoder-only Transformer for in-context linear regression.

Matches the small PT of Raventós et al. (2023):
  - 4 layers, d_model=64, 2 heads, MLP width 256 (4x), GELU, pre-LN + final LN
  - Separate Q, K, V, O linear projections so Muon orthogonalizes each operator
    independently (rather than coupling Q/K/V singular subspaces).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from icl_opt.config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.d_model = cfg.d_model
        self.dropout = cfg.dropout

        # Separate 2D weight matrices for clean Muon orthogonalization
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )  # (B, H, T, d_head)

        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.out_proj(merged)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = cfg.d_model * cfg.mlp_ratio
        self.fc1 = nn.Linear(cfg.d_model, hidden, bias=cfg.bias)
        self.fc2 = nn.Linear(hidden, cfg.d_model, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class InContextRegressionGPT2(nn.Module):
    """GPT-2 architecture for in-context linear regression."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.input_dim, cfg.d_model, bias=cfg.bias)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, 1, bias=cfg.bias)

        self._init_weights()

    def _init_weights(self) -> None:
        # Standard GPT-2 initialization (with residual projection scaling)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = 0.02
                if name.endswith("out_proj") or name.endswith("fc2"):
                    if name != "out_proj":  # block residual projections only
                        std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def hidden_matrix_parameters(self) -> list[tuple[str, nn.Parameter]]:
        """Return (name, param) pairs for 2D hidden weight matrices (Muon targets)."""
        targets: list[tuple[str, nn.Parameter]] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("blocks.") and param.ndim == 2:
                targets.append((name, param))
        return targets

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Predict y_1..y_K from interleaved tokens (B, 2K, D+1).

        Returns:
            preds: (B, K) scalar predictions read out at even positions 0, 2, ..., 2K-2.
        """
        seq_len = tokens.shape[1]
        pos = torch.arange(seq_len, device=tokens.device)
        h = self.in_proj(tokens) + self.pos_emb(pos)
        for block in self.blocks:
            h = block(h)
        h = self.ln_f(h)
        # Read out predictions at x_k positions (0, 2, ..., 2K-2)
        preds = self.out_proj(h[:, 0::2, :]).squeeze(-1)
        return preds

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        muon_params = sum(p.numel() for _, p in self.hidden_matrix_parameters())
        return {
            "total": total,
            "hidden_2d": muon_params,
            "other": total - muon_params,
        }
