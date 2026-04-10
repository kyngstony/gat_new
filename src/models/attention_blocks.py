"""Attention blocks shared by the dual-graph policy."""
from __future__ import annotations

import torch
from torch import nn


def _edge_mask(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    mask = torch.full(
        (num_nodes, num_nodes), float("-inf"), device=edge_index.device, dtype=torch.float32
    )
    mask[edge_index[:, 0], edge_index[:, 1]] = 0.0
    mask.fill_diagonal_(0.0)
    return mask


class DenseGraphAttention(nn.Module):
    """Graph attention implemented via dense MultiheadAttention."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            attn_mask = None
        else:
            attn_mask = _edge_mask(edge_index, x.shape[0])
        out, _ = self.attn(x.unsqueeze(0), x.unsqueeze(0), x.unsqueeze(0), attn_mask=attn_mask)
        out = self.norm(out.squeeze(0) + x)
        out = self.norm(self.ff(out) + out)
        return out


class CrossGraphAttention(nn.Module):
    """Cross attention between service graph tokens and satellite tokens."""

    def __init__(self, embed_dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(queries)
        kv = self.norm_kv(keys)
        attended, _ = self.attn(q, kv, kv)
        return self.norm_q(attended + q)


__all__ = ["DenseGraphAttention", "CrossGraphAttention"]
