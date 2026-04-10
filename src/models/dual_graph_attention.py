"""Dual-graph attention policy that couples service and satellite graphs."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.distributions import Categorical

import numpy as np

from src.models.attention_blocks import CrossGraphAttention, DenseGraphAttention


def _to_tensor(batch: Dict[str, torch.Tensor], key: str, device: torch.device) -> torch.Tensor:
    value = batch[key]
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return torch.as_tensor(value, device=device)


class DualGraphAttentionPolicy(nn.Module):
    """Encodes satellite + service graphs and outputs deployment/routing logits."""

    def __init__(self, model_cfg: Dict, env_cfg: Dict) -> None:
        super().__init__()
        hidden = model_cfg["hidden_dim"]
        heads = model_cfg["gat_heads"]
        dropout = model_cfg["dropout"]
        self.max_length = env_cfg["sfc"]["max_length"]
        self.num_sats = env_cfg["num_satellites"]
        self.sat_proj = nn.Sequential(
            nn.Linear(model_cfg["sat_input_dim"], hidden),
            nn.GELU(),
        )
        self.sat_block1 = DenseGraphAttention(hidden, heads, dropout)
        self.sat_block2 = DenseGraphAttention(hidden, heads, dropout)
        self.svc_encoder = nn.Sequential(
            nn.Linear(model_cfg["svc_input_dim"] + len(env_cfg["sfc"]["catalog"]), hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.cross = CrossGraphAttention(hidden, heads, dropout)
        self.stage_embeddings = nn.Parameter(torch.randn(self.max_length, hidden))
        self.route_proj = nn.Linear(hidden, hidden)
        self.value_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        sat_nodes = _to_tensor(batch, "sat_node_features", device=device)
        sat_edges = _to_tensor(batch, "sat_edge_index", device=device)
        svc_nodes = _to_tensor(batch, "svc_node_features", device=device)
        deploy_mask = _to_tensor(batch, "deploy_mask", device=device)
        route_mask = _to_tensor(batch, "route_mask", device=device)
        route_bank = _to_tensor(batch, "route_bank", device=device)
        lengths = _to_tensor(batch, "sfc_lengths", device=device)

        sat_latents = self.sat_proj(sat_nodes)
        sat_latents = self.sat_block1(sat_latents, sat_edges)
        sat_latents = self.sat_block2(sat_latents, sat_edges)
        svc_latents = self.svc_encoder(svc_nodes)
        svc_latents = self.cross(svc_latents, sat_latents)

        deploy_logits = self._deployment_logits(svc_latents, sat_latents, deploy_mask, lengths)
        route_logits = self._route_logits(svc_latents, sat_latents, route_bank, route_mask)
        values = self.value_head(svc_latents).mean(dim=0)
        return {
            "deploy_logits": deploy_logits,
            "route_logits": route_logits,
            "value": values.squeeze(-1),
        }

    def _deployment_logits(
        self,
        svc_latents: torch.Tensor,
        sat_latents: torch.Tensor,
        deploy_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        batch, max_length, num_sats = deploy_mask.shape
        stage_tokens = (
            svc_latents.unsqueeze(1)
            + self.stage_embeddings[: self.max_length].unsqueeze(0)
        )
        logits = torch.einsum("bld,nd->bln", stage_tokens, sat_latents)
        invalid = ~deploy_mask
        logits = logits.masked_fill(invalid, float("-1e9"))
        pad_mask = torch.arange(max_length, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
        logits = logits.masked_fill(pad_mask.unsqueeze(-1), float("-1e9"))
        valid_any = deploy_mask.any(dim=2)
        logits = torch.where(valid_any.unsqueeze(-1), logits, torch.zeros_like(logits))
        return logits

    def _route_logits(
        self,
        svc_latents: torch.Tensor,
        sat_latents: torch.Tensor,
        route_bank: torch.Tensor,
        route_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, k_paths, max_hops = route_bank.shape
        pad_idx = sat_latents.shape[0]
        padded = torch.cat(
            [sat_latents, torch.zeros(1, sat_latents.shape[1], device=sat_latents.device)],
            dim=0,
        )
        clamped = torch.clamp(route_bank, min=0)
        clamped = torch.where(route_bank < 0, torch.full_like(route_bank, pad_idx), clamped)
        gathered = padded[clamped]
        mask = (route_bank >= 0).float().unsqueeze(-1)
        route_emb = (gathered * mask).sum(dim=2) / (mask.sum(dim=2) + 1e-6)
        query = self.route_proj(svc_latents).unsqueeze(1)
        logits = (query * route_emb).sum(dim=-1)
        logits = logits.masked_fill(~route_mask, float("-1e9"))
        valid = route_mask.any(dim=1, keepdim=True)
        logits = torch.where(valid, logits, torch.zeros_like(logits))
        return logits

    def act(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        outputs = self.forward(batch)
        deploy_logits = outputs["deploy_logits"]
        route_logits = outputs["route_logits"]
        batch_size, max_length, num_sats = deploy_logits.shape

        deploy_dist = Categorical(logits=deploy_logits.view(-1, num_sats))
        deploy_actions = deploy_dist.sample().view(batch_size, max_length)
        deploy_logprob = deploy_dist.log_prob(deploy_actions.view(-1)).view(batch_size, max_length)

        route_dist = Categorical(logits=route_logits)
        route_actions = route_dist.sample()
        route_logprob = route_dist.log_prob(route_actions)

        action = {
            "deploy_assignments": deploy_actions.detach().cpu().numpy(),
            "route_choices": route_actions.detach().cpu().numpy(),
        }
        joint_logprob = (deploy_logprob.sum(dim=1) + route_logprob).sum()
        return action, joint_logprob, outputs["value"]

    def evaluate_actions(
        self,
        batch: Dict[str, torch.Tensor],
        actions: Dict[str, np.ndarray | torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = self.forward(batch)
        deploy_logits = outputs["deploy_logits"]
        route_logits = outputs["route_logits"]
        value = outputs["value"]
        deploy_actions = actions["deploy_assignments"]
        route_actions = actions["route_choices"]
        if not isinstance(deploy_actions, torch.Tensor):
            deploy_actions = torch.as_tensor(
                np.array(deploy_actions, copy=True), device=deploy_logits.device
            )
        if not isinstance(route_actions, torch.Tensor):
            route_actions = torch.as_tensor(
                np.array(route_actions, copy=True), device=deploy_logits.device
            )
        batch_size, max_length, num_sats = deploy_logits.shape
        deploy_dist = Categorical(logits=deploy_logits.view(-1, num_sats))
        deploy_logprob = deploy_dist.log_prob(deploy_actions.view(-1)).view(
            batch_size, max_length
        )
        route_dist = Categorical(logits=route_logits)
        route_logprob = route_dist.log_prob(route_actions)
        total_logprob = (deploy_logprob.sum(dim=1) + route_logprob).sum()
        entropy = deploy_dist.entropy().mean() + route_dist.entropy().mean()
        return total_logprob, value, entropy


__all__ = ["DualGraphAttentionPolicy"]
