"""PPO agent, rollout buffer, and Ray worker utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn

import ray

from src.models.dual_graph_attention import DualGraphAttentionPolicy
from src.systems.satellite_env import EnvConfig, SatelliteEnv
from src.data.starlink_constellation import StarlinkConstellation


def numpy_to_torch(obs: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    for key, value in obs.items():
        if isinstance(value, np.ndarray):
            value = np.array(value, copy=True)
            if value.dtype == bool:
                tensors[key] = torch.from_numpy(value).to(device)
            elif np.issubdtype(value.dtype, np.integer):
                tensors[key] = torch.from_numpy(value.astype(np.int64)).to(device)
            else:
                tensors[key] = torch.from_numpy(value.astype(np.float32)).to(device)
        else:
            tensors[key] = torch.tensor(value, device=device)
    return tensors


@dataclass
class Transition:
    obs: Dict[str, np.ndarray]
    action: Dict[str, np.ndarray]
    logprob: float
    value: float
    reward: float
    done: bool


class RolloutBuffer:
    def __init__(self) -> None:
        self.data: List[Transition] = []

    def extend(self, transitions: List[Transition]) -> None:
        self.data.extend(transitions)

    def clear(self) -> None:
        self.data.clear()

    def to_tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        rewards = torch.tensor([t.reward for t in self.data], dtype=torch.float32, device=device)
        values = torch.tensor([t.value for t in self.data], dtype=torch.float32, device=device)
        logprobs = torch.tensor([t.logprob for t in self.data], dtype=torch.float32, device=device)
        dones = torch.tensor([t.done for t in self.data], dtype=torch.float32, device=device)
        return {
            "rewards": rewards,
            "values": values,
            "logprobs": logprobs,
            "dones": dones,
            "obs": [t.obs for t in self.data],
            "actions": [t.action for t in self.data],
        }

    def __len__(self) -> int:
        return len(self.data)


@ray.remote
class RolloutWorker:
    def __init__(
        self,
        env_cfg: Dict,
        constellation_cfg: Dict,
        model_cfg: Dict,
        multi_obj: Dict[str, float],
        seed: int,
    ) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.constellation = StarlinkConstellation(
            tle_path=constellation_cfg["tle_path"],
            max_satellites=env_cfg["num_satellites"],
            min_elevation_deg=constellation_cfg["min_elevation_deg"],
            max_neighbors=constellation_cfg["max_neighbors"],
        )
        env_config = EnvConfig(**env_cfg)
        self.env = SatelliteEnv(env_config, self.constellation, constellation_cfg.get("catalog", env_cfg["sfc"]["catalog"]))
        self.policy = DualGraphAttentionPolicy(model_cfg, {**env_cfg, **{"sfc": env_cfg["sfc"]}})
        self.device = torch.device("cpu")
        self.obs = self.env.reset()
        self.multi_obj = multi_obj

    def set_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        self.policy.load_state_dict(weights)
        self.policy.eval()

    def set_objective_weights(self, weights: Dict[str, float]) -> None:
        self.multi_obj = weights

    def collect(self, steps: int) -> Tuple[List[Transition], List[Dict[str, float]]]:
        transitions: List[Transition] = []
        metrics: List[Dict[str, float]] = []
        for _ in range(steps):
            tensor_obs = numpy_to_torch(self.obs, self.device)
            with torch.no_grad():
                action, logprob, value = self.policy.act(tensor_obs)
            env_action = {
                **action,
                "weights": self.multi_obj,
            }
            next_obs, reward, done, info = self.env.step(env_action)
            transitions.append(
                Transition(
                    obs=self.obs,
                    action=env_action,
                    logprob=float(logprob.detach().cpu().item()),
                    value=float(value.detach().cpu().item()),
                    reward=float(reward),
                    done=done,
                )
            )
            metrics.append(info)
            self.obs = next_obs if not done else self.env.reset()
        return transitions, metrics


class PPOAgent(nn.Module):
    def __init__(self, policy: DualGraphAttentionPolicy, cfg: Dict) -> None:
        super().__init__()
        self.policy = policy
        self.cfg = cfg
        self.optimizer: torch.optim.Optimizer | None = None

    def compute_advantages(
        self, rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gamma = self.cfg["gamma"]
        gae_lambda = self.cfg["gae_lambda"]
        advantages = torch.zeros_like(rewards)
        last_adv = 0.0
        last_value = 0.0
        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + gamma * last_value * mask - values[t]
            last_adv = delta + gamma * gae_lambda * mask * last_adv
            advantages[t] = last_adv
            last_value = values[t]
        returns = advantages + values
        return advantages, returns

    def update(self, buffer: RolloutBuffer, device: torch.device) -> Dict[str, float]:
        tensors = buffer.to_tensors(device)
        advantages, returns = self.compute_advantages(
            tensors["rewards"], tensors["values"], tensors["dones"]
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        losses = {}
        clip_coef = self.cfg["clip_coef"]
        entropy_coef = self.cfg["entropy_coef"]
        value_coef = self.cfg["value_coef"]
        minibatch = max(1, self.cfg["minibatch_size"])
        num_steps = len(buffer)
        clip_coef = self.cfg["clip_coef"]
        order = torch.randperm(num_steps)
        accum_policy = torch.tensor(0.0, device=device)
        accum_value = torch.tensor(0.0, device=device)
        accum_entropy = torch.tensor(0.0, device=device)
        count = 0
        for idx_tensor in order:
            idx = int(idx_tensor)
            obs = numpy_to_torch(tensors["obs"][idx], device)
            action = tensors["actions"][idx]
            new_logprob, value_pred, entropy = self.policy.evaluate_actions(obs, action)
            ratio = torch.exp(new_logprob - tensors["logprobs"][idx])
            adv = advantages[idx]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * adv
            policy_loss = -torch.min(surr1, surr2)
            value_loss = 0.5 * (returns[idx] - value_pred) ** 2
            accum_policy += policy_loss
            accum_value += value_loss
            accum_entropy += entropy
            count += 1
            if count % minibatch == 0 or count == num_steps:
                loss = (
                    accum_policy / count
                    + value_coef * accum_value / count
                    - entropy_coef * (accum_entropy / count)
                )
                if self.optimizer is None:
                    raise RuntimeError("Optimizer has not been initialised")
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                self.optimizer.step()
                losses = {
                    "policy_loss": float((accum_policy / count).detach().cpu().item()),
                    "value_loss": float((accum_value / count).detach().cpu().item()),
                }
                accum_policy = torch.tensor(0.0, device=device)
                accum_value = torch.tensor(0.0, device=device)
                accum_entropy = torch.tensor(0.0, device=device)
                count = 0
        return losses


__all__ = ["PPOAgent", "RolloutWorker", "RolloutBuffer"]
