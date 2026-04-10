from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytorch_lightning as pl
import ray
import torch
from hydra import main as hydra_main
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.models.dual_graph_attention import DualGraphAttentionPolicy
from src.rl.ppo_agent import PPOAgent, RolloutBuffer, RolloutWorker


def to_plain(cfg: DictConfig) -> Dict:
    return OmegaConf.to_container(cfg, resolve=True)


LOGGER_NAME = "dual_gat_trainer"


def setup_file_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.propagate = Falselighting
    return logger


class MultiObjectiveController:
    def __init__(self, cfg: Dict[str, float]) -> None:
        self.sat_weight = cfg["satisfaction_weight"]
        self.load_weight = cfg["load_balance_weight"]
        self.tau = cfg["adaptive_tau"]

    def update(self, metrics: List[Dict[str, float]]) -> Dict[str, float]:
        if not metrics:
            return {"satisfaction": self.sat_weight, "load_balance": self.load_weight}
        sat = np.mean([m["satisfaction"] for m in metrics])
        load = np.mean([m["load_balance"] for m in metrics])
        target = np.clip(0.5 + (sat - load), 0.2, 0.8)
        self.sat_weight = self.tau * self.sat_weight + (1 - self.tau) * target
        self.load_weight = 1.0 - self.sat_weight
        return {"satisfaction": float(self.sat_weight), "load_balance": float(self.load_weight)}


class LightningPPO(pl.LightningModule):
    def __init__(self, cfg: DictConfig, event_logger: Optional[logging.Logger] = None) -> None:
        super().__init__()
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))
        self.cfg = cfg
        self.automatic_optimization = False
        env_cfg = to_plain(cfg.env)
        model_cfg = to_plain(cfg.model)
        env_cfg["sfc"]["catalog"] = list(cfg.env.sfc.catalog)
        constellation_cfg = to_plain(cfg.constellation)
        constellation_cfg["catalog"] = list(cfg.env.sfc.catalog)
        self.policy = DualGraphAttentionPolicy(model_cfg, env_cfg)
        self.agent = PPOAgent(self.policy, to_plain(cfg.ppo))
        self.buffer = RolloutBuffer()
        self.mo_controller = MultiObjectiveController(to_plain(cfg.multi_objective))
        self.mo_weights = {
            "satisfaction": cfg.multi_objective.satisfaction_weight,
            "load_balance": cfg.multi_objective.load_balance_weight,
        }
        self.env_cfg = env_cfg
        self.model_cfg = model_cfg
        self.constellation_cfg = constellation_cfg
        self.workers = []
        self.event_logger = event_logger or logging.getLogger(LOGGER_NAME)

    def setup(self, stage: str | None = None) -> None:
        if self.workers:
            return
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, include_dashboard=False)
        worker_cfgs = []
        for w_idx in range(self.cfg.ray.num_workers):
            worker_seed = int(self.cfg.experiment.seed + w_idx * 13)
            worker_cfgs.append(
                RolloutWorker.options(
                    num_cpus=self.cfg.ray.num_cpus_per_worker,
                    num_gpus=self.cfg.ray.num_gpus_per_worker,
                ).remote(
                    self.env_cfg,
                    self.constellation_cfg,
                    self.model_cfg,
                    self.mo_weights,
                    worker_seed,
                )
            )
        self.workers = worker_cfgs

    def train_dataloader(self):
        dataset = torch.utils.data.TensorDataset(torch.zeros(1))
        num_workers = max(1, int(getattr(self.cfg.ray, "num_workers", 1)))
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=4,
            num_workers=num_workers,
            persistent_workers=True
        )

    def gather_rollouts(self) -> List[Dict[str, float]]:
        weights = {k: v.detach().cpu() for k, v in self.policy.state_dict().items()}
        ray.get([worker.set_weights.remote(weights) for worker in self.workers])
        futures = [worker.collect.remote(self.cfg.ray.rollout_steps) for worker in self.workers]
        results = ray.get(futures)
        metrics_all: List[Dict[str, float]] = []
        for transitions, metrics in results:
            self.buffer.extend(transitions)
            for info in metrics:
                allocs = info.get("allocations", [])
                for alloc in allocs:
                    message = (
                        "[allocation] request_id="
                        f"{alloc.get('request_id')} "
                        f"functions={alloc.get('functions')} "
                        f"satellites={alloc.get('satellites')} "
                        f"route={alloc.get('route')}"
                    )
                    if self.event_logger:
                        self.event_logger.info(message)
                    else:
                        print(message)
            metrics_all.extend(metrics)
        new_weights = self.mo_controller.update(metrics_all)
        self.mo_weights = new_weights
        ray.get([worker.set_objective_weights.remote(new_weights) for worker in self.workers])
        if self.event_logger:
            self.event_logger.info(
                "[multi_objective] weights=%s", {k: round(v, 4) for k, v in new_weights.items()}
            )
        return metrics_all

    def training_step(self, _batch: Any, _batch_idx: int) -> torch.Tensor:
        metrics = self.gather_rollouts()
        losses = self.agent.update(self.buffer, self.device)
        self.buffer.clear()
        self.log("train/policy_loss", losses.get("policy_loss", 0.0), prog_bar=True)
        self.log("train/value_loss", losses.get("value_loss", 0.0), prog_bar=True)
        if metrics:
            self.log("train/satisfaction", float(np.mean([m["satisfaction"] for m in metrics])))
            self.log("train/load_balance", float(np.mean([m["load_balance"] for m in metrics])))
        if self.event_logger:
            policy_loss = float(losses.get("policy_loss", 0.0) or 0.0)
            value_loss = float(losses.get("value_loss", 0.0) or 0.0)
            self.event_logger.info(
                "[loss] policy_loss=%.6f value_loss=%.6f buffer_size=%d",
                policy_loss,
                value_loss,
                len(self.buffer.data),
            )
            if metrics:
                avg_sat = float(np.mean([m["satisfaction"] for m in metrics]))
                avg_load = float(np.mean([m["load_balance"] for m in metrics]))
                self.event_logger.info(
                    "[metrics] satisfaction=%.4f load_balance=%.4f samples=%d",
                    avg_sat,
                    avg_load,
                    len(metrics),
                )
        loss = torch.tensor(losses.get("policy_loss", 0.0), dtype=torch.float32, device=self.device)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.ppo.learning_rate)
        self.agent.optimizer = optimizer
        return [optimizer]


@hydra_main(config_path="../configs", config_name="config", version_base="1.3")
def run(cfg: DictConfig) -> None:
    seed_everything(cfg.experiment.seed, workers=True)
    log_file = Path(cfg.experiment.log_file)
    logger = setup_file_logger(log_file)
    logger.info("Starting training with config overrides: %s", OmegaConf.to_container(cfg, resolve=True))
    model = LightningPPO(cfg, event_logger=logger)
    trainer = pl.Trainer(
        max_epochs=cfg.experiment.max_steps,
        log_every_n_steps=cfg.experiment.log_every_n_steps,
        enable_checkpointing=False,
        enable_model_summary=False,
        limit_train_batches=100,
    )
    try:
        trainer.fit(model)
    finally:
        if ray.is_initialized():
            ray.shutdown()


if __name__ == "__main__":
    run()
