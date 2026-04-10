"""Traffic generator for SFC-constrained services."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class SFCRequest:
    user_a: int
    user_b: int
    bandwidth_gbps: float
    latency_budget_ms: float
    functions: List[str]


class SFCRequestGenerator:
    def __init__(
        self,
        num_users: int,
        catalog: Sequence[str],
        max_length: int,
        rng_seed: int = 13,
    ) -> None:
        self.num_users = num_users
        self.catalog = list(catalog)
        self.max_length = max_length
        self.rng = random.Random(rng_seed)

    def sample(self) -> SFCRequest:
        u_a, u_b = self.rng.sample(range(self.num_users), 2)
        bandwidth = self.rng.uniform(0.1, 2.5)
        latency = self.rng.uniform(20, 120)
        length = self.rng.randint(2, self.max_length)
        functions = self.rng.sample(self.catalog, length)
        return SFCRequest(u_a, u_b, bandwidth, latency, functions)

    def batch(self, size: int) -> List[SFCRequest]:
        return [self.sample() for _ in range(size)]

    @staticmethod
    def to_tensor_features(
        requests: Sequence[SFCRequest],
        catalog: Sequence[str],
        num_users: int | None = None,
    ) -> np.ndarray:
        vocab = {name: idx for idx, name in enumerate(catalog)}
        feats = []
        denom = float(num_users or max(1, len(vocab)))
        for req in requests:
            fn_vec = np.zeros(len(vocab), dtype=np.float32)
            for fn in req.functions:
                fn_vec[vocab.get(fn, 0)] += 1.0
            feats.append(
                [
                    req.bandwidth_gbps,
                    req.latency_budget_ms,
                    (req.user_a + 1) / (denom + 1e-6),
                    (req.user_b + 1) / (denom + 1e-6),
                ]
                + fn_vec.tolist()
            )
        return np.asarray(feats, dtype=np.float32)


__all__ = ["SFCRequest", "SFCRequestGenerator"]
