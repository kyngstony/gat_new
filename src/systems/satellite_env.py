"""Satellite environment with SFC/resource constraints for PPO training."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np

from src.data.sfc_request_generator import SFCRequest, SFCRequestGenerator
from src.data.starlink_constellation import (
    GroundSite,
    StarlinkConstellation,
    default_timestamp,
    elevation_angle,
)

SPEED_OF_LIGHT_KM_PER_MS = 0.299792458


@dataclass
class EnvConfig:
    num_satellites: int
    num_ground_stations: int
    num_users: int
    request_batch: int
    visibility_horizon_s: int
    resource_model: Dict[str, float]
    sfc: Dict[str, object]
    routing: Dict[str, int]


class SatelliteEnv:
    """Simulates function-placement + routing on a dynamic constellation."""

    def __init__(
        self,
        env_cfg: EnvConfig,
        constellation: StarlinkConstellation,
        catalog: List[str],
    ) -> None:
        self.cfg = env_cfg
        self.constellation = constellation
        self.catalog = catalog
        self.timestamp = default_timestamp()
        horizon = max(1, env_cfg.visibility_horizon_s // 6)
        self.propagation_step = timedelta(seconds=horizon)
        self.active_sat_mask = np.zeros(env_cfg.num_satellites, dtype=bool)
        self.active_sat_count = 0
        self.request_gen = SFCRequestGenerator(
            num_users=env_cfg.num_users,
            catalog=catalog,
            max_length=env_cfg.sfc["max_length"],
        )
        self.resource_capacity = np.array(
            [
                env_cfg.resource_model["cpu_capacity"],
                env_cfg.resource_model["mem_capacity"],
                env_cfg.resource_model["throughput_gbps"],
            ],
            dtype=np.float32,
        )
        self.max_functions_per_sat = env_cfg.sfc["max_per_satellite"]
        self.k_paths = env_cfg.routing["candidate_paths"]
        self.max_hops = env_cfg.routing["max_hops"]
        self._init_entities()

    def _init_entities(self) -> None:
        self.ground_sites = self.constellation.sample_ground_sites(
            self.cfg.num_ground_stations
        )
        self.user_sites = self.constellation.sample_ground_sites(self.cfg.num_users)
        self.reset()

    def reset(self) -> Dict[str, np.ndarray]:
        self.timestamp = default_timestamp()
        self.cpu_usage = np.zeros(self.cfg.num_satellites, dtype=np.float32)
        self.mem_usage = np.zeros_like(self.cpu_usage)
        self.throughput_usage = np.zeros_like(self.cpu_usage)
        self.function_counts = np.zeros(self.cfg.num_satellites, dtype=np.int32)
        self.pending_requests = self.request_gen.batch(self.cfg.request_batch)
        self.graph_state = self.constellation.constellation_state(
            self.timestamp, self.ground_sites
        )
        self._update_active_sat_mask()
        self.user_visibility = self.constellation.ground_visibility(
            self.user_sites, self.graph_state["positions"]
        )
        self.user_visibility = self._pad_visibility(self.user_visibility)
        return self._build_observation()

    def step(
        self, action: Dict[str, np.ndarray]
    ) -> Tuple[Dict[str, np.ndarray], float, bool, Dict]:
        deploy = action.get("deploy_assignments")
        route = action.get("route_choices")
        sat_weight = action.get("weights", {}).get("satisfaction", 0.5)
        load_weight = action.get("weights", {}).get("load_balance", 0.5)
        satisfaction = 0.0
        allocations = []
        allocation_logs = []
        for idx, request in enumerate(self.pending_requests):
            length = min(len(request.functions), self.cfg.sfc["max_length"])
            feasible = True
            sat_ids = deploy[idx][:length].astype(int, copy=True)
            for stage, sat_id in enumerate(sat_ids):
                if sat_id < 0 or sat_id >= self.cfg.num_satellites:
                    feasible = False
                    break
                if not self.deploy_mask[idx, stage, sat_id]:
                    feasible = False
                    break
            chosen_route = self.route_bank[idx, route[idx]]
            if chosen_route[0] < 0:
                feasible = False
            latency_ms = self._route_latency(chosen_route, request)
            if latency_ms > request.latency_budget_ms:
                feasible = False
            if feasible:
                satisfaction += 1.0
                allocations.append((idx, sat_ids, chosen_route, request))
                allocation_logs.append(
                    {
                        "request_id": idx,
                        "functions": request.functions,
                        "satellites": sat_ids.tolist(),
                        "route": chosen_route[chosen_route >= 0].tolist(),
                    }
                )
        satisfaction_ratio = satisfaction / max(len(self.pending_requests), 1)
        self._apply_allocations(allocations)
        load_metric = self._load_balance_metric()
        reward = sat_weight * satisfaction_ratio + load_weight * load_metric
        self.timestamp += self.propagation_step
        self.graph_state = self.constellation.constellation_state(
            self.timestamp, self.ground_sites
        )
        self._update_active_sat_mask()
        self.user_visibility = self.constellation.ground_visibility(
            self.user_sites, self.graph_state["positions"]
        )
        self.user_visibility = self._pad_visibility(self.user_visibility)
        self.pending_requests = self.request_gen.batch(self.cfg.request_batch)
        obs = self._build_observation()
        done = False
        info = {
            "satisfaction": satisfaction_ratio,
            "load_balance": load_metric,
            "allocations": allocation_logs,
        }
        return obs, reward, done, info

    def _apply_allocations(
        self,
        allocations: List[Tuple[int, np.ndarray, np.ndarray, SFCRequest]],
    ) -> None:
        for _idx, sat_ids, _route, request in allocations:
            bw = request.bandwidth_gbps
            for sat_id in sat_ids:
                cpu = 2.0 * bw
                mem = 1.0 * bw
                thr = bw * 0.8
                self.cpu_usage[sat_id] += cpu
                self.mem_usage[sat_id] += mem
                self.throughput_usage[sat_id] += thr
                self.function_counts[sat_id] += 1
        np.clip(self.cpu_usage, 0, self.resource_capacity[0], out=self.cpu_usage)
        np.clip(self.mem_usage, 0, self.resource_capacity[1], out=self.mem_usage)
        np.clip(
            self.throughput_usage,
            0,
            self.resource_capacity[2],
            out=self.throughput_usage,
        )
        np.clip(
            self.function_counts,
            0,
            self.max_functions_per_sat,
            out=self.function_counts,
        )

    def _load_balance_metric(self) -> float:
        util = self.cpu_usage / (self.resource_capacity[0] + 1e-6)
        if util.max() < 1e-5:
            return 1.0
        imbalance = util.std()
        return 1.0 - np.tanh(imbalance)

    def _route_latency(self, route: np.ndarray, request: SFCRequest) -> float:
        valid_nodes = route[route >= 0]
        if valid_nodes.size <= 1:
            return math.inf
        pos = self.graph_state["positions"][valid_nodes]
        dists = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        hop_distance = float(dists.sum())
        prop_delay = hop_distance / SPEED_OF_LIGHT_KM_PER_MS
        processing = len(request.functions) * 2.5
        return prop_delay + processing

    def _build_observation(self) -> Dict[str, np.ndarray]:
        positions = self._padded_positions()
        edges = self._filtered_edges(self.graph_state["edges"])
        deg = np.zeros(self.cfg.num_satellites, dtype=np.float32)
        for u, _v in edges:
            if u < self.cfg.num_satellites:
                deg[u] += 1
        sat_features = np.stack(
            [
                positions[:, 0] / 10000.0,
                positions[:, 1] / 10000.0,
                positions[:, 2] / 10000.0,
                self.cpu_usage / (self.resource_capacity[0] + 1e-6),
                self.mem_usage / (self.resource_capacity[1] + 1e-6),
                self.throughput_usage / (self.resource_capacity[2] + 1e-6),
                deg / (self.constellation.max_neighbors + 1e-6),
                self.function_counts / max(1, self.max_functions_per_sat),
            ],
            axis=1,
        )
        svc_features = self.request_gen.to_tensor_features(
            self.pending_requests, self.catalog, self.cfg.num_users
        )
        self.route_bank, route_mask = self._enumerate_routes(edges)
        self.route_mask = route_mask
        self.sfc_lengths = np.array(
            [len(req.functions) for req in self.pending_requests], dtype=np.int64
        )
        self.deploy_mask = self._build_deploy_mask()
        return {
            "sat_node_features": sat_features.astype(np.float32),
            "sat_edge_index": edges.astype(np.int64),
            "svc_node_features": svc_features,
            "svc_edge_index": self._service_chain_edges(),
            "deploy_mask": self.deploy_mask,
            "route_mask": route_mask,
            "route_bank": self.route_bank,
            "sfc_lengths": self.sfc_lengths,
        }

    def _service_chain_edges(self) -> np.ndarray:
        edges = []
        for req_idx, request in enumerate(self.pending_requests):
            for stage in range(len(request.functions) - 1):
                u = req_idx * self.cfg.sfc["max_length"] + stage
                edges.append((u, u + 1))
        if not edges:
            return np.zeros((0, 2), dtype=np.int64)
        arr = np.asarray(edges, dtype=np.int64)
        return np.concatenate([arr, arr[:, [1, 0]]], axis=0)

    def _build_deploy_mask(self) -> np.ndarray:
        mask = np.zeros(
            (
                len(self.pending_requests),
                self.cfg.sfc["max_length"],
                self.cfg.num_satellites,
            ),
            dtype=bool,
        )
        cpu_headroom = self.resource_capacity[0] - self.cpu_usage
        mem_headroom = self.resource_capacity[1] - self.mem_usage
        thr_headroom = self.resource_capacity[2] - self.throughput_usage
        active = self.active_sat_mask
        for req_idx, request in enumerate(self.pending_requests):
            bw = request.bandwidth_gbps
            cpu_need = 2.0 * bw
            mem_need = bw
            thr_need = 0.6 * bw
            feasible = (
                (cpu_headroom >= cpu_need)
                & (mem_headroom >= mem_need)
                & (thr_headroom >= thr_need)
                & (self.function_counts < self.max_functions_per_sat)
            )
            feasible &= active
            mask[req_idx, : len(request.functions), :] = feasible
        return mask

    def _enumerate_routes(self, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        graph = nx.DiGraph()
        for u, v in edges:
            if u >= self.cfg.num_satellites or v >= self.cfg.num_satellites:
                continue
            p_u = self.graph_state["positions"][u]
            p_v = self.graph_state["positions"][v]
            dist = np.linalg.norm(p_u - p_v)
            graph.add_edge(int(u), int(v), weight=dist)
        routes = -np.ones(
            (len(self.pending_requests), self.k_paths, self.max_hops), dtype=np.int64
        )
        mask = np.zeros((len(self.pending_requests), self.k_paths), dtype=bool)
        for req_idx, request in enumerate(self.pending_requests):
            entry = self._best_access_sat(request.user_a)
            exit_sat = self._best_access_sat(request.user_b)
            if entry is None or exit_sat is None:
                continue
            try:
                path_iter = nx.shortest_simple_paths(
                    graph, entry, exit_sat, weight="weight"
                )
                for path_idx, path in enumerate(path_iter):
                    if path_idx >= self.k_paths:
                        break
                    trimmed = path[: self.max_hops]
                    routes[req_idx, path_idx, : len(trimmed)] = np.array(
                        trimmed, dtype=np.int64
                    )
                    mask[req_idx, path_idx] = True
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
        return routes, mask

    def _best_access_sat(self, user_idx: int) -> int | None:
        visible = np.where(self.user_visibility[user_idx])[0]
        visible = visible[self.active_sat_mask[visible]]
        if visible.size == 0:
            return None
        obs = self.user_sites[user_idx].ecef
        best = max(
            visible,
            key=lambda sid: elevation_angle(obs, self.graph_state["positions"][sid]),
        )
        return int(best)
    # ------------------------------------------------------------------
    def _update_active_sat_mask(self) -> None:
        actual = self.graph_state["positions"].shape[0]
        count = min(actual, self.cfg.num_satellites)
        self.active_sat_mask = np.zeros(self.cfg.num_satellites, dtype=bool)
        self.active_sat_mask[:count] = True
        self.active_sat_count = count

    def _padded_positions(self) -> np.ndarray:
        positions = self.graph_state["positions"]
        if positions.shape[0] >= self.cfg.num_satellites:
            return positions[: self.cfg.num_satellites]
        pad = np.zeros(
            (self.cfg.num_satellites - positions.shape[0], positions.shape[1]),
            dtype=positions.dtype,
        )
        return np.concatenate([positions, pad], axis=0)

    def _pad_visibility(self, visibility: np.ndarray) -> np.ndarray:
        cols = visibility.shape[1]
        target = self.cfg.num_satellites
        if cols >= target:
            return visibility[:, :target]
        pad = np.zeros((visibility.shape[0], target - cols), dtype=bool)
        return np.concatenate([visibility, pad], axis=1)

    def _filtered_edges(self, edges: np.ndarray) -> np.ndarray:
        if edges.size == 0:
            return edges
        mask = (edges[:, 0] < self.cfg.num_satellites) & (edges[:, 1] < self.cfg.num_satellites)
        return edges[mask]


__all__ = ["SatelliteEnv", "EnvConfig"]
