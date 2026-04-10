"""Utilities for propagating a Starlink-like constellation and building dynamic graphs."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sgp4.api import Satrec, jday

EARTH_RADIUS_KM = 6371.0


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_km: float = 0.0) -> np.ndarray:
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    cos_lat = math.cos(lat)
    sin_lat = math.sin(lat)
    cos_lon = math.cos(lon)
    sin_lon = math.sin(lon)
    r = EARTH_RADIUS_KM + alt_km
    x = r * cos_lat * cos_lon
    y = r * cos_lat * sin_lon
    z = r * sin_lat
    return np.array([x, y, z], dtype=np.float32)


def elevation_angle(observer_ecef: np.ndarray, target_ecef: np.ndarray) -> float:
    rel = target_ecef - observer_ecef
    rel_norm = rel / (np.linalg.norm(rel) + 1e-8)
    obs_norm = observer_ecef / (np.linalg.norm(observer_ecef) + 1e-8)
    elev_rad = math.asin(np.dot(rel_norm, obs_norm))
    return math.degrees(elev_rad)


@dataclass
class GroundSite:
    lat: float
    lon: float
    alt_km: float = 0.0

    @property
    def ecef(self) -> np.ndarray:
        return geodetic_to_ecef(self.lat, self.lon, self.alt_km)


class StarlinkConstellation:
    """Propagate TLEs and construct time-varying graphs."""

    def __init__(
        self,
        tle_path: str | Path,
        max_satellites: int,
        min_elevation_deg: float,
        max_neighbors: int,
    ) -> None:
        self.tle_path = Path(tle_path)
        if not self.tle_path.exists():  # pragma: no cover - configuration guard
            raise FileNotFoundError(f"Missing TLE catalog at {self.tle_path}")
        self.min_elevation = min_elevation_deg
        self.max_neighbors = max_neighbors
        self.satrecs = self._load_tles(self.tle_path, max_satellites)

    @staticmethod
    def _load_tles(path: Path, limit: int) -> List[Tuple[str, Satrec]]:
        lines = path.read_text().strip().splitlines()
        satrecs: List[Tuple[str, Satrec]] = []
        for idx in range(0, len(lines), 3):
            name = lines[idx].strip()
            if idx + 2 >= len(lines):
                break
            l1 = lines[idx + 1].strip()
            l2 = lines[idx + 2].strip()
            try:
                sat = Satrec.twoline2rv(l1, l2)
                satrecs.append((name, sat))
            except Exception:
                continue
            if len(satrecs) >= limit:
                break
        if not satrecs:
            raise ValueError("No valid TLEs parsed from catalog")
        return satrecs

    def propagate(self, timestamp: datetime) -> Tuple[np.ndarray, np.ndarray]:
        jd, fr = jday(
            timestamp.year,
            timestamp.month,
            timestamp.day,
            timestamp.hour,
            timestamp.minute,
            timestamp.second + timestamp.microsecond * 1e-6,
        )
        positions = []
        velocities = []
        for _name, sat in self.satrecs:
            err, r, v = sat.sgp4(jd, fr)
            if err != 0:
                positions.append(np.zeros(3, dtype=np.float32))
                velocities.append(np.zeros(3, dtype=np.float32))
                continue
            positions.append(np.array(r, dtype=np.float32))
            velocities.append(np.array(v, dtype=np.float32))
        return np.stack(positions), np.stack(velocities)

    def inter_satellite_edges(self, pos: np.ndarray) -> np.ndarray:
        num = pos.shape[0]
        edges = []
        for i in range(num):
            dists = np.linalg.norm(pos - pos[i], axis=1)
            nearest = np.argsort(dists)
            links = 0
            for j in nearest[1:]:
                if links >= self.max_neighbors:
                    break
                midpoint = 0.5 * (pos[i] + pos[j])
                if np.linalg.norm(midpoint) < EARTH_RADIUS_KM + 50:
                    continue  # blocked by Earth
                edges.append((i, j))
                edges.append((j, i))
                links += 1
        return np.array(edges, dtype=np.int64)

    def ground_visibility(self, ground_sites: List[GroundSite], pos: np.ndarray) -> np.ndarray:
        visibility = np.zeros((len(ground_sites), pos.shape[0]), dtype=bool)
        for gi, site in enumerate(ground_sites):
            obs = site.ecef
            for si in range(pos.shape[0]):
                elev = elevation_angle(obs, pos[si])
                visibility[gi, si] = elev >= self.min_elevation
        return visibility

    def sample_ground_sites(self, count: int) -> List[GroundSite]:
        rnd = random.Random(1234)
        return [
            GroundSite(lat=rnd.uniform(-60, 60), lon=rnd.uniform(-180, 180), alt_km=0.0)
            for _ in range(count)
        ]

    def constellation_state(
        self,
        timestamp: datetime,
        ground_sites: List[GroundSite],
    ) -> dict:
        pos, vel = self.propagate(timestamp)
        edges = self.inter_satellite_edges(pos)
        vis = self.ground_visibility(ground_sites, pos)
        return {
            "positions": pos,
            "velocities": vel,
            "edges": edges,
            "visibility": vis,
        }


def default_timestamp() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


__all__ = [
    "StarlinkConstellation",
    "GroundSite",
    "default_timestamp",
]
