# Dual Graph Attention PPO for Satellite SFC Deployment

This prototype shows how to co-optimise function deployment and routing for a mega-constellation with service-function-chain (SFC) constraints. The stack couples

- **Hydra** for hierarchical configs
- **PyTorch Lightning** for structured PPO optimisation
- **Ray** for parallel rollouts on a time-varying Starlink-like constellation
- **SGP4** to propagate TLEs and build dynamic inter-satellite links via elevation constraints.

## Quick start

```bash
pip install -r requirements.txt
python -m pip install --upgrade pip
python src/train.py
```

Key settings live in `configs/config.yaml`. Override them via CLI, e.g.

```bash
python src/train.py ray.num_workers=8 env.num_satellites=2000 experiment.max_steps=20000
```

## Repository layout

- `configs/` 每 Hydra configs
- `data/starlink_tle.txt` 每 sample Starlink TLEs (extend with the full catalog for 8k+ sats)
- `src/data` 每 constellation propagation & SFC workload generator
- `src/models` 每 dual-graph attention policy blocks
- `src/rl` 每 PPO core + Ray rollout worker
- `src/systems` 每 satellite environment with load/resource accounting
- `src/train.py` 每 Hydra/PyTorch-Lightning entry-point

## Notes

- The code focuses on clarity; tune model sizes, batching, and Ray placement for production-scale runs.
- Extend `data/starlink_tle.txt` with the latest Starlink TLE feed to match live constellations.
- Use GPU for the policy module when simulating thousands of satellites in parallel.
