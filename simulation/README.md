# VV Simulation

Set up the simulation profiles first: see [profiles/README.md](profiles/README.md).

## How to run

Run these commands from the project root. Settings are configured in `config/default.yaml`.

```bash
# Train a DQN policy
python -m simulation.main
```

```bash
# Optimize rule policy thresholds
python -m simulation.main_rule
```

```bash
# Evaluate and compare policies
python -m simulation.analysis.run_episode
```
