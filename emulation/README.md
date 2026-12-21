# VV Emulation

## How to run

```bash
# Edge
python -m emulation.edge --config config/servers/config.3p.json
```

```bash
# Client. Change client-id for each server
python -m emulation.client --config config/servers/config.3p.json --client-id client-0
```

## Project structure

- `client/`: Client node implementation, including local workload execution and offloading.
- `edge/`: Edge node implementation, including task placement and offloaded workload execution.
- `core/`: Telepresence workloads for landmark detection, motion estimation, rendering, and personalization.
- `common/`: Shared communication messages, serialization, task placement definitions, and utilities.
- `network/`: Network bandwidth control.
- `profiling/`: Workload execution, contention, and personalization quality profiling.
- `analysis/`: Emulation result analysis and visualization.
