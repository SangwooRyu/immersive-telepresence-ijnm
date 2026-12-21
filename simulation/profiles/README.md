# Simulation Profiles

## Profile collection

Configure `node_specs.json` using `node_specs.json.example` as a reference.
Then run:

```bash
bash collect_data.sh
```

Profile `0` is the edge profile.

Profiles starting from `1` are client profiles.

QoE results are common to all nodes and are stored separately as `qoe/`.

## QoE visualization

```bash
python -m simulation.profiles.visualize_qoe
```