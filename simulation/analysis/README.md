# Simulation Result Analysis

```bash
# Compare policies over repeated simulation episodes
python -m simulation.analysis.run_episode
```

```bash
# Generate fixed-policy simulation results
python -m simulation.analysis.analyze_fidelity
```

```bash
# Analyze latency and frame counts in saved results
python -m simulation.analysis.analyze_result --metrics-root runs/simulation/fidelity_metrics
```

```bash
# Compare simulation and emulation FPS and end-to-end latency
python -m simulation.analysis.compare_fidelity --simulation runs/simulation/fidelity_metrics --emulation runs/emulation
```

```bash
# Plot PSNR over time
python -m simulation.analysis.plot_fidelity_psnr

# Plot PSNR by personalization iteration
python -m simulation.analysis.plot_fidelity_psnr_iteration
```