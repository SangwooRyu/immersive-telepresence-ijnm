# Emulation Result Analysis

```bash
# Analyze emulation runs
python -m emulation.analysis.analyze_policy \
  --input <result_path>

# Analyze emulation runs by run
python -m emulation.analysis.analyze_policy \
  --input <result_path> --by-run

# Plot stable results
python -m emulation.analysis.plot_result_stable \
  --input <result_path>/analysis/policy_summary.csv \
  --output <result_path>/analysis/result_stable.png

# Plot dynamic results
python -m emulation.analysis.plot_result_dynamic \
  --input <result_path>/analysis/policy_summary.csv \
  --output <result_path>/analysis/result_dynamic.png

# Plot dynamic results by run
python -m emulation.analysis.plot_result_dynamic_by_run \
  --input <result_path>/analysis/policy_run_summary.csv \
  --output <result_path>/analysis/result_dynamic_by_run.png

# Analyze uncertainty
python -m emulation.analysis.analyze_uncertainty \
  --input <result_path>

# Analyze pipeline placements
python -m emulation.analysis.analyze_placements \
  --input <result_path>/<policy>
```
