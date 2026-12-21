# Profiling

## Task Execution Profiling

```bash
python -m emulation.profiling.runner --task landmark
python -m emulation.profiling.runner --task motion
python -m emulation.profiling.runner --task rendering # Add --iterations 1000 if too short
python -m emulation.profiling.runner --task personalization
```

## Contention Profiling

```bash
python -m emulation.profiling.contention_runner --role client
python -m emulation.profiling.contention_runner --role edge --concurrency 1,2,4,8
```

## Personalization Quality Profiling

```bash
python -m emulation.profiling.qoe.preprocessing.runner --data-root /path/to/NeRFBlendshape/dataset --avatar-id id1
python -m emulation.profiling.qoe.runner --data-root /path/to/NeRFBlendshape/dataset --avatar-id id1
```
