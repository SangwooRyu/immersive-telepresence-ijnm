# Simulation and Emulation System for Edge-assisted Immersive Telepresence

## Notes

This repository contains the implementation for the paper "Accelerating DRL-Based Task Placement for Immersive Telepresence via Simulation-Based Training."

Since the publication of this paper, the system architecture and implementation have been substantially improved. We plan to release the updated version following the publication of our follow-up work.

This repository contains the source code only. Profiling data, trained models, and experimental results are not included.

## Environment Setting

```bash
bash install_118.sh

# Download the external DECA and Robust Video Matting source code
python install_libs.py

# Configure NVIDIA CUDA Multi-Process Service (MPS)
bash set_mps.sh

# Exit and reopen the terminal so the MPS environment variables are loaded.

# Start MPS
nvidia-cuda-mps-control -d

# Stop MPS
echo quit | nvidia-cuda-mps-control

# Check MPS
ps -ef | grep mps
```

## Download models

The `models/` directory must have the following structure:

```text
models/
├── bandwidth_traces/
│   ├── train/
│   ├── validation/
│   └── test/
├── deca_data/                           # Data from [DECA repository](https://github.com/yfeng95/DECA.git)
│   ├── deca_model.tar
│   ├── FLAME2020/
│   ├── head_template.obj
│   ├── landmark_embedding.npy
│   ├── texture_data_256.npy
│   ├── fixed_displacement_256.npy
│   ├── mean_texture.jpg
│   ├── uv_face*_mask.png
│   └── examples/test.jpg
├── flame_data/                          # Data from [FLAME](https://flame.is.tue.mpg.de/)
│   ├── generic_model.pkl
│   ├── FLAME_NEUTRAL.pkl
│   ├── FlameMesh.obj
│   ├── head_template_mesh.obj
│   ├── flame_static_embedding.pkl
│   ├── flame_dynamic_embedding.npy
│   ├── mediapipe_landmark_embedding.npz
│   ├── landmark_embedding_with_eyes.npy
│   ├── flame_mean.png
│   └── FLAME_masks/
├── rvm/                                 # Pytorch Model from [RVM](https://github.com/PeterL1n/RobustVideoMatting.git)
│   ├── rvm_mobilenetv3.pth
│   └── rvm_resnet50.pth
└── face_landmarker_v2_with_blendshapes.task 
    # Model from [Mediapipe](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
```

## Profiling

See [emulation/profiling/README.md](emulation/profiling/README.md), [simulation/profiles/README.md](simulation/profiles/README.md).

## How to Run

### Emulation

See [emulation/README.md](emulation/README.md).

### Simulation

See [simulation/README.md](simulation/README.md).

### Result analysis

See [simulation/analysis/README.md](simulation/analysis/README.md), [emulation/analysis/README.md](emulation/analysis/README.md).


## For errors in old GPU

### libGLESv2 error

```bash
sudo apt update
sudo apt install libgles2
ldconfig -p | grep libGLESv2
```

## Acknowledgements

This implementation uses or adapts code from the following repositories:

- [DECA](https://github.com/yfeng95/DECA)
- [FLAME PyTorch](https://github.com/soubhiksanyal/FLAME_PyTorch)
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
- [Robust Video Matting (RVM)](https://github.com/PeterL1n/RobustVideoMatting)
