#!/usr/bin/env bash

set -euo pipefail

CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log
BASHRC_FILE="$HOME/.bashrc"

append_export() {
    local export_line="$1"

    if ! grep -Fqx "$export_line" "$BASHRC_FILE"; then
        printf '\n%s\n' "$export_line" >> "$BASHRC_FILE"
    fi
}

append_export "export CUDA_MPS_PIPE_DIRECTORY=$CUDA_MPS_PIPE_DIRECTORY"
append_export "export CUDA_MPS_LOG_DIRECTORY=$CUDA_MPS_LOG_DIRECTORY"

# Apply the variables in this script's shell; open a new terminal to use them interactively.
source "$BASHRC_FILE"

mkdir -p "$CUDA_MPS_PIPE_DIRECTORY"
mkdir -p "$CUDA_MPS_LOG_DIRECTORY"
