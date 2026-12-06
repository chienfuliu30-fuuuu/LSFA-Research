#!/usr/bin/env bash

export LSFA_RESEARCH_ROOT="$(cd \
    "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export LSFA_DATASET_ROOT="${LSFA_DATASET_ROOT:-$HOME/workspace/datasets/mvtec3d_preprocessed}"

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"

export CPATH="$CUDA_HOME/include:$CUDA_HOME/targets/x86_64-linux/include"

export CPLUS_INCLUDE_PATH="$CPATH"

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"

export MAX_JOBS=1
export MPLBACKEND=Agg
export LSFA_R1_SKIP_TEST_CACHE=1

echo "Research root: $LSFA_RESEARCH_ROOT"
echo "Dataset root: $LSFA_DATASET_ROOT"
echo "CUDA home: $CUDA_HOME"

