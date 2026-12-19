# LSFA Research

## Memory-Efficient Self-Supervised Feature Adaptation for 3D Industrial Anomaly Detection

This repository contains the reproduction, memory optimization,
implementation analysis, and performance improvement of LSFA (ECCV 2024).

## 1. Research Objectives

- Reproduce the original LSFA framework.
- Reduce GPU memory consumption.
- Enable larger-batch contrastive learning.
- Investigate implementation issues in the official repository.
- Optimize training hyperparameters.
- Improve multi-modal anomaly score fusion.

## 2. Repository Structure

    LSFA-Research/
    ├── LSFA/                    # V1-V6 experiments
    ├── LSFA_REPRO_R1/           # R1-R2C and H-series
    ├── LSFA_finetune_source/    # Backbone BN adaptation
    ├── environment/            # Environment configurations
    ├── scripts/                # Execution scripts
    ├── docs/                   # Experimental results
    ├── manifests/              # Checkpoint hashes and source audit
    ├── assets/                 # External asset instructions
    └── README.md

## 3. Experimental Environment

| Component | Specification |
|---|---|
| GPU | NVIDIA RTX 4090 24GB |
| OS | Ubuntu / WSL2 |
| Python | 3.10 |
| PyTorch | 2.1.2 |
| CUDA | 11.8 |
| Dataset | MVTec 3D-AD |
| RGB Backbone | DINO ViT-B/8 |
| XYZ Backbone | Point-MAE |
| Trainable Parameters | 24,006,400 |

## 4. Research Progress

### Post-Rehearsal Research

- [Research progress through Step 7](LSFA_PostRehearsal/PROGRESS.md)
- [Step 2 qualitative analysis](LSFA_PostRehearsal/01_qualitative/REPORT.md)
- [Step 3 CUDA Chunked CLC benchmark](LSFA_PostRehearsal/02_clc_benchmark/REPORT.md)
- [Step 4 controlled training results](LSFA_PostRehearsal/03_memory_ablation/REPORT.md)
- [Step 5 fixed-adapter ablation and INF7 pilots](LSFA_PostRehearsal/04_inference_ablation/REPORT.md)
- [Step 6 V6-Joint pilot and full training](LSFA_PostRehearsal/05_v6_joint/REPORT.md)
- [Step 7 loss ablation plan and protocol](LSFA_PostRehearsal/06_loss_ablation/EXPERIMENT_PLAN.md)
- [Step 7 loss ablation results](LSFA_PostRehearsal/06_loss_ablation/REPORT.md)
- [Experiment manifest](LSFA_PostRehearsal/experiment_manifest.csv)


### V Series: Exploratory Optimization

| Version | Major Modification |
|---|---|
| V1 | Baseline establishment |
| V2 | Paper-aligned learning rate |
| V3 | Increased batch size |
| V4 | Extended training epochs |
| V5 | SDPA, Chunked IFC, DiskQueue |
| V6 | Chunked CLC and large-batch training |

### R Series: Controlled Reproduction

| Version | Major Modification |
|---|---|
| R1 | Official implementation reproduction |
| R2-A | Gradient accumulation correction |
| R2-B | Final accumulation window correction |
| R2-C | Rotation feature mapping correction |

### H Series: Hyperparameter Optimization

| Version | Learning Rate | Status |
|---|---:|---|
| H0 | 0.0003 | Completed |
| H1 | 0.0001 | Completed |
| H2 | 0.0006 | Pilot evaluation completed |
| H3-Low | 0.00005 | Planned |

## 5. Experimental Results

All metrics are reported as percentages.

| Experiment | I-AUROC | P-AUROC | AUPRO |
|---|---:|---:|---:|
| LSFA Paper | 97.07 | 99.30 | 96.76 |
| No Adapter | 92.90 | 99.02 | 95.64 |
| V1 | 92.22 | 98.98 | 95.87 |
| V2 | 56.24 | 94.98 | 82.28 |
| V3 | 92.58 | 99.09 | 96.04 |
| V4 Best | 92.96 | 99.08 | 96.10 |
| V5-A | 93.17 | 99.12 | 96.22 |
| V6 | 92.66 | 98.95 | 95.67 |
| R1 | 92.82 | 99.12 | 96.17 |
| R2-A | 93.13 | 98.97 | 95.89 |
| R2-B | 92.92 | 99.04 | 96.08 |
| R2-C / H0 | 92.75 | 99.13 | 96.16 |
| H1 | 93.39 | 98.99 | 96.11 |
| V6 + F2 Calibration | 95.93 | - | - |
| V6 + F3 Calibration | 95.63 | - | - |

## 6. Memory Optimization

| Optimization | Before | After | Reduction |
|---|---:|---:|---:|
| BN Adaptation | 23.44 GiB | 9.12 GiB | 61.09% |
| IFC Checkpointing | 24.39 GiB | 11.33 GiB | 53.57% |

### Additional Improvements

- Memory-efficient scaled dot product attention.
- Chunked nearest-neighbor search for IFC.
- Disk-based memory bank.
- Chunked contrastive loss with online LogSumExp.
- Backward recomputation.
- Batch-size-16 training with a maximum GPU peak of 7.79 GiB.

## 7. Normal-only Score Calibration

Normal-only multi-modal score calibration improves
image-level anomaly detection without adding trainable parameters.

| Method | I-AUROC | Improvement |
|---|---:|---:|
| V6 Baseline | 92.66 | - |
| F2 Z-score Calibration | 95.93 | +3.27 pp |
| F3 Robust Calibration | 95.63 | +2.97 pp |

## 8. Environment Setup

The recorded environment configuration is available in
the environment directory.

    conda env create -f environment/environment.yml

Custom CUDA extensions, including KNN CUDA and PointNet2,
may require additional compilation.

Dataset paths and pretrained checkpoints must be configured
before running the training or evaluation scripts.

## 9. Dataset and Checkpoints

This project uses the MVTec 3D-AD dataset.

Dataset:
https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad

Large model checkpoints, datasets, and feature caches
are managed separately from the Git repository.

Checkpoint integrity is recorded in the manifests directory.

## 10. Research Limitations

- Most experiments are based on a single random seed.
- Some hyperparameter experiments use exploratory test-set evaluation.
- The V-series experiments involve multiple configuration changes.
- Memory optimization results are obtained from separate experiments.
- Score calibration has not yet been verified for all pixel-level metrics.
- The reproduction has not surpassed the original paper overall.
- Full portability and environment restoration remain to be verified.

## 11. Future Work

- Learning rate sensitivity analysis.
- Epoch and learning rate scheduler optimization.
- CLC and IFC loss weight optimization.
- Multi-seed experiments.
- Multi-modal score calibration.
- Larger and higher-resolution anomaly detection datasets.

## 12. Original Repository and Acknowledgements

Official LSFA repository:
https://github.com/yuanpengtu/LSFA

This project is an unofficial research reproduction and extension.

Third-party source code, datasets, and pretrained weights
remain subject to their respective licenses.

## 13. Current Status

Research snapshot: December 6, 2026.

Completed through H1 full evaluation and H2 pilot evaluation.

H3-Low has not yet been executed.

## SWAP Benchmark

Fixed H1 configuration:
Batch size 8, accumulation 16, learning rate 1e-4,
2 actual epochs, and RTX 4090.

| Metric | With SWAP | Without SWAP |
|---|---:|---:|
| Training time (s) | 2601.16 | 2601.01 |
| Peak CPU RSS (GiB) | 10.9297 | 10.9145 |
| Peak GPU allocated (GiB) | 11.5861 | 11.5861 |
| Swap traffic (MiB) | 444.43 | 0 |
| Training status | Success | Success |

The optimized adapter training successfully completed
without Linux swap space. The observed wall-clock time
difference was approximately 0.0058%.

This is a single-run comparison, and system cache
conditions were not completely identical.

## Post-rehearsal research update — 2026-12-19

Steps 2–7 are documented in [research progress](LSFA_PostRehearsal/PROGRESS.md). The supplemental CLC benchmark uses observed valid feature counts; BS8 component benchmarking succeeded for all six variants, with real training and evaluation completed for MEM1–MEM5 (MEM0 encountered CUDA OOM). Matched-exposure V6-Joint completed 20 epochs, 51,520 image-visits and 1,620 successful optimizer updates. Original I-AUROC/P-AUROC/AUPRO: 88.4123/99.1074/95.9409%; normal-only F2 I-AUROC: 93.0674%.

[Step 8 fine-tuning development protocol](LSFA_PostRehearsal/07_finetuning/REPORT.md) is prepared; new training and evaluation metrics are TBD. The published snapshot includes code, experimental records, figures, and checkpoint hashes. Large model weights, feature caches, queues and datasets are stored locally. Personal paths in exported logs are redacted; original local artifact checksums are preserved for provenance.
