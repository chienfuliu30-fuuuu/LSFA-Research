# Step 3、4、6 補充實驗（2026-12-18）

## Step 3 — Observed Valid Feature Count Benchmark

從 V6-Joint Full Training 的 3,320 筆 iteration records 擷取最小、最接近中位數及最大 Valid Feature Count（5,885、10,412、16,089）。各組用固定 Seed 的合成 512 維 Features 重現矩陣尺寸，Dense 與 Chunked CLC（Tile 2048）各做 FP32／AMP FP16、2 次 Warm-up、4 次量測，12 組全部成功，無 OOM。此實驗使用真實計數、合成特徵值。原實驗的 Numerical Equivalence 結論維持原紀錄。

| N | Precision | Dense Peak Allocated (MiB) | Chunked Peak Allocated (MiB) | Dense Time (ms) | Chunked Time (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5885 | FP32 | 592.73 | 181.73 | 7.09 | 7.92 |
| 5885 | AMP FP16 | 567.84 | 170.24 | 5.46 | 6.68 |
| 10412 | FP32 | 1753.84 | 234.51 | 21.39 | 32.57 |
| 10412 | AMP FP16 | 1712.72 | 214.17 | 14.08 | 26.26 |
| 16089 | FP32 | 4094.50 | 303.47 | 48.64 | 60.35 |
| 16089 | AMP FP16 | 4031.65 | 271.47 | 33.13 | 61.63 |

資料：[CSV](02_clc_benchmark/observed_counts/timing_summary.csv)、[Figure](02_clc_benchmark/observed_counts/observed_counts.png)、[Validation](02_clc_benchmark/observed_counts/validation_summary.json)。

## Step 4 — BS8 Controlled Component Benchmark

沿用原 BS2 合成短測：Seed 0、每張合成 1,152 patches、Bank capacity 6,400、AMP、1 warm-up／3 measured iterations。只有 batch size 變為 8，實際 valid patches 8,928，六組皆 IFC active 4/4、無 OOM。所有 Configuration Hash、Source Hash 和 SUCCESS Marker 已核對。

| Version | Peak GPU Allocated (GiB) | Median ms/iteration |
| --- | ---: | ---: |
| MEM0 | 5.75 | 243.34 |
| MEM1 | 3.61 | 234.06 |
| MEM2 | 2.80 | 253.65 |
| MEM3 | 1.90 | 239.94 |
| MEM4 | 1.58 | 275.01 |
| MEM5 | 1.58 | 175.12 |

MEM0 → MEM5 峰值 Allocated 降低 72.43%。短測使用合成 Features 及縮小 Bank，Detection Metrics 仍為 TBD。完整 BS8 兩個 Epoch 真實 Training 沿用原 R2-C Controlled Trainer，包括 Accumulation 16、IFC warm-up 60 iterations、原 LR horizon 和 Bank capacity。只有 BS8 改變；六組相鄰版本維持單一 Component 差異。實際長時間 Training/Evaluation 由使用者在 WSL 執行。已驗證完成的 BS2 Training/Evaluation 保留。

資料：[CSV](03_memory_ablation/benchmark_bs8/benchmark.csv)、[Figure](03_memory_ablation/benchmark_bs8/bs8_comparison.png)。

## Step 6 — Matched Budget

核對歷史 V6 per-class Source、十類 LR Update logs 和目前 Dataset metadata。歷史 sampler 每類使用 seed 0 且沒有 set_epoch，drop_last=True。各類 retained membership 使用相同 sampler 重建，歷史 Sample ID 未獨立存檔，因此 membership 屬重建結果。

| Protocol | Adapters | Iterations | Exposure (image-visits) | Planned update windows | Successful AMP steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| A V6 Per-class | 10 | 3220 | 51520 | 1660 (logged) | TBD |
| B V6-Joint Full | 1 | 3320 | 53120 | 1660 | 1660 |
| C Matched total planned updates | A/B | 同上 | 同上 | 1660 | A: TBD |
| D Matched Exposure Joint | 1 | 3220 (planned) | 51520 (planned) | 1620 (planned) | TBD |

D 使用固定 2,576 個 retained IDs，20 Epoch 每個 Epoch 都曝光一次，以 Seed 0+epoch 混合排序。每 Epoch 161 iterations，Accumulation 2 含 tail；共 81 個 update windows/epoch。維持 Shared Adapter、class-specific IFC/Memory Banks、原始 V6-Joint 20 Epoch LR Schedule 和 Inference。跨類 CLC negative pairs、LR 軌跡及更新在參數間的分配仍有差異。C 的成功 AMP update budget 因 A 的歷史 logs 未明確記錄跳步而未能確認。D 的實際 metrics、checkpoint 和時間均 TBD。

資料：[Class Budget](05_v6_joint/matched_exposure_class_budget.csv)、[Sample IDs](05_v6_joint/matched_exposure_ids.csv)。 

## WSL 執行指令

在 LSFA_PostRehearsal 目錄執行。BS8 完整 Training 若 OOM 會保存 log 並繼續其他組。已完成組別檢查 Configuration／Checkpoint，未完成輸出保留；需明確移開未完成目錄和對應 log 才重新訓練該組。D 支援原 Joint driver 的逐 Epoch Resume。

```bash
bash 03_memory_ablation/train_bs8_all.sh
bash 03_memory_ablation/evaluate_bs8.sh
bash 05_v6_joint/train_matched_exposure.sh
bash 05_v6_joint/evaluate_pilot.sh 05_v6_joint/matched_exposure_training 05_v6_joint/matched_exposure_evaluation
```

以上長時間訓練及評估尚未啟動。Step 8 未啟動。

## 2026-12-19 實際結果更新

Step 6 D Matched Exposure 20 Epoch 已完成並核對所有十類 Evaluation hashes。3,220 iterations、1,620 successful optimizer updates、51,520 visits，Original I/P/AUPRO 88.4123/99.1074/95.9409%，F2 I-AUROC 93.0674%。 Step 4 BS8 真實資料實驗完成五組（MEM1–MEM5），50 類別 Evaluation metrics hashes 和五組 checkpoint verification 通過。MEM0 backward CUDA OOM，Detection Metrics TBD，保留原始錯誤 log。
