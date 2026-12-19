# Step 4 — R2-C Memory Component Ablation

## Source Audit

R2-C 的 [Training Entry](../../LSFA_REPRO_R1/Adaptation/train_r2c_rotation.py) 使用 SDPA、Dense CLC、Local IFC Activation Checkpointing 和 List Queue。[Training Engine](../../LSFA_REPRO_R1/Adaptation/engine_fusion_pretrain_r2c.py) 修正 Rotation Feature Layout 與 Tail Accumulation。[Controlled Adapter](controlled_model.py) 沿用相同的 Adapter 參數結構及 Training Engine。

| Variant | Parent | Attention | Local CLC | Local IFC | Queue | 唯一變更 |
| --- | --- | --- | --- | --- | --- | --- |
| MEM0 | — | Vanilla | Dense | Dense | List | Controlled Baseline |
| MEM1 | MEM0 | SDPA | Dense | Dense | List | Attention |
| MEM2 | MEM1 | SDPA | Dense | Dense + Checkpoint | List | Local IFC |
| MEM3 | MEM2 | SDPA | Chunked | Dense + Checkpoint | List | Local CLC |
| MEM4 | MEM3 | SDPA | Chunked | Chunked | List | Local IFC，取代 Checkpoint |
| MEM5 | MEM4 | SDPA | Chunked | Chunked | DiskQueue | Queue Storage |

[Configuration](configurations.json) 驗證器檢查五組相鄰差異。Dense Local CLC 沿用 R2-C 雙向 Cross Entropy；MEM3–MEM5 在有效 Patch 數超過 Tile 時使用 [V6 Chunked CLC](../../LSFA/Adaptation/chunked_clc.py)。Global CLC、Rotation 取樣和 Loss Weights 固定。三種 Local IFC 共用 FP32 搜尋精度、clamp、sqrt 和 FIFO 優先的最小值選擇。[Chunked IFC](../../LSFA/Adaptation/ifc_distance_v5.py) 逐塊找最近列，再對選中的距離重算 Gradient。各組 Global IFC 使用同一 Dense 路徑。

R2-C 舊 List Queue 的淘汰公式未實現宣告的固定容量。所有組採用共同的逐類別、逐模態 FIFO，滿時保留最近列。RGB Local 儲存所有 RGB Patch，XYZ Local 儲存有效 XYZ Patch，Global banks 儲存有效位置的 Mean。List 和 [DiskQueue](../../LSFA/Adaptation/disk_queue.py) 都儲存 FP32，Ring Wrap 依相同邏輯邊界回傳 chunks。明確 FIFO、空 Bank Guard 和共用 IFC FP32 精度屬 Controlled Baseline 的共同設定，應將歷史 R2-C 結果視為另一套 protocol。

## Validation

- CPU FIFO Smoke 覆蓋空輸入、Ring Wrap、等容量與超容量寫入及 FP16／FP32 輸入，逐 chunk 對上期待資料。
- [CUDA Smoke](smoke_final/smoke.csv) 六組通過。相鄰組最大的 Loss 相對差約 4.23e-6，Gradient 相對 L2 約 2.62e-4。MEM4／MEM5 的 Queue SHA256 和 Loss 完全相同，Gradient 相對 L2 約 9.65e-9。第一輪的位元級 Gradient 門檻因 5.91e-8 的差異而失敗，保留於 [初次 Smoke](smoke/smoke.csv)。最終對 Queue bytes 要求完全一致，對 GPU Gradient 採 1e-6 容差。
- 逐組驗證 Configuration Hash 和 SUCCESS Marker。每個 Benchmark 行程均完成 1 次 Warm-up 和 3 次量測，四次均進入 IFC，無 OOM 或跳過 Optimizer Step。

## RTX 4090 BS2 Short Benchmark

各組使用 AMP FP16、Seed 0、每張 1,152 個合成 Patch、每批 2,232 個 valid Patch、Local Bank 6,400 rows。預填 Bank 以啟用 IFC，每個 iteration 更新一次。量測涵蓋 Adapter Forward／Backward、Queue 更新及 AdamW Step。Wall Time 含設定與結尾 Flush。Disk I/O 為 Linux 程序實體 bytes，受 Page Cache 影響。

| Variant | Peak GPU Allocated MiB | Peak GPU Reserved MiB | Peak CPU RSS MiB | 中位 ms/iteration | Samples/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| MEM0 | 1,618.47 | 1,896 | 1,299.41 | 63.84 | 31.33 |
| MEM1 | 1,072.40 | 1,238 | 1,320.84 | 62.07 | 32.22 |
| MEM2 | 903.34 | 1,008 | 1,273.26 | 85.47 | 23.40 |
| MEM3 | 845.98 | 942 | 1,320.34 | 71.35 | 28.03 |
| MEM4 | 715.54 | 844 | 1,259.73 | 73.88 | 27.07 |
| MEM5 | 715.54 | 844 | 1,270.68 | 60.88 | 32.85 |

MEM0→MEM1 的 GPU Memory 降幅最大。MEM4 與 MEM5 的 GPU 峰值一致，這次短測中 DiskQueue 的 CPU RSS 稍高，結尾 Flush 另耗約 91 ms。[Benchmark CSV](benchmark/benchmark.csv) 保存絕對／百分比變化、Wall Time、Disk I/O 和 Detection 欄位。各組另有逐次量測與 Configuration。

## Full Training

從 LSFA_PostRehearsal 目錄的 VS Code WSL Terminal 一次啟動六組：

```bash
bash 03_memory_ablation/train_all_mem.sh
```

預設輸出在 `03_memory_ablation/training/`，依序執行 MEM0–MEM5。每組獨立目錄與 log。重跑會跳過通過 Configuration、Source 和 Checkpoint SHA256 驗證的組別。已有但未通過驗證的輸出會保留，剩餘組別繼續嘗試，最終以非零狀態列出未完成組別。若只重跑一組，請使用 `train_mem.sh MEMx NEW_OUTPUT_DIRECTORY`。

共同設定為 2,656 筆 Joint Training Dataset、相同 Seed／Sampler、BS2、Accumulation 16、AdamW、LR 3e-4、2 Actual Epochs／100 Scheduler Epochs、IFC warm-up 60、Local／Global Bank Capacity 60,000／100。輸出包括 Configuration、Checkpoint 與 SHA256、Performance CSV、SUCCESS Marker。真實 Dataset 的六組 Training 均已完成，Configuration、Source 和 Checkpoint SHA256 均已驗證。

六組的 Detection Evaluation 已完成，各組共用 R2-C 的 DINO／Point-MAE、PatchCore Multiple Bank、Coreset、SVM Fusion 和十類 Test Split，Evaluation Output 各自獨立。


## 完整 Training 結果

[Training Summary CSV](training_summary.csv) 彙整每組兩個 Epoch。時間取各組 Training CSV 的 Epoch 秒數加總，GPU 與 CPU 記憶體採兩個 Epoch 的最大值。六組各完成 2,656 次 iteration，其中 2,565 次啟用 IFC。

MEM0 到 MEM5 的 Peak GPU Allocated 由 11.67 降至 1.78 GiB（約降 84.7%）。相鄰版本中，MEM3 到 MEM4 的 Chunked IFC 帶來最大峰值降幅（5.67 → 1.78 GiB）。MEM4 到 MEM5 的 GPU 峰值相同，CPU RSS 從 8.40 降到 6.81 GiB，兩個 Epoch 的程序寫入量增加約 63.41 GiB。Detection Metrics 見下表。


## MEM0–MEM5 Detection Evaluation

各組十類皆完成。已核對 60 筆完成標記、Metrics SHA256、Adapter Checkpoint 與 Macro 平均。數值沿用 Evaluation Log 的顯示精度。

| 版本 | I-AUROC | P-AUROC | AUPRO |
| --- | ---: | ---: | ---: |
| MEM0 | 93.21% | 99.03% | 95.89% |
| MEM1 | 92.70% | 99.05% | 95.98% |
| MEM2 | 92.79% | 99.05% | 96.07% |
| MEM3 | 92.89% | 99.08% | 95.95% |
| MEM4 | 93.34% | 99.12% | 96.13% |
| MEM5 | 93.37% | 99.05% | 95.93% |

[逐類結果](evaluation/per_class.csv) · [Macro Summary](evaluation/summary.csv)


## 2026-12-18 補充實驗更新

BS8 六組 GPU 短測與 Configuration 驗證完成，真實資料兩 Epoch Training/Evaluation 已備妥指令，Metrics TBD。 詳見 [補充實驗紀錄](../SUPPLEMENTAL_STEP3_4_6.md#step-4--bs8-controlled-component-benchmark)。

## 2026-12-19 實際結果更新

Step 4 BS8 真實資料實驗完成五組（MEM1–MEM5），50 類別 Evaluation metrics hashes 和五組 checkpoint verification 通過。MEM0 backward CUDA OOM，Detection Metrics TBD，保留原始錯誤 log。
