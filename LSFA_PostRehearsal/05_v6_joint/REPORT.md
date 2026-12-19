# Step 6 — V6-Joint

Step 5 的 30 組類別執行均通過完工標記、Configuration、Adapter 與輸出 SHA256 檢查。既有 Image/Pixel Results 保持原樣。

## Implementation

[Source Audit](source_audit.md) 說明 V6、R1/R2-C 與 Step 4 的重用和差異。V6-Joint 直接使用 V6 的同一組 RGB／XYZ Adapter（24,006,400 個可訓練參數）、Loss、Data Loader 與 Training Engine。批次由十類 Joint Dataset 取樣，IFC 使用 40 個獨立 Banks（每類四個）。Tile 2048 保留 V6 設定。Joint Batch 的 Local CLC 允許跨類負例，Pilot 會記錄 Local／Global 負對中跨類比例與有效 Feature Counts。[Configuration](configuration.json)

## Validation and Stress

CPU 確認 2,656 筆 Dataset Metadata、十類 RGB/XYZ ID 對齊、FIFO wrap、類別隔離及 Queue Snapshot Restore。GPU 功能測試用原 V6 Engine 跑 3 個合成 microbatches，驗證累積 Window 2／1、兩次 Optimizer Updates、LR 與 Adapter/Optimizer/GradScaler Save/Load。真實資料的 Epoch-boundary Resume 尚待 Pilot 驗證。

RTX 4090 短測以 3,136 Patch Slots／Sample，混合兩類，兩個被查詢的類別各完整預填 Local 60,000／Global 100。其餘八類 Queue 已初始化。BS8／BS16 均觀測到同類 IFC 查詢、有限的 CLC／IFC gradients、AMP 實際更新與 100% IFC Active，無 OOM。

| BS | Valid Features | GPU Allocated | GPU Reserved | CPU Peak RSS | Forward | Backward | Iteration | Samples/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 18,813 | 3.43 GiB | 4.12 GiB | 2.02 GiB | 1.091 s | 0.161 s | 1.283 s | 6.24 |
| 16 | 37,625 | 6.56 GiB | 7.85 GiB | 2.03 GiB | 1.977 s | 0.333 s | 2.354 s | 6.80 |

每個 BS 只量測一次合成 iteration，時間含訓練步驟與驗證，Disk I/O 計數含 Bank 初始化及結尾 flush。兩輪初始嘗試分別卡在 CUDA 工具 PATH 和測試 tracer 的 Global Modality 次序，保留對應 Logs。使用既有 Conda 工具路徑與 V6 真實次序後通過。[完整 Stress CSV](stress_test_summary.csv) · [Validation JSON](validation_summary.json)

## Pilot and Evaluation

從 LSFA_PostRehearsal 的 WSL Terminal 執行：

```bash
bash 05_v6_joint/train_pilot.sh
bash 05_v6_joint/evaluate_pilot.sh
```

第一支執行真實 Dataset 的兩個 Epoch，保存逐步 Loss／LR／組成、Exposure、Updates、Checkpoint 與 SHA256。Epoch 提交後保存 Adapter、Optimizer、GradScaler、RNG、Bank 檔案與 FIFO 指標，供中斷後從開始下一 Epoch 續跑。完整 Queue Snapshot 會使用額外本機磁碟空間。第二支於 Pilot 完成後依序跑十類，各類使用新的 PatchCore Bank，分開保存原始 I/P-AUROC、AUPRO 和 Normal-only F2 Image Metrics。完成的類別有雜湊驗證及跳過機制。

真實 Pilot 與十類 Detection Evaluation 已完成。20 Epoch Full Training 與十類 Evaluation 已完成。[正式比較計畫](full_training_protocol.md)


## Verified Pilot Results

2 Epochs，BS16／Accumulation 2，332 Iterations，166 Optimizer Updates，5,312 image-visits。Epoch Time 合計 1,496.7459 秒。Peak GPU Allocated／Reserved 7.6045／8.4844 GiB。Shared Adapter 有 24,006,400 個參數，Checkpoint SHA256 為 `f3b7d8a4a4c9a9645e9e77641ccd92665d4ea69687b5560a93a86f171b288a4a`。

| Original I-AUROC | Original P-AUROC | Original AUPRO | F2 I-AUROC |
| ---: | ---: | ---: | ---: |
| 92.840205% | 98.909927% | 95.859821% | 95.697924% |

[Training Summary](pilot/training_summary.json) · [Per-class Evaluation](evaluation/per_class.csv) · [Evaluation Macro](evaluation/macro.csv)


## 20 Epoch Full Training

從 LSFA_PostRehearsal 目錄在 VS Code WSL Terminal 執行：

```bash
bash 05_v6_joint/train_full.sh
```

Full Training 從 Seed 0 初始化，沿用 V6-Joint 的 BS16、Accumulation 2、LR 3e-4、Min LR 1e-6，以及 1 Epoch Warm-up。20 個實跑 Epoch 共 3,320 個 iterations、1,660 個計畫 Optimizer Updates。實際 AMP Updates 以訓練紀錄為準。既有 epoch driver 內的 `pilot_epochs` 欄位同時控制實跑 Epoch 和 LR horizon，Full 設定將其設為 20，並標明 `training_profile=full-20`。

輸出在 `05_v6_joint/full_training/`。若中斷，重跑同一指令從最後一個已提交的 Epoch 續跑，並驗證 Configuration 和 Checkpoint。Epoch Snapshots 會保存 Memory Banks，請預留約 100 GiB 以上本機空間，重試紀錄可能額外增加用量。已通過啟動前檢查、Pilot 目錄保護與 mock dispatch。Full Training 已完成，見下方實測紀錄。


## Verified 20 Epoch Full Training

已核對 20 個 Epoch Markers、Configuration SHA256、Source Hashes 和 Final Adapter SHA256。20 Epoch 共 3,320 iterations、1,660 次成功 Optimizer Updates、53,120 image-visits。Epoch 計時加總 16,575.653 秒（4.60 小時），3.205 samples/s。Peak GPU Allocated／Reserved 為 7.6384／8.4883 GiB，最後一個 Epoch Loss 為 25.9777。IFC Active Sample Ratio 為 99.61%。

Final Adapter SHA256：`20933efe9d4a7d1174995cbdcada20e0d6a887580f834a044c319aa248eb1620`。20 Epoch Detection Metrics 已完成，Peak CPU RSS 未量測。先前 Detection Table 屬 2 Epoch Pilot。

[訓練彙整](full_training/verified_summary.json) · [逐 Epoch CSV](full_training/epoch_summary.csv)。如需評估 Full checkpoint，從 LSFA_PostRehearsal 執行：

```bash
bash 05_v6_joint/evaluate_pilot.sh 05_v6_joint/full_training 05_v6_joint/full_evaluation
```


## Verified 20 Epoch Full Evaluation

Final Checkpoint、各類 Configuration、Source Hash 與所有輸出 SHA256 均通過。十類的 Test/Normal Validation Sample ID 及 Label 與 Pilot 一致。

| Original I-AUROC | Original P-AUROC | Original AUPRO | F2 I-AUROC |
| ---: | ---: | ---: | ---: |
| 88.288958% | 99.017104% | 95.728496% | 92.857806% |

[逐類結果](full_evaluation/per_class.csv) · [Macro](full_evaluation/macro.csv)。Step 7 使用 2 Epoch Pilot 完成相同訓練預算的 LOSS5 對照。


## 2026-12-18 補充實驗更新

歷史 per-class sampler membership 已重建，計畫 51,520 visits、1,620 update windows。Training/Evaluation 尚待本機執行，Metrics TBD。 詳見 [補充實驗紀錄](../SUPPLEMENTAL_STEP3_4_6.md#step-6--matched-budget)。

## 2026-12-19 Matched Exposure Resume

16/20 Epochs 已保存，Epoch 17 SIGSEGV。Resume preflight 與兩個相關 CPU batches 驗證通過，完整結果 TBD。詳見 [Debug Report](MATCHED_RESUME_DEBUG.md)。

## 2026-12-19 實際結果更新

Step 6 D Matched Exposure 20 Epoch 已完成並核對所有十類 Evaluation hashes。3,220 iterations、1,620 successful optimizer updates、51,520 visits，Original I/P/AUPRO 88.4123/99.1074/95.9409%，F2 I-AUROC 93.0674%。
