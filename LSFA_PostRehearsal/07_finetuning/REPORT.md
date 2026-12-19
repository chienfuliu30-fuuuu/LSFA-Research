# Step 8 — Fine-tuning Development Protocol

## Scope

沿用 Step 7 的 LOSS3（Local CLC + Global CLC + Local IFC），固定 Adapter Architecture、Backbone、Loss Flags、Seed 0、BS16、Accumulation 2、AMP、SDPA、CLC tile 2048、IFC chunk 4096、class-specific DiskQueue、相同 Development Sampler。以已驗證的 LOSS3 checkpoint（SHA256 2da3d672836c1d7b1248a949fb0827b2f0b9077037db7f513f56c3604305544e）初始化每個候選，建立新的 Optimizer、GradScaler、Queue，維持同一訓練設定。既有 R2-C LR 3e-4 與 H1 LR 1e-4 的歷史數據作為候選設計參考。LOSS3 的選擇受既有 Test Results 影響，故屬 Exploratory Development。

## Candidate protocol

- Stage A：Bagel、Potato、Tire、Foam，2 Epoch，各 LR 5e-5、1e-4、3e-4、6e-4。共 990 eligible IDs，每個 Epoch 976 visits、61 iterations、31 planned update windows（含 tail）。
- Stage B：依下述 Normal Validation criterion 選擇 Stage A LR，再比較 5／10／20 Epoch。每個 candidate 獨立從同一 LOSS3 checkpoint 開始；LR schedule horizon 等於該 candidate 的 Epoch 數，故 Epoch 比較同時包含不同 Cosine Horizon，列明此差異。
- Stage C：固定選定 LR/Epochs，從 LOSS3 原始 checkpoint 重新進行十類 Fine-tuning（166 iterations/epoch）。再執行十類 Original Inference 與獨立 F2。保留 V6、R1、LOSS3、V6-Joint Pilot／Full 原始結果作為對照。

## Development selection

每個候選重建 Original RGB/XYZ PatchCore Banks，僅載入 Normal Validation。按 sample_id 排序，偶數位置擬合 F2 與 P95，奇數位置檢查 exceedance。固定 macro mean absolute deviation from 5% false-positive rate 為目標（越小越佳），同分時優先較低 LR、較短 Epoch。樣本數較小，指標僅衡量 Normal Score Threshold Stability，無法衡量 Anomaly Detection 能力。最終 Test AUROC 不用於 LR/Epoch 選擇。Parent LOSS3 使用既有 normal validation CSV 的 criterion 已實測 0.128003（見 development/parent_LOSS3）。目前未使用 Synthetic Anomalies。

## Validation

CPU 檢查 Parent checkpoint/config hash、四類及十類 sampler coverage、每個 Epoch deterministic indices、shell syntax、既有 CSV F2 criterion、Evaluation CLI 完成。新 Training GPU Smoke 和實際 Development runs TBD；已有 Step 7 LOSS3 GPU functional validation，沿用相同模型與 epoch driver。尚未啟動任何 Fine-tuning。

## Local commands

確認 Windows 實體磁碟可用空間後，在研究目錄執行單個 2 Epoch pilot。

```bash
conda activate LSFA_4090
bash 07_finetuning/train_finetune.sh --lr 0.0001 --epochs 2
bash 07_finetuning/evaluate_development.sh lr0.0001_ep2
```

其餘 LR 依序以相同命令替換 LR，輸出獨立目錄；選定 LR 後可用 --epochs 5、10、20。完成 Development 後，使用 --all-classes 與已選定 LR/Epochs 進行正式十類 Fine-tuning，使用 Step 6 evaluate_pilot.sh 指向 final_training 的對應目錄。既有 checkpoints 不覆蓋。新 Metrics 皆 TBD。
