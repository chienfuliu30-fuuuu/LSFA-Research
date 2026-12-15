# Step 7 — Controlled Loss Ablation 實驗計畫

## 共同實驗條件

沿用已驗證的 2 Epoch V6-Joint Pilot 作為 LOSS5。所有需訓練的組別從 Seed 0 的相同 Adapter 初始權重開始，固定 Dataset、Sample Order、BS16、Accumulation 2、AdamW、166 個 Scheduler Windows、1 Epoch Warm-up、AMP、SDPA、Chunked CLC/IFC 及 Class-specific DiskQueues。20 Epoch Full Training 有不同 LR Horizon 和 Data Exposure，作為 Step 6 的正式比較 checkpoint。

| 組別 | Parent | Loss 設定／比較 |
| --- | --- | --- |
| LOSS0 | — | No Adapter，Inference-only 對照 |
| LOSS1 | LOSS0 | 訓練 Local CLC Adapter；比較包含加入 Adapter 的效果 |
| LOSS2 | LOSS1 | 加入 Global CLC |
| LOSS3 | LOSS2 | 加入 Local IFC |
| LOSS4 | LOSS3 | 加入 Global IFC |
| LOSS5 | LOSS4 | 加入 Rotation；重用原 V6-Joint 2 Epoch Pilot |
| LOSS6 | LOSS4 | 保留 Local／Global IFC，移除 CLC；整體 objective family 對照 |

比較先報 Original Fusion 的 I-AUROC、P-AUROC、AUPRO，再另報各類用自己 Normal Validation 擬合的 F2 I-AUROC。固定 Original Normalization、Coreset 與 Fusion 流程。每類與 Macro 都記錄相對 Parent delta。LOSS6 的空 Bank 視窗跳過 Optimizer Update，實際成功 Updates 與 IFC Active Ratio 隨表揭露。Train Loss 的組成因組別而異，Detection Metrics 是跨組主要比較依據。

## 執行順序

1. LOSS0 十類 Evaluation。
2. LOSS1／2／3／4／6 依序 Training，核對初始權重 SHA256、Exposure、實際 Optimizer Updates、Loss Curves、GPU／CPU 資源。
3. 評估所有新 Adapter，沿用 LOSS5 的既有評估。比較各組原始指標、F2、資源用量與採樣的 Feature Diagnostics。
4. 待兩個 Epoch 結果齊全後，再決定是否要另做 20 Epoch Loss Ablation。若進行，候選組沿用同一 20 Epoch 設定及新的共同實驗紀錄。

從 LSFA_PostRehearsal 在 WSL 執行：

```bash
bash 06_loss_ablation/evaluate_all_loss.sh LOSS0
bash 06_loss_ablation/train_all_loss.sh
bash 06_loss_ablation/evaluate_all_loss.sh
```

結果表在 `06_loss_ablation/loss_summary.csv` 與 `evaluation_per_class.csv`。各組現況見 [PROGRESS.md](../PROGRESS.md)。
