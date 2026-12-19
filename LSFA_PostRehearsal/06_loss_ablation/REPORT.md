# Step 7 — Controlled Loss Function Ablation

## Step 6 實測基準

1 個 Adapter、24,006,400 參數。BS16／Accumulation 2，共兩個 Epoch、332 iterations、166 Optimizer Updates、5,312 image-visits。Epoch Time 共 1,496.7459 秒，峰值 GPU Allocated／Reserved 為 7.6045／8.4844 GiB。Original I-AUROC／P-AUROC／AUPRO 為 92.840205%／98.909927%／95.859821%；F2 I-AUROC 95.697924%。Configuration、Adapter、來源、Epoch Markers、十類 Evaluation Hash 及 Macro Mean 均核對通過。Step 6 另有 20 Epoch Training 與十類 Evaluation 完成產物。

[Baseline Snapshot](baseline.json) · [Loss Source Audit](loss_source_audit.md) · [Configurations](configurations.json)

## Validation

CPU Tests 確認旗標、FIFO、Disabled IFC 查詢不進入梯度圖、Disabled CLC Heads 無梯度、無有效 IFC 時不產生 Loss Graph。RTX 4090 短測通過 LOSS1–LOSS6，使用原 V6 Blocks、兩類合成 batch 與縮短的 Bank eligibility threshold，驗證有效反傳。LOSS6 空窗口不更新，混合窗口仍完成一次 AMP Step。LOSS5 的 Full Loss 走未修改的 V6 Forward，沿用 Step 6 Training 與 Evaluation。LOSS0 採原 Inference 的 disable_adapter 分支，只有 Evaluation。短測數值不列入 Detection Metrics。

[Validation Summary](validation_summary.json) · [Actual Feature Statistics](actual_feature_statistics.csv) · [Loss Summary](loss_summary.csv)

332 個實際 Iterations 的平均／最大 Valid Features 為 10,411.61／15,155。Local 跨類負對比例逐步平均為 80.61%。Global 有負對的 322 步平均為 89.16%。Class-restricted CLC 是候選實驗，尚未啟動。

## Local WSL Commands

從 LSFA_PostRehearsal 執行：

```bash
bash 06_loss_ablation/train_all_loss.sh
bash 06_loss_ablation/evaluate_all_loss.sh
```

Training 依序跑 LOSS1、2、3、4、6。腳本接受單組名稱。續跑沿用 Step 6 epoch-boundary Resume，含 DiskQueue Snapshot。完整 Training 已驗證的 run 會跳過。Evaluation 跑 LOSS0 和各新 Checkpoint，每組使用相同原始 PatchCore Pipeline，不啟用 INF2。Original Fusion 和 F2 Image-level 結果分欄保存，已驗證的類別可跳過。LOSS5 只讀取已驗證的既有產物。每組保留逐步 Loss/LR CSV、Eval Log、Score CSV、Checkpoint Hash 與 Metrics。目前 LOSS1–4／6 的 Training 和 LOSS0–6 的十類 Evaluation 均已完成。


## 2026-12-17 完成結果

五組新訓練的 Source Hash、Configuration 與 Checkpoint 通過核對。LOSS0–6 共 70 筆類別結果通過輸出驗證，包含 Step 6 沿用的 LOSS5 十類。

| 版本 | Original I-AUROC | Original P-AUROC | Original AUPRO | F2 I-AUROC |
| --- | ---: | ---: | ---: | ---: |
| LOSS0 | 92.90% | 99.02% | 95.65% | 95.49% |
| LOSS1 | 92.86% | 99.35% | 96.88% | 93.97% |
| LOSS2 | 93.03% | 99.31% | 96.74% | 94.49% |
| LOSS3 | 93.48% | 99.11% | 96.12% | 95.98% |
| LOSS4 | 93.21% | 98.98% | 95.90% | 95.89% |
| LOSS5 | 92.84% | 98.91% | 95.86% | 95.70% |
| LOSS6 | 93.19% | 99.00% | 95.90% | 95.70% |


LOSS3 的 Original I-AUROC 與 F2 I-AUROC 在本次最高。LOSS1 的 Original P-AUROC 與 AUPRO 最高。LOSS6 實際更新 161 次，其他有訓練的組別為 166 次。結果屬此 2 Epoch Controlled Protocol，20 Epoch Joint Full Checkpoint 的 Detection Evaluation 已完成，詳見 Step 6 報告。

現有 LSFA_4090 環境可以透過 `bash 06_loss_ablation/setup_step7.sh` 核對 Python、PyTorch、CUDA build、依賴、Toolkit 路徑、資料集與 LOSS5 來源。


## 共同設定完整性核對

六個 Training 版本的 Source Hash、共同 Configuration、逐 Epoch Exposure、332 步 LR、Valid Feature Counts 和逐類 histogram 全部一致。五個新訓練版本的 Initial Weights Hash 完全相同。LOSS5 的原始 Seed 與初始化來源通過核對，其首次初始化的 Hash 未保存。原始逐步樣本順序未單獨保存，histogram 與固定 Sampler 設定提供比對依據。所有七組十類 Evaluation 使用一致的 Sample IDs、Labels、原始 Normalization/Coreset/Fusion；各組獨立 Normal Validation F2。

相對 Parent，LOSS2→LOSS3 加 Local IFC 後 Original I-AUROC 增加 0.45 pp、F2 I-AUROC 增加 1.48 pp。LOSS3→LOSS4 加 Global IFC 後 Original I-AUROC 減少 0.27 pp。LOSS4→LOSS5 加 Rotation 後 Original I-AUROC 減少 0.37 pp。這些是已實測的 2 Epoch 組合與 Seed 0 差異。

[完整核對 JSON](controlled_protocol_verification.json) · [Parent 差值表](controlled_parent_deltas.csv)
