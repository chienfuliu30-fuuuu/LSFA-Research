# Step 8 前的實驗完成狀態（2026-12-18）

## 核心成果

- Step 1：Inventory 已有 1,197 筆 V6 與 R1 recovered IDs。
- Step 2.15–2.19：逐圖 V6 score matching、Case Selection、Figures 與 Bagel/Potato Raw-map Pilots 已完成。R1 保留 Ranking-based Analysis，缺獨立原始逐圖 score 和 Normal Validation 分數。
- Step 3：BS2/4/8/16、Tile 512/1024/2048/4096、FP32/AMP 的 26 組合成 Benchmark 與 104 次量測已完成。AMP 寫回後四組 SGD 相對 Delta 超過 2% 的結果仍記錄為 ABOVE_REL_TOL。
- Step 4：MEM0–MEM5 的 BS2 Controlled Training、60 筆逐類 Detection Results 及 Checkpoint 核對通過。完整 BS2 Profile 包含 IFC Active。
- Step 5：INF0–INF7 所規劃的 Image-level／Pixel-level 比較已完成。INF1/2/7 共 30 個類別執行的 Configuration、Checkpoint、輸出 Hash 重新通過驗證。
- Step 6：V6-Joint 2 Epoch Pilot 和 20 Epoch Full Training，兩者 Checkpoint 與各十類 Evaluation 都通過核對。
- Step 7：固定 2 Epoch 預算的 LOSS0–6 共 70 組類別結果重新通過驗證，六組 Training 有相同實際 LR／Feature histogram。LOSS6 更新 161 次，其餘有訓練組為 166 次。

## 尚有缺項或研究延伸

| 項目 | 現況 | 優先順序 |
| --- | --- | --- |
| Step 3 真實 Feature Count 對應 CLC Benchmark | 早期系統 Benchmark 採合成 Features；Step 6 已記錄平均 10,411.61、最大 15,155（Pilot）及 16,089（Full），尚未以實測批次重新執行 Dense/Chunked 對照 | 補充 Memory/Runtime 論證時優先 |
| Step 4 BS8 Component Pilot | 現有 Controlled MEM0–MEM5 Training 全部 BS2；BS8 尚未全六組做同條件比較 | 大批次 Scaling 的延伸 |
| Step 6 Matched Sample Exposure | Per-class 20 Epoch 名義 exposure 51,520，Joint 53,120；C 的總計畫更新數一致（1,660），D 的逐 Sample ID matched exposure 尚未執行 | 要隔離 Shared Adapter 對樣本曝光的影響時進行 |
| Step 7 診斷欄位 | LOSS5 未保存 CPU RSS、獨立 IFC 子項與採樣的 cosine/NN/variance；LOSS0 無訓練資料 | 報告保留 TBD 或 N/A；補測用凍結權重的診斷 |
| Class-restricted CLC | 候選 Ablation 尚未實施 | 若要驗證跨類 Negative Pairs 或降低 Joint Training 漏判，另開共同設定實驗 |
| Feature Visualization | LOSS3 誤判統計、分數重疊圖及 Cable Gland thread 的 TP/FN/TN/FP 熱力圖已完成。真實 Feature PCA 和 Cookie 對照熱力圖尚未找到產物 | Qualitative 說明延伸 |
| R1 Normal Validation | 原計畫允許 ranking-based analysis；若要做固定 P95 分類，需要額外取得 R1 Normal Validation 分數 | 要比較跨模型 threshold metrics 時才補 |
| Multi-seed／Held-out | 原 Step 9 計畫項目尚未執行 | 最終評估階段 |

## Step 8 起點

前七階段的主要實驗已齊。Step 8 可使用現有 LOSS3、LOSS1、V6-Joint 和 R2/H 結果設計小規模 Fine-tuning，但既有 Test AUROC 已參與探索性比較。需先定義 Development Protocol，利用 Normal Validation（若另有合成異常須標示）篩選 LR/Epochs，最後統一用相同原始 Inference 和獨立 F2 結果評估。


## 2026-12-18 補充實驗更新

補充更新：Step 3 Observed Count Benchmark 已完成；Step 4 BS8 六組合成短測已完成，真實資料 Pilot TBD；Step 6 D 計畫及 CPU 驗證完成，Training/Evaluation TBD。C 歷史成功 AMP steps TBD。 詳見 [補充實驗紀錄](SUPPLEMENTAL_STEP3_4_6.md)。
