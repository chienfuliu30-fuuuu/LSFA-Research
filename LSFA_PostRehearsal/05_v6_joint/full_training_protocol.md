# Step 6.6 正式比較計畫

以相同 Backbone、Loss、Adapter Architecture、Seed、Optimizer 與相同原始 PatchCore Inference 比較。先保存 F0 的 I-AUROC、P-AUROC、AUPRO，再獨立報告使用各自 Normal Validation 擬合的 F2 Image-level 結果。比較時同時列出使用的 Checkpoint、總時間、峰值記憶體、Optimizer Updates、Data Exposure、權重個數及實際檔案容量。

| 比較 | 設定 | 預計 schedule 與 exposure |
| --- | --- | --- |
| A | 已有 V6 Per-class，20 Epochs/Class | BS16/Accum2/drop_last，實測 3,220 Iterations。按 class epoch 尾端 flush，計畫總 Updates 1,660。名義 Exposure 51,520 image-visits。十個各自 Warm-up 和 Cosine Schedule。 |
| B | V6-Joint 20 Epochs/All Classes | BS16/Accum2，166 Iterations、83 Updates／Epoch，20 Epochs 為 3,320 Iterations、1,660 計畫 Updates、53,120 image-visits。單一 Shared Schedule。 |
| C | Matched Optimizer Update Budget | A 與 B 的名義總 Updates 相同，實測 AMP 可能跳步。先記錄實際 Updates，再用相同成功 update budget 的 Checkpoint 比較。A 的更新分散在十個 Adapter，B 的更新累積在單一 Adapter。若要比對每一參數的 LR 軌跡，需另定 Schedule。 |
| D | Matched Data Exposure | 每個 Epoch 重建 A 各類 Sampler 的實際保留樣本清單，再以固定 Seed 混合相同 Sample IDs 給 Joint。共 2,576 visits／Epoch，Joint 的跨類樣本分組仍不同。實測 Updates 和 LR Schedule 另報。 |

CLC 中，A 的負對只在同類，B/C/D 的 Joint Batch 允許跨類。IFC 和 PatchCore Banks 各自按類別隔離。純粹隔離 CLC 負例來源，需要另做 Shared Adapter 下 Class-restricted CLC。R1 與 V6-Joint 同時涉及 Optimizer/Schedule、Loss 路徑與 Memory Optimizations，僅做歷史對照。20 Epoch Training 未啟動。


## 2026-12-18 補充實驗更新

A、B 已完成。C 的名義更新數已核對，A 的成功 AMP steps 無紀錄。D 已完成 CPU sampler 驗證，長時間 Training 待執行。 詳見 [補充實驗紀錄](../SUPPLEMENTAL_STEP3_4_6.md#step-6--matched-budget)。
