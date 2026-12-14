# Step 5 — Fixed-Adapter Inference Ablation

## Source Audit

[V6 Inference](../../LSFA/PatchCore/feature_extractors/features_double_lib.py) 的原始 Normalization 讓 RGB 與 XYZ 共用 XYZ Mean 和 RGB Std。Independent Normalization 改成各自計算 Mean／Std。原始 RGB Coreset 取 XYZ 已縮減 Bank 的約 10%；Independent Coreset 將 RGB Count 改成原始 RGB Bank 的約 10%。兩者都會改變 Bank 和 Nearest-neighbor Search，因此 INF1、INF2 各自以 INF0 為 Parent，且每次只開啟一個 Flag。既有 A2/A3 使用 V4 checkpoint，與這組 V6 固定 Adapter 對照的設定不同。

原始 Image SVM 的輸入為 XYZ Score 和 0.1 × RGB Score。Segmentation SVM 有自己的係數和 Pixel Maps。兩者的 Calibration 與評估分開執行。[Configuration Matrix](configurations.csv)

## Image-level Results

沿用已驗證的十類 V6 Checkpoint Lineage，交叉核對 Calibration Run Log、Score Diagnostics、Checkpoint Sidecar 和 Step 2 Manifest。覆蓋 294 張 Normal Validation 與 1,197 張 Test。逐類核對原始 SVM 的兩個係數和 F0 的 affine 關係，重新計算 F2/F3 並與原 CSV 比對。每組、每類的分類界線使用該組自己的 Normal Validation P95。

| Variant | Parent | 唯一變更 | Macro I-AUROC | Δ vs Parent | FP | FN |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| INF0 | — | Original SVM | 92.66% | — | 16 | 278 |
| INF3 | INF0 | 固定 SVM 係數，RGB input multiplier 0.1 → 1 | 87.09% | −5.57 pp | 19 | 378 |
| INF4 | INF3 | 對未縮放的兩模態分數改用 Equal Weights | 90.45% | +3.36 pp | 17 | 326 |
| INF5 | INF4 | 保持 Equal Weights，加入 Normal-only Z-score | 95.93% | +5.48 pp | 14 | 156 |
| INF6 | INF4 | 保持 Equal Weights，加入 Normal-only Median/MAD | 95.63% | +5.18 pp | 17 | 157 |

INF5 比 INF0 高 3.27 pp，INF6 高 2.97 pp。Cable Gland 的 INF5／INF6 分別比 INF0 低約 3.12／6.13 pp，顯示 Macro 平均提升與類別退步同時出現。CSV 保留逐圖 Sample ID、Threshold 與相對 Parent 的誤判轉移。INF3 是凍結 SVM 的 Counterfactual Score Replay，結果對應原融合器直接吃不同 RGB 尺度的情境。

[Summary](image_summary.csv) · [Per-class Metrics](image_per_class.csv) · [Failure/Improvement Sample IDs](image_threshold_changes.csv) · [Macro Figure](image_macro_auroc.png) · [Per-class Delta Figure](image_per_class_delta.png) · [Log](image_analysis.log)

## Pixel-level Results

INF0 的歷史原始融合 Map 為 **P-AUROC 98.95%、AUPRO 95.67%**（十類 Metrics Log 顯示精度）。既有 JPG 為個別色階的渲染，Step 2 的兩組 Raw Maps 只有 Test Samples，而且未保存 Normal Validation Pixels。INF7 需要獨立取得 Normal Validation Raw RGB／XYZ Maps，建立逐類的 Pixel Z-score。腳本保留 Segmentation SVM 的有效模態係數，用同一批 Test Raw Maps 比較原融合與 Pixel Z-score 融合。輸出獨立 P-AUROC、AUPRO（FPR ≤ 0.3）和配對 Heatmap，並以已存 Image Scores 作重新建 Bank 的一致性檢查。

CPU Smoke Test 已驗證正常像素統計、轉換、Pixel ROC-AUC 與 AUPRO 計算。INF7 已完成 Bagel 和 Potato Pilot，其餘八類亦已完成。Image-level 所有改善皆使用 Image-level 分數衡量。

[INF0 Pixel Metrics](pixel_historical_baseline.csv) · [Baseline Figure](pixel_historical_baseline.png) · [Smoke Log](pixel_smoke.log)

## V6 Inference 執行紀錄

INF1、INF2 與 INF7 的十類 Inference 均已完成。每個命令會重新建立指定類別的一組 Memory Bank、輸出該組 Metrics、Heatmap 與獨立 Log。從 LSFA_PostRehearsal 的 WSL Terminal 先做一個類別：

```bash
bash 04_inference_ablation/run_inference_ablation.sh INF1 potato
bash 04_inference_ablation/run_inference_ablation.sh INF2 potato
bash 04_inference_ablation/run_inference_ablation.sh INF7 potato
```

已完成的 Image-level Score Replay 不需要 GPU 或重新 Inference。

## Resume Audit 與 WSL 執行

既有 INF0／INF3／INF4／INF5／INF6 的 Parent、Score Definition、Source CSV SHA256、Checkpoint Lineage 和 Sample Coverage 已交叉驗證。檢查 7,455 筆已保存分數（五組 × 1,491 張），未重跑 Inference。圖表與原始結果保留。

| 組別 | Parent | Macro I-AUROC | Δ vs Parent | Δ vs INF0 |
| --- | --- | ---: | ---: | ---: |
| INF0 | — | 92.66% | — | — |
| INF1 | INF0 | 92.82% | +0.16 pp | +0.16 pp |
| INF2 | INF0 | 94.73% | +2.08 pp | +2.08 pp |
| INF3 | INF0 | 87.09% | −5.57 pp | −5.57 pp |
| INF4 | INF3 | 90.45% | +3.36 pp | −2.21 pp |
| INF5 | INF4 | 95.93% | +5.48 pp | +3.27 pp |
| INF6 | INF4 | 95.63% | +5.18 pp | +2.97 pp |
| INF7 | INF0-paired | — | — | — |

INF7 是 Pixel-only 比較，十類 Macro P-AUROC／AUPRO 見結尾。Runner 會在同一次 INF7 推論產出 paired INF0，逐 ID 比對 Normal Validation 和 Test Image Scores，保留原有離線 Image-level 成果。每類分別以 Normal Validation Pixels 的 Mean ± 3σ 為固定色階，每張 Test 都保存原 RGB、GT、RGB/XYZ/Fused/Calibrated Maps 的 NPZ，以及 Sample ID 和 Checkpoint SHA256。案例由異常樣本的 per-image Pixel AUC 差排序，取最大正值及最小負值作 Good／Failure Before/After Figures。沒有該方向的例子時，案例表保留實際結果。

INF1 使用原 Coreset 和 Fusion Policy，只切換 Normalization。INF2 的 Parent 同為 INF0，保持原 Normalization 和 Fusion Policy，僅將 RGB Coreset Count 的分母改為原始 RGB Bank Rows。變更後均按原流程重建 Bank 並重新 fit Late Fusion。每類輸出實際 XYZ/RGB Rows、Peak GPU Allocated、Peak CPU RSS、Bank Fit 和 Evaluation 秒數。Evaluation 時間包含分數、圖檔及指標產出，INF7 另含 Raw Map 匯出。

CPU Tests 通過，包含像素統計、ROC-AUC/AUPRO、Bagel/Potato NPZ Round-trip、兩種案例圖版型和 Resume 資料遭修改時的拒絕行為。短 GPU Smoke 以真實 Bagel Normal Validation Loader 核對 Production Imports、CUDA Tensor 路徑及 Pixel Transform，未建立 Bank 或啟動完整 Evaluation。

從 LSFA_PostRehearsal 目錄先跑兩個 INF7 Pilot，腳本依序啟動：

```bash
bash 04_inference_ablation/run_inference_ablation.sh INF7 bagel &&
bash 04_inference_ablation/run_inference_ablation.sh INF7 potato
```

INF1／INF2 可依序執行：

```bash
for variant in INF1 INF2; do
  for category in bagel cable_gland carrot cookie dowel foam peach potato rope tire; do
    bash 04_inference_ablation/run_inference_ablation.sh "$variant" "$category" || exit 1
  done
done
```

兩個 Pilot 的結果核對後，可對同一類別清單執行 INF7；已驗證完成的類別會跳過。每次執行保存獨立 Log，驗證 Checkpoint SHA256、Configuration SHA256 和輸出 SHA256。未完成或已變更的輸出需用 `--retry` 保留舊資料並重跑該類。成功後彙整：

```bash
conda run --no-capture-output -n LSFA_4090 python 04_inference_ablation/summarize.py
```

[合併 Summary](inference_ablation_summary.csv) · [Image Per Class](image_per_class.csv) · [Pixel Per Class](pixel_per_class.csv) · [Computational Efficiency](computational_efficiency.csv) · [CPU Artifact Test](artifact_cpu.log) · [GPU Smoke](gpu_smoke.log)


## 已驗證的 INF7 Pilot

| 類別 | P-AUROC 原始 → INF7 | AUPRO 原始 → INF7 | Normal / Test |
| --- | ---: | ---: | ---: |
| Bagel | 99.52% → 99.69% | 97.50% → 98.03% | 22 / 110 |
| Potato | 99.39% → 99.91% | 96.71% → 98.33% | 33 / 114 |

兩組均通過 Configuration、輸出 SHA256、Checkpoint、Sample ID 和原始 Image Scores 的核對。279 份 Raw NPZ 的 ID、SHA256 與 Map Shape 一致。兩個 Pilot 的配對增幅屬各類結果，十類 Macro 見下表。


## 十類完整 Evaluation

| 組別 | Macro I-AUROC | Macro P-AUROC | Macro AUPRO |
| --- | ---: | ---: | ---: |
| INF1 | 92.82% | 99.12% | 96.58% |
| INF2 | 94.73% | 99.33% | 97.02% |
| INF7 | — | 99.24% | 96.85% |

INF7 相對同次 Inference 的 paired INF0，P-AUROC 提升 0.29 pp、AUPRO 提升 1.17 pp。Image-level 分數沿用原結果。已驗證全部 30 組類別執行的 Configuration、Adapter Hash 與輸出完整性。

公開資料包含 Metrics、案例索引、參數和效率表。含 Dataset RGB／GT 的案例圖與 Raw NPZ 保留在本機。
