# Step 2 Qualitative Analysis

## Prediction provenance

- V6 的 1,197 筆 Test IDs 與 Labels 全數對上資料集 RGB、Calibration CSV 和唯一的既有 Prediction JPG，涵蓋 10 類。JPG 檔名分數與 `fused_score` 的最大絕對誤差為 4.9917 × 10⁻⁹，使用原訂 Absolute Tolerance 1e-7、Relative Tolerance 1e-6。
- 十個 V6 Checkpoint 檔案的 SHA256 與 Training Sidecar、Calibration Run Log 一致。R1 Shared Checkpoint 的 SHA256 與原始預期值及十類 Evaluation Sidecar 一致。R1 的 1,197 張 Recovered JPG 對上同一組 Dataset IDs 和 Labels，用檔名分數重算的十類 I-AUROC 均符合 Evaluation Logs 的顯示精度。R1 個別 JPG 來源由既有 Recovery、檔名分數和類別 Metrics 共同佐證，原始 Evaluation 缺少逐圖分數紀錄可供獨立核對。
- 294 筆 Normal Validation IDs 及 Labels 全數對上資料集。以原始 Calibration Parameters 重建 F2/F3 分數，並核對已匯出的 Test Scores。

[逐圖 V6 驗證](../00_inventory/V6_score_matched_predictions.csv) · [Checkpoint SHA256](../00_inventory/step2_checkpoint_verification.csv)

## Image-level Detection

各 Class、各 V6 Method 以自己的 Normal Validation P95 定義 Threshold。分數高於 Threshold 判為 Anomaly，等於 Threshold 判為 Normal。R1 採類別內 Test Score 百分位呈現排序。

| 方法 | TP | TN | FP | FN | Sensitivity | Specificity | Precision | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F0 | 670 | 233 | 16 | 278 | 70.68% | 93.57% | 97.67% | 82.01% |
| F2 | 792 | 235 | 14 | 156 | 83.54% | 94.38% | 98.26% | 90.31% |
| F3 | 791 | 232 | 17 | 157 | 83.44% | 93.17% | 97.76% | 90.09% |

相較 F0，F2 改正 139 張、改錯 15 張，F3 改正 145 張、改錯 25 張。這些變化以 Image-level Classification 衡量。

[Per-class Metrics](threshold_metrics.csv) · [逐圖分數與結果](per_image_scores.csv) · [Confusion Matrices](../09_figures/step2_confusion_matrices.png) · [Score Distributions](../09_figures/step2_score_distributions.png)

## Good Cases 與 Failure Cases

針對七個重點類別，每種 F2 結果選距 Threshold 最遠的可用樣本，另選距 Threshold 最近的樣本。F2/F3 分別對照 F0，對每類實際出現的分類轉移選取一例。Potato 另選標準化 XYZ 與 RGB 分數差最大的樣本。65 筆選例包含 49 個 Unique Samples，同一 Sample 可以呈現多種分類結果。

| Sample | 觀察 |
| --- | --- |
| [Bagel combined/003](../09_figures/step2_cases/bagel_combined_003.png) | F0、F2、F3 均為 TP。 |
| [Cookie combined/010](../09_figures/step2_cases/cookie_combined_010.png) | 兩張原始 JPG 的局部熱點與兩處 GT 大致對應，周圍也有較廣的高反應。 |
| [Carrot hole/004](../09_figures/step2_cases/carrot_hole_004.png) | F0 漏判，F2 和 F3 都判為 TP。 |
| [Potato cut/011](../09_figures/step2_cases/potato_cut_011.png) | F2 的 XYZ/RGB 標準化分數絕對差為 10.72，是 Potato Test 中最大的一例。現有證據屬 Image-level Modality Imbalance。 |
| [Tire cut/004](../09_figures/step2_cases/tire_cut_004.png) | F0、F2、F3 均為 FN。 |
| [Foam cut/016](../09_figures/step2_cases/foam_cut_016.png) | GT 為一處小缺陷，兩張原始 JPG 的高反應覆蓋物體大範圍。這是目視 Localization 案例。 |
| [Cable Gland hole/020](../09_figures/step2_cases/cable_gland_hole_020.png) | F0 與 F2 判為 TP，F3 變為 FN。 |
| [Cable Gland bent/006](../09_figures/step2_cases/cable_gland_bent_006.png) | 接近 F2 Threshold，F0 和 F3 漏判，F2 判為 TP。 |

[Good Cases](good_cases.csv) · [Failure Cases](failure_cases.csv) · [完整案例與圖檔索引](selected_cases.csv)

原始 JPG 各自保留 Colorbar，顏色用於辨識各圖的空間分布。Cookie 與 Foam 的描述為目視觀察。Pixel-level Calibration 及逐模態 Raw Maps 仍待驗證。

## Step 2.18 Raw-map Pilot

既有 JPG 只有融合後的視覺化，需要重建 Memory Bank 才能輸出原始 RGB、XYZ、Fused Maps。Pilot 採用 V6 Bagel 和 Potato Checkpoints，重用原 Calibration Inference，在 Normal Validation Pixels 上固定各類別、各 Map 的 P1–P99 顏色範圍。選定 Test Sample 的 ID、Label 和分數與既有 Calibration CSV 相符後才輸出 NPZ、JSON 和 Overlay PNG。

### Source Audit 與 CPU Tests

- `evaluate_v6_calibration.py` 先透過 `M3DM.fit` 建立 Memory Bank 及 Late Fusion，再對 Normal Validation 和 Test 呼叫 `predict`。Exporter 使用相同設定和 Checkpoint，且只對指定 Test Samples 輸出結果。重建後的 Normal Validation 必須完整對上既有 Sample IDs、Labels 和 XYZ／RGB／Fused Scores，才會設定顏色範圍。
- `DoubleRGBPointFeatures.predict` 呼叫 `Features.compute_s_s_map`。Exporter 從 `compute_single_s_s_map` 擷取 Gaussian Blur 後、RGB 乘上 0.1 及 SVM Fusion 前的 XYZ／RGB Maps，並從 `predictions` 取出 SVM Fusion 後的 Map。暫時 Hook 僅作用於 exporter 建立的實例，保留原函式回傳值。GT 和 Depth 沿用同一個 224×224 Loader 像素格。
- 絕對路徑的 `LSFA_4090` Python 已通過 CPU Tests。用 Bagel `combined/003`、Potato `cut/011` 及各類一個真實 Normal Validation Sample 測 Loader，配合合成 Predictor 驗證 Hook、Map 和 Mask/Depth 對齊、錯誤分數及 Label 拒絕、NPZ／JSON／PNG 序列化。CPU 測試未初始化 GPU 模型。
- Bagel `combined/003` 已在 VS Code WSL Terminal 完成 GPU Pilot。RGB／XYZ／Fused Image-level Scores 分別為 16.155436、1.752648、4.227546，皆在既定 Tolerance 內對上 Calibration CSV。輸出的 ID、Label、Checkpoint SHA256、224×224 Raw Maps、GT、Depth 和 PNG 均通過完整性檢查。 [Bagel Overlay](raw_maps/bagel/combined_003.png)
- Potato `cut/011` 已完成 GPU Pilot。RGB／XYZ／Fused Image-level Scores 為 3.622170、0.589634、0.272051，皆在既定 Tolerance 內對上 Calibration CSV。ID、Label、Checkpoint SHA256、224×224 Raw Maps、GT、Depth 和 PNG 通過完整性檢查。 [Potato Overlay](raw_maps/potato/cut_011.png)

兩個樣本的 Raw Map 平均分數如下。GT 外包含其餘全部像素及背景。

| Sample | GT 像素數 | RGB GT 內／外 | XYZ GT 內／外 | Fused GT 內／外 |
| --- | ---: | ---: | ---: | ---: |
| Bagel combined/003 | 847 | 24.521／14.902 | 1.628／0.317 | 6.383／3.629 |
| Potato cut/011 | 247 | 6.658／4.347 | 0.616／0.071 | 0.533／0.324 |

兩個樣本的 GT 內平均分數均高於 GT 外。各欄使用該 Map 原始單位。這是兩個 Pilot 樣本的描述性結果，Pixel-level Calibration 仍待獨立驗證。
