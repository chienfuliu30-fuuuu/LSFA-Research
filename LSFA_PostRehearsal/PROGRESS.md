# LSFA Post-Rehearsal 實驗進度

更新日期：2026-12-18（Asia/Taipei）

## 目前狀態

- **Step 1 Inventory 已完成（依既有紀錄）**。兩個 Prediction Map 目錄各涵蓋 1,197 個 Unique Test Image IDs，並混有不同 Model Versions。既有檔案數為 `LSFA/PatchCore/pred_maps` 15,994 張及 `LSFA_REPRO_R1/PatchCore/pred_maps` 6,480 張。檔名形如 `[AnomalyScore]_000.png.jpg`，解析分數前需移除中括號。
- **Step 2.15 完成**。1,197/1,197 筆 V6 JPG 唯一對上 Calibration Scores、Dataset Sample IDs 及 Labels，最大分數誤差 4.9917 × 10⁻⁹。十組 V6 與一組 R1 Checkpoint SHA256 均通過。R1 1,197 筆 Recovered JPG 通過 ID／Label 檢查，十類重算 I-AUROC 與原 Evaluation Logs 的顯示精度一致。R1 逐圖分數缺少可供獨立核對的原始 Evaluation 紀錄。
- **Step 2.16–2.17 完成**。核對 294 筆 Normal Validation IDs。以 Class-specific P95 分類，F0/F2/F3 的 FN 為 278/156/157，FP 為 16/14/17。輸出 Good Cases 34 筆、Failure Cases 23 筆、完整選例 65 筆及 49 張配對案例圖，另有 Score Distribution 和 Confusion Matrix 圖表。R1 採 Ranking-based Analysis。
- **Step 2.18 完成**。Bagel `combined/003` 和 Potato `cut/011` 的 GPU Pilot 均已驗證。NPZ／JSON／PNG 完整，Sample ID、Label、Checkpoint SHA256 和 RGB／XYZ／Fused Scores 均通過，Raw Maps 為 224×224。
- **Step 2.19 完成**。[Qualitative Report](01_qualitative/REPORT.md) 已收錄兩組 Raw-map Overlays 和 GT 內外的描述性分數。研究停在 Step 2，Step 3 尚未啟動。
- **Resume Integrity Check 通過**。核對 Step 2.15–2.17 的 1,197 筆跨表 Sample IDs、20 筆 Checkpoint 紀錄（11 個唯一 SHA256）、33 組 Confusion 統計、65 筆選例以及 51 張 PNG。沿用已完成的實驗與產物。
- 工作區未找到獨立的 `EXPERIMENT_PLAN.md`，本次依 `AGENTS.md` 和本文件的 Step 2 規劃執行。

### 資料與產物

下列路徑以 Workspace 為起點。

| 項目 | 路徑 |
| --- | --- |
| V6 provisional manifest | `LSFA_PostRehearsal/00_inventory/V6_provisional_predictions.csv` |
| V6 candidate manifest | `LSFA_PostRehearsal/00_inventory/v6_candidate_predictions.csv` |
| R1 recovered manifest | `LSFA_PostRehearsal/00_inventory/R1_recovered_predictions.csv` |
| R1 Evaluation Run | `LSFA_REPRO_R1/PatchCore/experiments/r1_evaluation/20261203_205056` |
| R1 Checkpoint | `LSFA_REPRO_R1/Adaptation/experiments/r1_final/20261203_205056/final_checkpoint.pkl` |
| V6 Checkpoints | `LSFA/Adaptation/experiments/v6_convergence/{class}/final_checkpoint.pkl` |
| V6 Calibration | `LSFA/PatchCore/experiments/v6_calibration/`，每類含 `test_scores.csv`、`validation_scores.csv`、`calibration_parameters.json`，根目錄含 `all_classes_metrics.csv` |

R1 預期 SHA256 為 `42a193d18fcd64e76380c0e2ceb7eaaed80e9a93b404f15a171bd545fe4edfa8`。

資料集為 MVTec 3D-AD，共 10 類、2,656 筆 Training、294 筆 Normal Validation、1,197 筆 Test。Backbones 為 DINO ViT-B/8（RGB）與 Point-MAE（XYZ）。`LSFA` 保存 V1–V6，`LSFA_REPRO_R1` 保存 R1、R2、H Series，`LSFA_OFFICIAL` 保存 Original Implementation，`LSFA_finetune_source` 保存 BN Adaptation。

### 既有實驗紀錄

以下數值來自 Master Instruction，後續引用時需核對本機 Logs。各版本的 Training Protocol 不同，表格用於歷史對照。

| 版本 | I-AUROC % | P-AUROC % | AUPRO % |
| --- | ---: | ---: | ---: |
| Original Paper | 97.07 | 99.30 | 96.76 |
| V6 | 92.657897 | 98.95 | 95.67 |
| R1 | 92.82 | 99.12 | 96.17 |
| R2-A（修正 Gradient Accumulation） | 93.13 | 98.97 | 95.89 |
| R2-B（修正 Tail Accumulation） | 92.92 | 99.04 | 96.08 |
| R2-C（修正 Rotation Feature Layout） | 92.75 | 99.13 | 96.16 |
| H1（R2-C、LR 1e-4） | 93.39 | 98.99 | 96.11 |

- V6 使用 10 個 Class-specific Adapters，BS16、Accumulation 2、LR 3e-4、Min LR 1e-6、20 Epochs per Class、SDPA、Chunked CLC（Tile 2048）、Chunked IFC、DiskQueue、IFC Warm-up 0、Seed 0。Local/Global Memory Bank 每類容量 60,000/100。Peak GPU Allocated 7.791 GiB，3,220 Iterations 中 IFC Active 3,200 次。
- R1 使用 1 個 Shared Adapter，BS8、Accumulation 設定 16、LR 3e-4、實跑 2 Epochs、Scheduler 100 Epochs、SDPA、Dense CLC、Dense IFC + Activation Checkpointing、List Queue、IFC Warm-up 60、Seed 0。Peak GPU Allocated 11.5162 GiB、664 Iterations、Training 2,376.87 秒。每個 Micro-batch 清除 Gradient，設定值推算的 Effective Batch Size 128 缺乏正確累積的依據。
- V6 固定 Adapter Weights 並使用 Normal-only Validation Calibration。Image-level I-AUROC 為 F0 Original Fusion 92.6579%、F2 Z-score 95.9301%（+3.2722 percentage points）、F3 Robust Calibration 95.6328%。Pixel-level Calibration 尚未驗證。

## Step 2 — Qualitative Analysis

已完成既有 Prediction Maps、Calibration Scores 與兩個 Raw-map Pilots 的分析。結果見 [Qualitative Report](01_qualitative/REPORT.md)。

1. **2.15 Prediction Provenance**。用 Class + Defect Type + Sample ID 配對 V6 Prediction JPG 與 Calibration CSV。逐張比對檔名分數與 `fused_score`（Absolute Tolerance 1e-7、Relative Tolerance 1e-6），核對 1,197 張的 Labels、Sample IDs 和 Checkpoint SHA256。全數通過才輸出 `00_inventory/V6_score_matched_predictions.csv`。遇到差異保留原 Tolerance，追查原因。R1 核對 Evaluation Logs、Checkpoint Hash 與 Recovered Manifest。
2. **2.16 Case Selection**。以各 Method、各 Class 的 Normal Validation Scores 的 95th Percentile 設 Threshold，比較 V6 F0/F2/F3。輸出 TP、TN、FP、FN、Sensitivity、Specificity、Precision、F1 和 Confusion Matrix。R1 缺 Normal Validation Scores 時採 Ranking-based Analysis 或另行擷取分數。涵蓋成功、失敗與近 Threshold 案例，關注 Bagel Detection、Cookie Localization、Carrot Calibration Improvement、Potato Modality Imbalance、Tire Image-level Failure、Foam Region-level Failure、Cable Gland Calibration Failure。
3. **2.17 Figures**。優先採用已驗證的 Prediction Maps，對同一 Sample 共用 RGB Image 和 GT Mask，呈現 V6/R1 Anomaly Map、Image-level Scores、Detection Result 和 Calibration 前後分類。保留原 Colorbar，原 JPG 的 Individual Color Scale 僅供各圖內部判讀。
4. **2.18 Raw Maps**。既有資料不足時，以既有 Checkpoints 做 Bagel/Potato Inference Pilot。獨立 Visualization Pipeline 輸出 RGB、XYZ、Fused Raw Maps（NPY/NPZ）、GT、RGB Image、Depth、Overlay、Scores、Sample ID 和 SHA256。使用固定或依 Normal Validation 定義的 Color Scale，維持原 Evaluation Metrics。
5. **2.19 Report**。輸出 PNG、CSV、Markdown 並保留 Sample IDs，涵蓋成功、失敗、Modality Imbalance、Score Distribution 與 Calibration 的改善及失敗。

## Step 3–9 — 實驗規劃

### Step 3 — Chunked CLC Memory & Runtime

**Step 3 CUDA 短測完成**。RTX 4090 Smoke Test 10 組及短測 8 組的 Loss、Gradients、寫回前 SGD Delta 通過容差。AMP 寫回後 Delta 有四組超過 2% 相對容差，最大 2.23%，最大絕對差 1.19e-7。26 組效能量測均完成（104 筆、無 OOM）。在 BS16 合成輸入 `N=16,384`、FP32 下，Peak Allocated 由 4,240.63 降至 304.63 MiB，Forward + Backward 中位數由 51.67 增至 59.92 ms。真實訓練批次 mask counts 尚未量測。CSV、Figures、方法與限制見 [Step 3 Report](02_clc_benchmark/REPORT.md)。研究停在 Step 3。

**2026-12-12 CUDA 診斷（兩輪）**。同一個 WSL2 Host、工作目錄與 `LSFA_4090` 的 Python，兩輪皆回報 PyTorch 2.1.2+cu118、`torch.version.cuda = 11.8`，且 `CUDA_VISIBLE_DEVICES`、`LD_LIBRARY_PATH` 皆未設定。Sandbox 內可讀到 `libcuda.so*`，但 `/dev/dxg` 不可見，NVML 回報 GPU access blocked，`torch.cuda.init()` 拋出 `RuntimeError: Found no NVIDIA driver on your system`。只對 CUDA 診斷指令升權後，`/dev/dxg` 可見、`nvidia-smi` 辨識 RTX 4090、CUDA initialization 成功，2×2 CUDA MatMul 驗證結果為 `[[2.0, 3.0], [6.0, 11.0]]`。差異由 Sandbox 的 GPU 裝置存取限制造成。該次只完成診斷，Step 3 Benchmark 尚未執行。後續 GPU 執行遵循 [AGENTS.md](AGENTS.md#gpu-execution-rules)。

在 `02_clc_benchmark/` 稽核 Custom Autograd、Online LogSumExp 和 Backward Recomputation，核對 Dense/Chunked CLC 的 Loss、Temperature、Normalization、Reduction 及 Bidirectional 行為。固定 Features，在 FP32/AMP 比較 Forward Loss、Loss Relative Error、Gradient Relative L2/Cosine/Max Absolute Error 及 Parameter Update。測 BS 2/4/8/16，記錄實際 Valid Feature Count 與理論上限 BS × 3136。固定輸入測 Tile 512/1024/2048/4096，以 Warm-up、重複量測、CUDA Synchronization 和 Events 記錄 Forward/Backward/Total Time、Peak Allocated/Reserved、誤差與 OOM。

輸出 Scaling、Tile Trade-off 圖與數值驗證表。理論上 Dense Logits 為 O(N²)、Chunked Workspace 為 O(B²)、Features 為 O(ND)、Row/Column LSE 為 O(N)，計算量為 O(N²D)。BS16 上限的 FP32 Dense Logits 約 9.38 GiB，2048 Tile 為 16 MiB，兩者屬單一 Logits Workspace 的估算。

### Step 4 — Memory Component Ablation

**Step 4 Source Audit、Configuration、Smoke 和 BS2 短測已完成**。MEM0–MEM5 五組相鄰設定各改一個 Component，MEM4／MEM5 的 FIFO bytes 一致。六組均完成 3 次量測，IFC 全程啟用，無 OOM。MEM0／MEM5 的 Peak Allocated 為 1,618.47／715.54 MiB，中位數為 63.84／60.88 ms per iteration。合成短測使用較小的 Bank。MEM0–MEM5 的完整 Training 已完成，六組 Configuration 與 Checkpoint SHA256 均通過。MEM0–MEM5 的十類 Detection Evaluation 已完成，見 [Evaluation Summary](03_memory_ablation/evaluation/summary.csv)。獨立 Training 指令與比較表見 [Step 4 Report](03_memory_ablation/REPORT.md)。研究停在 Step 4。 六組可由 `bash 03_memory_ablation/train_all_mem.sh` 一次啟動，依序獨立執行。啟動器已用模擬 Trainer 驗證，完整結果見 [Training Summary](03_memory_ablation/training_summary.csv)。

在 `03_memory_ablation/` 以稽核後的 R2-C 建立 Controlled Baseline。依序測 MEM0（Vanilla Attention + Dense CLC + Dense IFC + List Queue）、MEM1（+SDPA）、MEM2（+IFC Activation Checkpointing）、MEM3（Chunked CLC）、MEM4（用 Chunked IFC 取代 IFC Checkpointing）、MEM5（用 DiskQueue 取代 List Queue）。固定 Dataset、Initialization、Seed、BS、Accumulation、LR、Epochs、Loss Weights、IFC Activation、Memory Bank Capacity、FIFO、Data Order 和 Inference，核對 Queue Content 與 Sampling。先用共同 BS2 或 BS4，確認後做 BS8 Pilot。記錄 Peak GPU Allocated/Reserved、Peak CPU RSS、Disk I/O、Wall-clock Time、Seconds/Iteration、Throughput、I/P-AUROC、AUPRO 與相對前版的絕對及百分比變化。完整 Training 先交付 Script 與 Pilot 結果供使用者確認。

### Step 5 — Inference Pipeline Ablation

**Step 5 Resume Validation 與兩個 INF7 Pilot 完成**。重驗既有五組 Score Definitions、Source CSV、十類 Checkpoint Lineage 和 294／1,197 Sample Coverage。Bagel AUPRO 97.50% → 98.03%，Potato 96.71% → 98.33%。兩組共 279 份 Raw Maps 通過 ID、Checkpoint 和 Map 完整性核對。INF1、INF2、INF7 的十類 Evaluation 均已完成。見 [統一彙整表](04_inference_ablation/inference_ablation_summary.csv)。

**Step 5 固定 V6 的離線 Image-level 分析已完成**。Macro I-AUROC 為 INF0 92.66%、INF3 87.09%、INF4 90.45%、INF5 95.93%、INF6 95.63%。INF0 歷史 Pixel-level 為 P-AUROC 98.95%、AUPRO 95.67%；Pixel Calibration CPU Smoke 及兩個 INF7 Pilot 通過。INF1／INF2 必須逐組重建相同 V6 Weights 的 PatchCore Bank；兩組皆已完成重建及評估。Metrics、Figures、Logs 和 Source Audit 見 [Step 5 Report](04_inference_ablation/REPORT.md)。Step 5 已完成。

在 `04_inference_ablation/` 固定 Adapter Weights，稽核 Normalization、Coreset Count 和 SVM Fusion。以 INF0 Original Inference 為對照起點，逐項測 INF1 Independent RGB/XYZ Normalization、INF2 Independent Coreset Size、INF3 RGB Score Scaling、INF4 Equal-weight Fusion、INF5 Z-score、INF6 Median/MAD、INF7 Pixel-level Calibration。明記各組 Parent Baseline，需要時重建 PatchCore Memory Bank。分開輸出 Image/Pixel-level Metrics、Heatmaps 和 Failure Analysis。

Step 4 Detection Evaluation 與 Step 5 剩餘組別的 WSL 指令見 [Step 4–5 待執行指令](RUN_PENDING_STEP4_5.md)。

### Step 6 — V6-Joint

**20 Epoch Full Training 已驗證完成**。3,320 Iterations、1,660 次 Optimizer Updates、53,120 image-visits，Epoch Time 合計 16,575.653 秒，Peak GPU Allocated／Reserved 7.6384／8.4883 GiB。Full 十類 Detection Evaluation 已驗證，Original I/P/AUPRO 為 88.2890／99.0171／95.7285%，F2 I-AUROC 為 92.8578%。[完整 Training 摘要](05_v6_joint/full_training/verified_summary.json)

**Step 6.1–6.4 完成**。V6-Joint 共享一個 24,006,400 參數 Adapter，十類 IFC 分開。CPU/GPU 功能驗證通過，合成 BS8／BS16 的滿 Bank Stress Test 均為 IFC 100% active，Peak Allocated 3.43／6.56 GiB。已建立 2 Epoch Pilot、十類 Evaluation Script 和正式比較 protocol。2 Epoch Pilot 與十類 Evaluation 已驗證。332 Iterations、166 Updates、5,312 visits，峰值 Allocated 7.6045 GiB。Original I/P/AUPRO 為 92.840205／98.909927／95.859821%，F2 I-AUROC 95.697924%。20 Epoch Full Training 與十類 Detection 已驗證完成。見 [Step 6 Report](05_v6_joint/REPORT.md)。

在 `05_v6_joint/` 比較 10 個 Class-specific Adapters 與 1 個 Shared Adapter。V6-Joint 採 BS16、Accumulation 2、LR 3e-4、Min LR 1e-6、SDPA、Chunked CLC/IFC、DiskQueue。先 Smoke Test 再跑 2 Epoch Pilot，核對 Class-specific Banks/Queues、CLC Negative Pairs、Data Exposure、Optimizer Updates 和 LR Schedule。正式比較前定義公平 Training Budget，再評估 20 Epochs。紀錄 Detection、Peak Memory、Training Time、Throughput、Adapter Parameters 和 Weights Storage。Unseen-class Generalization 需另設 Leave-one-class-out。

### Step 7 — Loss Function Ablation

[Step 7 實驗計畫](06_loss_ablation/EXPERIMENT_PLAN.md) 保留 2 Epoch LOSS5 作為共同訓練預算的基準。

**Step 7 Implementation 與 CPU／CUDA Validation 完成**。LOSS5 沿用 Step 6 已驗證 Checkpoint 和十類 Evaluation。LOSS1–4／6 的 Training 與 LOSS0–6 的十類 Evaluation 已完成並核對。LOSS3 Original／F2 I-AUROC 為 93.48%／95.98%，LOSS1 P-AUROC／AUPRO 為 99.35%／96.88%。已備妥 Resume Training／Evaluation，LOSS6 的空 Bank 跳過空 Optimizer Window。實測 Valid Feature 平均／最大 10,411.61／15,155，Class-restricted CLC 留作後續獨立 Ablation。2026-12-18 核對了共同 Configuration、初始權重、332 步 LR 和逐類 Feature Histogram、70 組評估 Sample IDs。[固定條件核對表](06_loss_ablation/controlled_protocol_verification.json)。見 [Step 7 Report](06_loss_ablation/REPORT.md)。

在 `06_loss_ablation/` 維持共同 Architecture 和 Training Settings，先做 Pilot。測 LOSS0 No Adapter、LOSS1 Local CLC、LOSS2 加 Global CLC、LOSS3 加 Local IFC、LOSS4 加 Global IFC、LOSS5 加 Rotation Loss、LOSS6 IFC-only。核對 Source Code 的 Weights、Distance 和 Reduction。既有概念式為 Local CLC + 0.1 Global CLC + 0.9(Local IFC + 0.4 Global IFC) + 0.05 Rotation Loss。除 Detection Metrics，也記錄 Positive/Negative Pair Cosine、Nearest Neighbor Distance、Feature Variance、Loss Curves、IFC Active Ratio。

### Step 8 — Fine-tuning

前七階段的主要實驗已完成，補充項目與研究限制見 [Step 8 前的實驗核對](PRE_STEP8_AUDIT.md)。

在 `07_finetuning/` 根據 Controlled Ablation 選擇可行設定，沿用 R2/H Series 結果。優先以 Bagel、Potato、Tire、Foam 小範圍探索 LR 5e-5/1e-4/3e-4/6e-4 和 Epochs 2/5/10/20。使用 Normal Validation 與事先定義的 Development Protocol，標示 Synthetic Anomalies，揭露既有 Test Results 參與探索性設計。比較 V6、R1、V6-Joint 和 Fine-tuned Version。

### Step 9 — Final Evaluation

在 `08_final_results/` 評估 Final Version 的完整十類，資源允許時至少三個 Seeds 並報 Mean/SD。輸出 Per-class 與 Mean I-AUROC/P-AUROC/AUPRO、Training Wall-clock、Inference Runtime、Peak GPU Allocated/Reserved、Peak CPU RSS、Adapter Parameters/Storage、Good/Failure Cases、Loss Curves、Memory/Runtime Scaling、Component-wise Ablation 和 Paper Comparison。圖表彙整至 `09_figures/`。Multi-seed 衡量同資料下的穩定性，Independent Held-out Dataset Validation 需獨立資料。

5-hour Usage 規劃為 Step 2–9 依序 15%、15%、20%、10%、10%、8%、7%、5%，預留 10%。不足時保存進度於下一個 Usage Window 續做。

## 參考資料

- [ECCV 2024 LSFA Paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00180.pdf)
- [Supplementary Material](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00180-supp.pdf)
- [Official GitHub](https://github.com/yuanpengtu/LSFA)


## 2026-12-18 補充實驗更新

Step 3 補充 12 組／48 次 GPU 量測及 Step 4 BS8 六組合成短測完成。Step 4 真實 BS8 Training/Evaluation 及 Step 6 D Matched Exposure Training/Evaluation 已建立指令、尚待使用者 WSL 執行。Step 8 未啟動。 詳見 [補充實驗紀錄](SUPPLEMENTAL_STEP3_4_6.md)。

## 2026-12-19 Step 6 D Resume Debug

Matched Exposure Training 已完成 16/20 Epochs（2,576 iterations、41,216 visits），第 17 Epoch 發生 native SIGSEGV（libtorch_cpu.so）。CPU Batch 117/118 與存檔 preflight 通過。已增加 faulthandler 與 Resume 驗證；保留原設定/存檔。剩餘四 Epochs 由 WSL 重新執行 train_matched_exposure.sh 自動 Resume，Evaluation TBD。詳見 [Debug Report](05_v6_joint/MATCHED_RESUME_DEBUG.md)。

## 2026-12-19 實際結果更新

Step 6 D Matched Exposure 20 Epoch 已完成並核對所有十類 Evaluation hashes。3,220 iterations、1,620 successful optimizer updates、51,520 visits，Original I/P/AUPRO 88.4123/99.1074/95.9409%，F2 I-AUROC 93.0674%。 Step 4 BS8 真實資料實驗完成五組（MEM1–MEM5），50 類別 Evaluation metrics hashes 和五組 checkpoint verification 通過。MEM0 backward CUDA OOM，Detection Metrics TBD，保留原始錯誤 log。

## 2026-12-19 Storage Cleanup

使用者授權清理八組已完成實驗的舊 Epoch Queue Snapshots 與暫存 Live Banks，共 54 個 Bank directories、約 232.13 GiB。清理前後核對 Final Checkpoint SHA256，保留每組最新 Epoch 的 40 個 Queue files、resume.pt、所有 Adapter Checkpoints、Configuration、SUCCESS、Dataset、Logs 與 Evaluation Results。舊 Epoch 的完整 IFC Queue Resume 已移除。

## 2026-12-19 Step 8 Fine-tuning Preparation

已建立 LOSS3 warm-start 的四類 Development 設定、Training/Evaluation Scripts 與 Normal-only selection criterion。CPU 990 eligible IDs、976 exposure/epoch、61 iterations/epoch；十類 2656 IDs、166 iterations/epoch。Parent normal criterion 0.128003，所有新 GPU Training/Metrics TBD。見 [Step 8 Report](07_finetuning/REPORT.md)。長時間運行等 Windows 實體磁碟空間回收完成後，由使用者啟動。
