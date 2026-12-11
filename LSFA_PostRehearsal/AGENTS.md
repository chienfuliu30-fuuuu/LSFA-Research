# LSFA Post-Rehearsal 長期研究規則

- 以可重現實驗量化 LSFA 各 Component 對 Memory Usage、Runtime 和 Detection Performance 的影響。以繁體中文回報，保留原始 English Terminology、程式識別字與 Model Names。
- 沿用 WSL2 Ubuntu、RTX 4090（24 GiB）、Conda `LSFA_4090`（Python 3.10、PyTorch 2.1.2+cu118、CUDA 11.8）、現有 `knn_cuda` 和 `pointnet2_ops`。沿用 `datasets/mvtec3d_preprocessed`，確認環境故障並取得同意後才重裝或重下載。
- 新程式及成果優先放在本目錄。用獨立程式、Git Branch 或有紀錄的 Patch 修改 Source Code。保護原始 Repository、Checkpoints、Logs、Prediction Maps 和 Dataset。禁止自行執行 `git push`、`git reset --hard`、`git clean -fd`、`rm -rf` 或大規模刪除。
- 每次 Session 僅處理指定 Step 或 Sub-step。先核對既有 Source、Logs 和產物，沿用已驗證結果。只讀相關程式及小範圍資料，摘要大型 Logs，避開大型 Cache、Weights、完整 Dataset 和大量圖片。單 Agent 作業，避免持續 Polling。長時間 Training、Evaluation 或 Benchmark 提供獨立 Shell Script 由使用者啟動，Agent 負責 Smoke Test、Short Pilot、Debug 和結果解析。
- Controlled Ablation 每組記錄 Parent Baseline 並只改一個實驗變因。固定比較條件、核對數值等價性和資料來源，如實記錄 OOM 或失敗。區分 Measured Results、Theoretical Calculations、Hypotheses、Exploratory Results 與 Future Work。未測項目填 TBD 或 Not Evaluated，禁止補造 Metrics。
- 使用各 Method 自己的 Normal Validation Distribution 設定 Threshold 或 Calibration。Hyperparameter Selection 採事先定義的 Development Protocol，避免用 Test AUROC 選參。分開驗證 Image-level Calibration 與 Pixel-level Localization，揭露既有 Test Results 參與探索性設計的限制。
- 每個 Sub-step 完成後更新 [PROGRESS.md](PROGRESS.md) 和 `experiment_manifest.csv`。實驗紀錄包含 Experiment ID、Parent、唯一變更、Command、Git Commit、Configuration、Seed、Checkpoint SHA256、Start/End Time、Exit Status、Metrics、Output Path。Resume 同時檢查 SUCCESS Marker 與 Configuration Hash。
- 每個錯誤最多嘗試三次具體修正，仍失敗時保存診斷。可可靠取得 Usage 時，達 80% 停開大型新任務，達 90% 保存進度並停止。無法取得時請使用者確認。禁止自動購買 Credits、付費重置或保證 Usage 消耗。一般進度回報約 300–600 字，詳細結果留存本機，節省 Usage 時仍保留必要 Scientific Validation。

## GPU Execution Rules

1. 沿用已完成的 CUDA Diagnostics，避免重跑。
2. 保留正常運作的 CUDA、PyTorch、Conda、NVIDIA Driver 和其他 Dependencies，禁止重新安裝。
3. Sandbox 內 `torch.cuda.is_available() == False` 已確認源於 WSL `/dev/dxg` 存取受限。本機 WSL CUDA Environment 已通過驗證。
4. CPU-based Tasks 直接在 Sandbox 執行，無須 Permission Escalation。
5. CUDA Smoke Test、Short Benchmark 等必要 GPU Commands 可提出最小範圍的 Permission Escalation Request。
6. 長時間 Training 或 Evaluation 建立獨立 Shell Script，由使用者在 VS Code WSL Terminal 執行。
7. 禁止自行切換為 CPU Training。
8. 禁止為 GPU Access 全面關閉 Sandbox。
9. 避免持續 Polling 長時間 GPU Processes，節省 5-hour Usage Limit。
10. 優先使用 `conda run --no-capture-output -n LSFA_4090 python`。

公開成果中的檔案路徑以工作區根目錄為基準，執行環境透過 Conda 環境名稱指定。
