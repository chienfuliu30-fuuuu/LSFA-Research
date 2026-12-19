# Matched Exposure Resume Debug（2026-12-19）

- 訓練 log 最後完成 zero-based epoch 16 的 Step 116/161、LR Update 1355/1620，隨即 SIGSEGV。Epoch 17 未成功保存，須從 Epoch 16 的完整存檔恢復。
- WSL Kernel Log 的 CaptureCrash PID 2708665 與使用者 Terminal PID 相符，signal 11。Kernel 記錄 fault address 0x19，位置在 libtorch_cpu.so，offset 0x1fd505e。addr2line 顯示 c10::IValue vector emplace_back<at::Tensor const&>。目前只能定位 Native Crash，尚無完整 Python/C++ stack，精確觸發原因 TBD。
- CPU DataLoader 重建 seed 0、epoch index 16 的 sampler order。Batch 117、118 各 16 samples 均讀取成功；此測試未執行 GPU forward/backward，未重現故障。
- 16 個 Epoch SUCCESS Configuration Hash、每 Epoch 161 筆 iteration coverage、最新 Adapter SHA256、40 個 Queue 檔案尺寸及 resume.pt ZIP 結構驗證通過。Config SHA256 d608adc7eb3d550edb9934006042279f43c081a9a4da3bf3bb8517ccb8a40e17；Epoch 16 Adapter SHA256 97c101ca3c53691fb010dcdbb2126174a0fa57d321c0bdf2e4b3cc275529b503。尚未實際 GPU restore 或讀取完整 Resume tensor archive。
- 已完成 2,576 iterations、41,216 image-visits。剩餘 4 Epochs、644 iterations。部分 Epoch 17 的計算不計入已完成結果。
- 新增 check_matched_resume.py，啟動腳本在原 Trainer 執行前檢查存檔與 Source Hash，並啟用 PYTHONFAULTHANDLER=1。原 Training Source、Sampler、Configuration、Checkpoint 和 Queue 均保留。未自動執行長時間 Training。
- 再次執行 train_matched_exposure.sh，原 Trainer 依 Epoch 16 的 Resume state 恢復 Optimizer、AMP GradScaler、RNG 與 IFC queues。待根目錄 SUCCESS 生成後才執行十類 Evaluation。若再次 SIGSEGV，保留新增的 Python traceback 與 log，根據實際堆疊進一步定位。
