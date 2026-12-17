# Step 7 Loss Source Audit

Baseline 是已驗證的 V6-Joint 2 Epoch Pilot。十類共 2,656 張，BS16、Accumulation 2、166 microbatches/epoch、83 planned updates/epoch。Pilot 實際成功 166 次。訓練記錄的 LR Scheduler Horizon 為 **166 planned updates**，83 次 action 的 Warm-up 後才 Cosine Decay。實測首／末 LR 為 3.6145e-6／1.1071e-6。AMP 用 V6 NativeScaler（CUDA GradScaler），AdamW betas (0.9, 0.95)、Weight Decay 0.01。確認 Pilot 的 Source Hash 及所有 Configuration/Checkpoint Markers；configuration 中的 full_epochs=20 只屬規劃。

[原 Forward](../../LSFA/Adaptation/fusion_pretrain_v6.py) 定義雙向 Local CLC、0.1 × 單向 Global CLC、0.9 × (Local IFC + 0.4 × Global IFC)，以及 0.05 × Rotation CLC。IFC 使用同類 Bank 的 Clamp/Sqrt nearest-distance，RGB Local 查所有位置，XYZ Local 查 valid positions；兩個 Global Banks 使用 valid positions Mean。Global CLC 的 sample eligibility 和原 V6 一致，由 IFC 的 Bank 狀態（RGB ≥ 59,900、其餘 Banks 非空）決定，Global CLC 有開啟時才計算相似度。Rotation 關閉時仍消耗同樣的 CUDA permutation RNG，避免把 RNG 路徑改變帶進比較。

LOSS1–4/6 注入條件式 Forward，重用 V6 Architecture、CLC/IFC operators、Sampler 和 epoch driver。Queue append 維持同類及 FIFO 順序，Disabled Loss 不接入 autograd。LOSS5 分支直接返回原本的 V6 Forward，沒有替換或注入；因此重用已驗證的 Step 6 Adapter 和 Evaluation。新組別在 Seed 0 初始化時記錄 state hash，與同批其他組別比較，禁止從已訓練 LOSS5 初始化。

LOSS6 的 Bank 未就緒時照常 enqueue。若累積視窗完全沒有 Loss，跳過 Optimizer、Weight Decay 與 GradScaler update，LR 仍走相同的 166 個名義窗口。混合視窗以原本 window divisor 累積，只在窗口結尾更新。實際 Optimizer Updates 可能低於 LOSS5，會記錄並解讀。IFC-only 的 Projection Heads 無梯度；記錄的 cosine gap 使用固定初始化但未由 LOSS6 訓練的 Heads。

Diagnostics 取首次有 eligible Bank 與之後固定邊界的前 128 個 valid positions，配對 cosine 減去 deterministic rolled-pair cosine。Nearest Neighbor Distance 為同類 bank 的 RGB／XYZ V6 clamp-distance 平均；Feature Variance 取原 Adapter 輸出。這些是子樣本統計。既有 LOSS5 沒記錄 CPU RSS、分離的 Local/Global IFC 或上述粒度的 Feature Diagnostics，保持 TBD。Class-restricted CLC 保留為獨立候選。
