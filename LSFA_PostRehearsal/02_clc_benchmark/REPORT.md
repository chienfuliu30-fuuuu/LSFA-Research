# Step 3 — V6 Chunked CLC Benchmark

## Source Audit

V6 [Local CLC](../../LSFA/Adaptation/fusion_pretrain_v6.py#L133) 對 XYZ Feature 的每列使用 `torch.all(xyz_feature != 0, dim=1)` 篩出有效位置，取對應的 512 維 RGB／XYZ Projection。Local CLC 固定 `T=1`、`bidirectional=True`，在 `N <= 2048` 使用 Dense，超過時使用 Tile 2048。本短測強制各實作走各自路徑，因此也能比較切換點及其他 Tile Sizes。

[Chunked Custom Autograd](../../LSFA/Adaptation/chunked_clc.py#L8) 與 Dense 皆對 Features 做 row-wise L2 Normalization，使用對角配對及 Mean Cross Entropy。Bidirectional 將兩個方向的 Loss 取平均後乘以 `2T`。Chunked 透過 `logsumexp`、`logaddexp` 合併 Row／Column Normalizers，保存 FP32 Features 和 LSE，Backward 逐 Tile 重算 logits 和 probabilities。AMP 時 Chunked 的內部矩陣乘法固定 FP32，Dense 的 einsum 由 CUDA Autocast 選用 FP16。等價驗證以 FP32／AMP 各自比較。

## 條件與驗證

RTX 4090、PyTorch 2.1.2+cu118，TF32 關閉。使用固定 seed 的合成 Features。Batch Scaling 的 `N` 為實際送入 CLC 的 2,048／4,096／8,192／16,384 rows，對應每個合成 Sample 1,024 rows。CSV 同時列出 `BS × 3,136` 理論上限。真實訓練批次的 mask count 尚未量測，Runner 可用 `--valid-counts` 載入另外取得的 16 筆 counts。Tile Sensitivity 固定 `N=4,353`，讓四個 Tile Sizes 都遇到尾塊。每組 2 次 Warm-up、4 次量測。Forward／Backward／Total 以 CUDA Events 及 Synchronization 計時，CSV 摘要用中位數與最大記憶體峰值。Allocated 和 Reserved 都是 PyTorch CUDA allocator 的程序內絕對峰值，包含輸入與 CUDA allocator 的工作集。

Smoke Test 10 組，涵蓋兩種方向、`T=.1/1`、小型尾塊與 V6 切換點的 `N=2049`。短測數值驗證另有 8 組。兩者的 Loss、Q/K Gradient 和 SGD 更新量皆通過主容差。第一輪短測中，實際寫回 FP32 權重的 AMP SGD Delta 相對 L2 超過 2% 門檻。保留原始輸出，最後一輪分別記錄寫回前與寫回後的 Delta。

| Precision | 最大 Loss 相對誤差 | 最大 Q/K Gradient 相對 L2 | SGD 寫回前 Delta 相對 L2 | SGD 寫回後 Delta 相對 L2 | 寫回後最大絕對差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0 | 6.23e-7 | 6.07e-7 | 0 | 0 |
| AMP FP16 | 5.70e-7 | 5.67e-4 | 7.12e-4 | 2.23% | 1.19e-7 |

AMP 的四組寫回後相對誤差仍列為 `ABOVE_REL_TOL`。小幅度 SGD Update 寫回 FP32 權重後，逐元素捨入會影響用相減復原的 Delta，CSV 同時保留絕對誤差與兩種相對誤差。

## 效能量測

BS16、`N=16,384`、Chunked Tile 2,048 的結果：

| Precision | Dense → Chunked Peak Allocated | Dense → Chunked Peak Reserved | Dense → Chunked Forward + Backward |
| --- | ---: | ---: | ---: |
| FP32 | 4,240.63 → 304.63 MiB | 4,256 → 384 MiB | 51.67 → 59.92 ms |
| AMP FP16 | 4,176.63 → 272.63 MiB | 5,280 → 352 MiB | 32.63 → 60.51 ms |

FP32 Peak Allocated 降約 92.8%，耗時增加約 16.0%。AMP Peak Allocated 降約 93.5%，耗時增加約 85.5%。26 個效能組共 104 筆量測，全部完成，觀測範圍內無 OOM。

在固定 `N=4,353` 的四個 Chunked Tiles 中，FP32 Tile 512 量到最低 Peak Allocated（84.34 MiB），Tile 4096 量到最快（5.01 ms）但也有最高 Peak Allocated（387.37 MiB），超過該組 Dense 的 339.50 MiB。AMP Tile 2048 量到 4.96 ms、154.86 MiB，Tile 4096 量到 5.09 ms、378.86 MiB。這些是短測樣本的實際值。

## 理論 Workspace

Dense logits 為 O(N²)，Chunked 單 Tile logits 為 O(B²)，Features 為 O(ND)，Row／Column LSE 為 O(N)，相似度計算為 O(N²D)。Backward 會重算 logits，且存在 probabilities 等額外暫存。BS16 理論上限的單一 FP32 Dense logits 約 9.38 GiB，Tile 2048 的單一 FP32 logits 為 16 MiB。此估算只涵蓋單一 logits 矩陣，實測峰值另見 CSV。

[Timing Summary](short_final/timing_summary.csv) · [逐次量測](short_final/timing_repeats.csv) · [Numerical Equivalence](short_final/equivalence.csv) · [Smoke Test](smoke_final/equivalence.csv) · [第一輪短測](short/equivalence.csv)

[Batch Scaling](short_final/batch_scaling.png) · [Tile Sensitivity](short_final/tile_sensitivity.png) · [Equivalence Figure](short_final/equivalence.png) · [Theory Figure](short_final/theoretical_workspace.png)


## 2026-12-18 補充實驗更新

Full training 實測計數 5,885／10,412／16,089 已用合成 features 重現，12 組、48 次 GPU 量測成功。 詳見 [補充實驗紀錄](../SUPPLEMENTAL_STEP3_4_6.md#step-3--observed-valid-feature-count-benchmark)。
