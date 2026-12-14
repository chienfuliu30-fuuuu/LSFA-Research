# Step 4–5 待執行指令

從 LSFA_PostRehearsal 目錄在 VS Code WSL Terminal 執行。兩步驟可分段執行，單張 GPU 依序使用。

## Step 4 — MEM0–MEM5 Detection Evaluation

先測一組一類，確認可用：

```bash
bash 03_memory_ablation/evaluate_mem.sh MEM0 bagel
```

再跑完整六組十類：

```bash
bash 03_memory_ablation/evaluate_mem.sh
```

沿用已完成的 Adapter Checkpoints，以及 R2-C 的 Evaluation Pipeline。每一組每一類獨立保存 Prediction Maps、Evaluation Log、Metrics 和 Resource Usage。已驗證的類別會跳過，重新執行時會保留失敗的舊目錄。總表在 `03_memory_ablation/evaluation/summary.csv`，逐類表在 `03_memory_ablation/evaluation/per_class.csv`。未齊十類的組別，其 Macro Metrics 顯示 TBD。

## Step 5 — INF1、INF2、其餘八類 INF7

```bash
bash 04_inference_ablation/run_remaining.sh
```

也可指定 `INF1`、`INF2` 或 `INF7` 一次跑一組，例如 `bash 04_inference_ablation/run_remaining.sh INF7`。Bagel 和 Potato 的 INF7 通過既有驗證時會跳過。INF0、INF3–INF6 沿用現有結果。退出後重跑同一命令即可接續，未完成資料會存入獨立重試目錄。成功結束後更新 `04_inference_ablation/inference_ablation_summary.csv` 與 per-class CSV。
