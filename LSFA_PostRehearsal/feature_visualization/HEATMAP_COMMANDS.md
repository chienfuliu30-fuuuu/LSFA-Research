# LOSS3 正確與錯誤案例的熱力圖

從 LSFA_PostRehearsal 的 WSL Terminal 開始。以下命令使用已存的 F2 判定和各類 Normal Validation P95，挑選距門檻最遠的 TP、FN、TN、FP。指定 defect 時，TP 和 FN 限同一種缺陷，TN 和 FP 仍取自 good 類別。

```bash
bash feature_visualization/run_case_heatmaps.sh --category cable_gland --defect thread --list
bash feature_visualization/run_case_heatmaps.sh --category cable_gland --defect thread
bash feature_visualization/run_case_heatmaps.sh --category cookie
```

第一個命令只列出案例。Cable Gland thread 的正確案例為 thread/006，漏判為 thread/012。若要直接使用先前 PCA 的選例，執行：

```bash
bash feature_visualization/run_case_heatmaps.sh --category cable_gland --policy pca
```

每次 GPU 執行只重建指定類別的 LOSS3 PatchCore Memory Bank，核對來源與 Adapter SHA256，重播該類 Normal Validation 與選定 Test Cases。輸出位置為 feature_visualization/loss3/heatmaps/，各類目錄包含 case_heatmaps.png、cases.csv、Raw NPZ 和 provenance.json。預設目錄已有內容時，可透過 --output 指定新目錄。

圖中的判定使用 F2 Image-level Score；熱力圖展示 RGB-only、XYZ-only 與原始 SVM fused pixel scores。各模態使用同一類 Normal Validation 的 P1–P99 作為固定色階，跨案例共用。並排觀察同種缺陷的 GT 位置是否亮起，以及誤報樣本是否有 GT 外的強反應。

CPU 已驗證真實選例與合成畫圖流程；真實 GPU Heatmap 尚待指令執行。
