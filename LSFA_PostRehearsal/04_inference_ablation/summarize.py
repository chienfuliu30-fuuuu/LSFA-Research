"""Validate previous score artifacts and aggregate completed Step 5 runs."""

from statistics import mean

import numpy as np

from analyze_image import CAL, OUT, PROJECT, PARENT, ModalityScoreFusion, rows, save
from evaluate_pending import CLASSES, run_configuration
from run_artifacts import digest, verify


def validate_image():
    provenance = {r["category"]: r for r in rows(OUT/"image_provenance.csv")}
    check = {r["category"]:r["sha256"] for r in rows(PROJECT/"00_inventory/step2_checkpoint_verification.csv")
             if r["model"] == "V6"}
    saved = rows(OUT/"image_scores.csv")
    scores = {(r["category"], r["variant"], r["split"], r["sample_id"]): r for r in saved}
    assert len(scores)==len(saved)==7455
    assertions = rows(OUT/"image_per_class.csv")
    previous = [r for r in assertions if r["variant"] in PARENT]
    assert len(previous)==50
    counts = dict(validation=0,test=0)
    for cls in CLASSES:
        prov = provenance[cls]
        assert check[cls]==prov["checkpoint_sha256"]
        base = {}
        for split in counts:
            path=CAL/cls/f"{split}_scores.csv"
            assert digest(path)==prov[f"{split}_score_sha256"]
            data=rows(path)
            assert len({r["sample_id"] for r in data})==len(data)
            counts[split]+=len(data)
            base[split] = data
        normal=base["validation"]
        assert all(r["label"]=="0" for r in normal)
        def modal(data,key):
            return np.array([float(r[key]) for r in data])
        calibrators={v:ModalityScoreFusion(method=m,alpha=.5).fit(modal(normal,"xyz_score"),modal(normal,"rgb_score"))
                     for v,m in (("INF5","zscore"),("INF6","robust"))}
        for split,data in base.items():
            x,r,f=(modal(data,key) for key in ("xyz_score","rgb_score","fused_score"))
            for variant, values in dict(INF0=f, INF3=f+.9*float(prov["fuser_rgb_coef"])*r, INF4=(x+r)/2,
                                        **{v: cal.transform(x,r) for v,cal in calibrators.items()}).items():
                saved_rows=[scores[cls,variant,split,item["sample_id"]] for item in data]
                assert all(a["label"]==b["label"] for a,b in zip(saved_rows,data))
                np.testing.assert_allclose([float(item["score"]) for item in saved_rows],values,rtol=1e-10,atol=1e-10)
    assert counts==dict(validation=294,test=1197)
    reference = {(r["category"],r["variant"]): float(r["i_auroc_pct"]) for r in previous}
    for row in previous:
        cls = row["category"]
        assert row["parent"] == PARENT[row["variant"]] and row["checkpoint_sha256"]==check[cls]
        assert int(row["n_validation"])==sum(k[:3]==(cls,"INF0","validation") for k in scores)
        assert int(row["n_test"])==sum(k[:3]==(cls,"INF0","test") for k in scores)
        assert sum(int(row[k]) for k in ("tp","tn","fp","fn"))==int(row["n_test"])
        if row["parent"]:
            assert abs(float(row["delta_vs_parent_pp"])-float(row["i_auroc_pct"])+reference[cls,row["parent"]])<1e-9
        row["delta_vs_inf0_pp"]=float(row["i_auroc_pct"])-reference[cls,"INF0"]
    print("PASS: 5 variants, 10 checkpoints, 294 validation and 1,197 test IDs, score definitions and Parent deltas.")
    return previous,reference,check


def average(data, key):
    measured=[float(r[key]) for r in data if r.get(key,"TBD") not in ("TBD","")]
    return mean(measured) if len(measured)==10 else "TBD"


def main():
    image, reference, hashes=validate_image()
    pixel=rows(OUT/"pixel_historical_baseline.csv")
    pixel_base={r["category"]:r for r in pixel}
    banks={r["Category"]:r for r in rows(CAL/"all_classes_metrics.csv")}
    eff=[]
    for cls in CLASSES:
        assert pixel_base[cls]["checkpoint_sha256"]==hashes[cls]==banks[cls]["Checkpoint_SHA256"]
        eff.append(dict(category=cls,variant="INF0",xyz_bank_rows=banks[cls]["XYZ_Coreset"],
                        rgb_bank_rows=banks[cls]["RGB_Coreset"],peak_gpu_allocated_bytes="TBD",
                        peak_cpu_rss_bytes="TBD",bank_fit_seconds="TBD",evaluation_seconds="TBD"))
        for variant in ("INF1","INF2","INF7"):
            out=OUT/"inference"/variant/cls
            verified=(out/"SUCCESS").exists()
            if verified:
                _, config=run_configuration(variant,cls)
                verify(out,config)
                eff.extend(rows(out/"efficiency.csv"))
            else:
                eff.append(dict(category=cls,variant=variant,xyz_bank_rows="TBD",rgb_bank_rows="TBD",
                                peak_gpu_allocated_bytes="TBD",peak_cpu_rss_bytes="TBD",
                                bank_fit_seconds="TBD",evaluation_seconds="TBD"))
            if variant!="INF7":
                item=rows(out/"image_metrics.csv")[0] if verified else dict(i_auroc_pct="TBD")
                auc=item["i_auroc_pct"]
                delta=float(auc)-reference[cls,"INF0"] if auc!="TBD" else "TBD"
                if "threshold" in item: item["threshold_p95"]=item.pop("threshold")
                image.append(dict(item,category=cls,variant=variant,parent="INF0",checkpoint_sha256=hashes[cls],
                                  delta_vs_inf0_pp=delta,delta_vs_parent_pp=delta))
            measured=rows(out/"pixel_metrics.csv") if verified else [dict(variant=variant,p_auroc_pct="TBD",aupro_pct="TBD")]
            for row in measured:
                parent="" if row["variant"]=="INF0-paired" else ("INF0-paired" if variant=="INF7" else "INF0")
                pixel.append(dict(row,category=cls,parent=parent,checkpoint_sha256=hashes[cls]))
    # Historical and paired INF0 rows have different provenance; report paired deltas for INF7.
    by_pixel={(r["variant"],r["category"]):r for r in pixel}
    for row in pixel:
        for metric in ("p_auroc","aupro"):
            def change(parent):
                peer=by_pixel.get((parent,row["category"]))
                return float(row[f"{metric}_pct"])-float(peer[f"{metric}_pct"]) if peer and row[f"{metric}_pct"]!="TBD" else "TBD"
            row[f"{metric}_delta_vs_parent_pp"]=change(row["parent"]) if row["parent"] else ""
            row[f"{metric}_delta_vs_inf0_pp"]=change("INF0")
    summary=[]
    deltas=("delta_vs_parent_pp","delta_vs_inf0_pp")
    for i in range(8):
        variant=f"INF{i}"
        img=[r for r in image if r["variant"]==variant]
        pix=[r for r in pixel if r["variant"]==variant]
        summary.append(dict(variant=variant,parent=(img or pix)[0]["parent"],image_classes_measured=sum(r["i_auroc_pct"]!="TBD" for r in img),
            pixel_classes_measured=sum(r["p_auroc_pct"]!="TBD" for r in pix),macro_i_auroc_pct=average(img,"i_auroc_pct"),
            **{f"image_{key}": average(img,key) if i else "" for key in deltas},
            **{f"macro_{key}_pct":average(pix,f"{key}_pct") for key in ("p_auroc","aupro")},
            **{f"{m}_{d}":average(pix,f"{m}_{d}") for m in ("p_auroc","aupro") for d in deltas}))
    for name,data in (("image_per_class",image),("pixel_per_class",pixel),
                      ("inference_ablation_summary",summary),("computational_efficiency",eff)):
        fields=list(dict.fromkeys(k for row in data for k in row))
        save(OUT/f"{name}.csv",[{k:r.get(k,"") for k in fields} for r in data])


if __name__=="__main__":
    main()
