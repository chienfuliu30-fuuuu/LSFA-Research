from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import numpy as np
import csv

root = Path("experiments/v6_convergence")

classes = [
    "bagel", "cable_gland", "carrot", "cookie",
    "dowel", "foam", "peach", "potato", "rope", "tire"
]

WINDOW = 20
THRESHOLD = 0.01

rows = []

def analyze(values):

    values = np.asarray(values, dtype=float)

    assert len(values) >= WINDOW * 4
    assert np.isfinite(values).all()

    first = values[:WINDOW].mean()
    last = values[-WINDOW:].mean()

    reduction = (
        (first - last) /
        max(abs(first), 1e-12) * 100
    )

    windows = values[-WINDOW*4:].reshape(4, WINDOW)
    means = windows.mean(axis=1)

    changes = (
        np.abs(np.diff(means)) /
        np.maximum(np.abs(means[:-1]), 1e-12)
    )

    stable = bool(np.all(changes < THRESHOLD))

    return first, last, reduction, changes, stable


for cls in classes:

    logdir = (
        root / cls / "tensorboard_path.txt"
    ).read_text().strip()

    ea = EventAccumulator(
        logdir,
        size_guidance={"scalars": 0}
    )
    ea.Reload()

    def series(tag):
        return {
            x.step: x.value
            for x in ea.Scalars(tag)
        }

    clc = series("train/local_loss")
    ifc = series("train/memory_loss")
    active = series("train/memory_active_samples")
    peak = series("system/gpu_peak_mib")

    clc_values = [
        clc[s] for s in sorted(clc)
    ]

    # Exclude IFC warm-up zeros.
    ifc_values = [
        ifc[s] for s in sorted(ifc)
        if active.get(s, 0) > 0
    ]

    c = analyze(clc_values)
    f = analyze(ifc_values)

    active_rate = (
        sum(v > 0 for v in active.values())
        / len(active) * 100
    )

    peak_gib = max(peak.values()) / 1024

    print("\n" + "=" * 60)
    print("Category:", cls)
    print("CLC Steps:", len(clc_values))
    print("IFC Active Steps:", len(ifc_values))

    print(f"CLC: {c[0]:.6f} -> {c[1]:.6f}")
    print(f"CLC Reduction: {c[2]:.2f}%")
    print("CLC Window Changes (%):", c[3] * 100)
    print("CLC Stable:", c[4])

    print(f"IFC: {f[0]:.6f} -> {f[1]:.6f}")
    print(f"IFC Reduction: {f[2]:.2f}%")
    print("IFC Window Changes (%):", f[3] * 100)
    print("IFC Stable:", f[4])

    print(f"IFC Active Rate: {active_rate:.2f}%")
    print(f"Peak GPU Memory: {peak_gib:.3f} GiB")

    rows.append([
        cls,
        c[0], c[1], c[2], c[4],
        f[0], f[1], f[2], f[4],
        active_rate, peak_gib
    ])

out = root / "convergence_summary.csv"

with out.open("w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Category",
        "CLC_First", "CLC_Last",
        "CLC_Reduction_pct", "CLC_Stable",
        "IFC_First", "IFC_Last",
        "IFC_Reduction_pct", "IFC_Stable",
        "IFC_Active_pct", "Peak_GPU_GiB"
    ])

    writer.writerows(rows)

print("\n===== OVERALL SUMMARY =====")

print("CLC Stable Classes:",
      sum(r[4] for r in rows), "/ 10")

print("IFC Stable Classes:",
      sum(r[8] for r in rows), "/ 10")

print("Both Stable Classes:",
      sum(r[4] and r[8] for r in rows), "/ 10")

print("Mean Peak GPU GiB:",
      np.mean([r[10] for r in rows]))

print("Max Peak GPU GiB:",
      max(r[10] for r in rows))

print("Saved:", out)
