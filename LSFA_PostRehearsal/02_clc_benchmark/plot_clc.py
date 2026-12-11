"""Plot Step 3 measurements and a separately labeled theoretical workspace model."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def plot_timings(rows, suite, x_field, x_label, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), constrained_layout=True)
    for (time_ax, memory_ax), precision in zip(axes, ("FP32", "AMP_FP16")):
        subset = [r for r in rows if r["suite"] == suite and r["precision"] == precision]
        for method, color in (("dense", "tab:blue"), ("chunked", "tab:orange")):
            group = [r for r in subset if r["method"] == method and r["status"] == "OK"]
            if not group:
                continue
            x = [int(r[x_field]) for r in group]
            time_ax.plot(x, [float(r["total_ms"]) for r in group], "o-", color=color, label=method)
            memory_ax.plot(x, [float(r["peak_allocated_bytes"])/2**20 for r in group],
                           "o-", color=color, label=f"{method} allocated")
            memory_ax.plot(x, [float(r["peak_reserved_bytes"])/2**20 for r in group],
                           "x--", color=color, label=f"{method} reserved")
        for ax, y_label in ((time_ax, "Forward + backward (ms)"), (memory_ax, "Peak CUDA memory (MiB)")):
            ax.set(title=precision, xlabel=x_label, ylabel=y_label)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            if x_field == "tile":
                ax.set_xticks([0, 512, 1024, 2048, 4096], ["Dense", "512", "1024", "2048", "4096"])
        oom = [f"{r['method']} @ {r[x_field]}" for r in subset if r["status"] == "OOM"]
        if oom:
            time_ax.text(0.03, 0.95, "OOM: " + ", ".join(oom), transform=time_ax.transAxes, va="top", fontsize=8)
    fig.suptitle(("Batch size scaling" if x_field == "batch_size" else "Tile sensitivity at N = 4,353")
                 + " · RTX 4090")
    fig.savefig(output, dpi=155)
    plt.close(fig)


def plot_equivalence(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for precision in ("FP32", "AMP_FP16"):
        group = [r for r in rows if r["precision"] == precision]
        x = [int(r["tile"]) for r in group]
        for ax, field in zip(axes, ("loss_rel_error", "q_grad_rel_l2")):
            ax.plot(x, [float(r[field]) for r in group], "o-", label=precision)
    for ax, title in zip(axes, ("Relative loss error", "Q gradient relative L2")):
        ax.set(title=title, xlabel="Tile size")
        ax.set_yscale("symlog", linthresh=1e-8)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def plot_workspace(output):
    batches = [2, 4, 8, 16]
    dense = [4 * (b * 3136)**2 / 2**20 for b in batches]
    fig, ax = plt.subplots(figsize=(6.6, 3.8), constrained_layout=True)
    ax.plot(batches, dense, "o-", label="Dense logits at N = BS × 3,136")
    ax.plot(batches, [16] * 4, "o--", label="One 2,048 × 2,048 tile")
    ax.set(title="Theoretical FP32 size of one logits matrix/tile", xlabel="Batch size", ylabel="MiB",
           yscale="log", xticks=batches)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Completed short benchmark directory")
    out = parser.parse_args().output
    rows = read_csv(out / "timing_summary.csv")
    plot_timings(rows, "batch_scaling", "batch_size", "Batch size", out / "batch_scaling.png")
    plot_timings(rows, "tile_sensitivity", "tile", "Tile size", out / "tile_sensitivity.png")
    plot_equivalence(read_csv(out / "equivalence.csv"), out / "equivalence.png")
    plot_workspace(out / "theoretical_workspace.png")


if __name__ == "__main__":
    main()
