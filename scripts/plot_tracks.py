"""Plot ground truth against confirmed tracks written by run_scenario.

Usage: python scripts/plot_tracks.py build/tracks.csv docs/tracks.png
"""
import csv
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(csv_path: str, out_path: str) -> None:
    truth, tracks = defaultdict(list), defaultdict(list)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            target = truth if row["kind"] == "truth" else tracks
            target[int(row["id"])].append((float(row["x"]), float(row["y"])))

    fig, ax = plt.subplots(figsize=(10, 6))
    for pts in truth.values():
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="0.75", lw=4, solid_capstyle="round")
    for tid, pts in tracks.items():
        if len(pts) < 5:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, lw=1.4, label=f"track {tid}")
    ax.plot([0], [0], marker=">", color="black", ms=12, ls="none", label="ego vehicle")
    ax.set_xlabel("x forward [m]")
    ax.set_ylabel("y left [m]")
    ax.set_title("Ground truth (grey) vs fused confirmed tracks")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build/tracks.csv",
         sys.argv[2] if len(sys.argv) > 2 else "docs/tracks.png")
