"""Where do the compressed bytes go? Cost of each point under the default skeleton codec.

For every (point, dim), the order-0 entropy of the integers the codec stores (quantized
coordinates after the skeleton predictor), in bits per frame. Entropy is a stand-in for
what zstd achieves on that stream; the script reports how the sum compares with the
real compressed size, so the stand-in can be judged.

    # corpus: per-file, per-point costs to a CSV, then the figures
    python scripts/point_costs.py corpus POSE_DIR --out results/osb-2026-12/point_costs.csv.gz \
        --frame-pose POSE_FILE --figures docs/figures
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from pose_format import Pose

from pose_compression.codecs import QuantizedPoseCodec, skeleton_tree

log = logging.getLogger(__name__)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"
SEQUENTIAL = LinearSegmentedColormap.from_list("cost", ["#dce9f9", BLUE, "#0f3d73"])
DIMS = "xyz"
CODEC = QuantizedPoseCodec(predictor="parent", zstd_level=9)  # the default: 1/16 px, z 1 px

mpl.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
    }
)


def entropy_bits(values: npt.NDArray[np.int32]) -> float:
    """Order-0 entropy of a stream of integers, in bits per value."""
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def point_rows(path: str, root: str) -> list[dict]:
    raw = Path(path).read_bytes()
    pose = Pose.read(raw)
    q = CODEC.residuals(pose)[:, 0]  # first person
    frames = q.shape[0]
    total_bits = 8 * len(CODEC.encode(raw))
    rel = Path(path).relative_to(root)
    rows = []
    point = 0
    for component in pose.header.components:
        for name in component.points:
            for d in range(q.shape[-1]):
                rows.append(
                    {
                        "file": str(rel),
                        "subset": rel.parts[0],
                        "frames": frames,
                        "file_bits_per_frame": total_bits / frames,
                        "component": component.name,
                        "point": name,
                        "dim": DIMS[d],
                        "bits_per_frame": entropy_bits(q[:, point, d]),
                    }
                )
            point += 1
    return rows


def component_label(name: str) -> str:
    return {
        "POSE_LANDMARKS": "body pose",
        "FACE_LANDMARKS": "face mesh",
        "LEFT_HAND_LANDMARKS": "left hand",
        "RIGHT_HAND_LANDMARKS": "right hand",
        "POSE_WORLD_LANDMARKS": "body pose (world)",
    }.get(name, name.lower())


def fig_components(df: pd.DataFrame, out: Path) -> None:
    """Share of the bits by component and dimension, and bits per point."""
    files = df.file.nunique()
    # Weight every file by its frames, so the totals are per frame of the whole sample.
    df = df.assign(weighted=df.bits_per_frame * df.frames)
    by = df.groupby(["component", "dim"], sort=False).weighted.sum().unstack("dim")
    by = by / by.to_numpy().sum()
    points = df.groupby("component", sort=False).point.nunique()
    order = by.sum(axis=1).sort_values().index
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"wspace": 0.55, "width_ratios": [3, 2]})
    left = np.zeros(len(order))
    labels = [component_label(c) for c in order]
    for dim, color in zip(DIMS, (BLUE, ORANGE, AQUA), strict=True):
        vals = 100 * by.loc[order, dim].to_numpy()
        ax.barh(labels, vals, left=left, color=color, label=dim, height=0.65, edgecolor="white", linewidth=1)
        left += vals
    for y, total in enumerate(left):
        ax.text(total + 0.8, y, f"{total:.0f}%", va="center", color=INK2)
    ax.set_xlabel("share of coordinate bits (entropy estimate)")
    ax.set_title(f"Where the bits go, default codec, {files} OSB files")
    ax.legend(loc="lower right", title="dimension", title_fontsize=8)
    ax.grid(axis="x", color=GRID)
    ax.set_xlim(0, max(left) * 1.12)

    per_point = (100 * by.sum(axis=1) / points).loc[order]
    ax2.barh(labels, per_point, color=MUTED, height=0.65)
    for y, (c, v) in enumerate(per_point.items()):
        ax2.text(v * 1.02, y, f"{v:.2f}% ({points[c]} points)", va="center", color=INK2, fontsize=8)
    ax2.set_xlabel("share per point")
    ax2.set_title("Share per point")
    ax2.grid(axis="x", color=GRID)
    ax2.set_xlim(0, per_point.max() * 1.6)
    fig.savefig(out / "bits_by_component.png")
    plt.close(fig)


def fig_point_map(df: pd.DataFrame, pose: Pose, out: Path, frame_s: float) -> None:
    """One frame, every image point coloured by its bits per frame (x+y+z), averaged over files."""
    cost = (
        df[~df.component.str.contains("WORLD")]
        .assign(weighted=lambda d: d.bits_per_frame * d.frames)
        .groupby(["component", "point", "file"], sort=False)
        .agg(weighted=("weighted", "sum"), frames=("frames", "first"))
        .groupby(["component", "point"], sort=False)
        .sum()
    )
    cost = cost.weighted / cost.frames  # bits per frame, all dims, frame-weighted mean over files
    t = int(frame_s * pose.body.fps)
    xy = np.ma.getdata(pose.body.data)[t, 0, :, :2]
    seen = ~np.ma.getmaskarray(pose.body.data)[t, 0, :, 0]
    parent, _ = skeleton_tree(pose.header)
    pts, vals, sizes = [], [], []
    offset = 0
    for component in pose.header.components:
        n = len(component.points)
        if "WORLD" not in component.name:
            for k, name in enumerate(component.points):
                i = offset + k
                if seen[i] and (component.name, name) in cost.index:
                    pts.append(i)
                    vals.append(cost[(component.name, name)])
                    sizes.append(6 if component.name == "FACE_LANDMARKS" else 30)
        offset += n
    pts_a = np.array(pts)
    vals_a = np.array(vals)
    offsets = np.cumsum([0] + [len(c.points) for c in pose.header.components])
    span = {c.name: range(int(offsets[k]), int(offsets[k + 1])) for k, c in enumerate(pose.header.components)}
    panels = (
        (None, "Bits per frame for each point (x + y + z)"),
        ("FACE_LANDMARKS", "Face mesh, enlarged"),
        ("RIGHT_HAND_LANDMARKS", "Right hand, enlarged"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    for ax, (zoom, title) in zip(axes, panels, strict=True):
        for i in pts_a:
            p = parent[i]
            if p >= 0 and seen[p] and p in pts:
                ax.plot(*zip(xy[p], xy[i], strict=True), color=GRID, lw=0.8, zorder=1)
        big = zoom is not None
        sc = ax.scatter(
            xy[pts_a, 0],
            xy[pts_a, 1],
            c=vals_a,
            s=np.full(len(pts_a), 40) if big else sizes,
            cmap=SEQUENTIAL,
            vmin=vals_a.min(),
            vmax=vals_a.max(),
            zorder=2,
        )
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ("left", "bottom"):
            ax.spines[spine].set_visible(False)
        if big:
            inside = [i for i in pts_a if i in span[zoom]]
            f = xy[inside]
            pad = 0.06 * np.ptp(f, axis=0).max()
            ax.set_xlim(f[:, 0].min() - pad, f[:, 0].max() + pad)
            ax.set_ylim(f[:, 1].max() + pad, f[:, 1].min() - pad)
        ax.set_title(title)
    cbar = fig.colorbar(sc, ax=axes, shrink=0.6, pad=0.02)
    cbar.set_label("bits per frame", color=INK2)
    cbar.outline.set_visible(False)
    fig.savefig(out / "bits_per_point_map.png")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pose_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="CSV of per-file, per-point, per-dim costs")
    parser.add_argument("--frame-pose", type=Path, help="pose file whose frame the map is drawn on")
    parser.add_argument("--frame-s", type=float, default=14.64)
    parser.add_argument("--summary", type=Path, help="also write per-point means over all files (small CSV)")
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--pattern", default="*.pose")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.out.exists():
        df = pd.read_csv(args.out)
    else:
        files = sorted(p for p in args.pose_dir.rglob(args.pattern) if p.is_file())
        rows: list[dict] = []
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {pool.submit(point_rows, str(p), str(args.pose_dir)): p for p in files}
            for done, future in enumerate(as_completed(futures), 1):
                try:
                    rows.extend(future.result())
                except Exception:
                    log.exception("failed on %s", futures[future])
                if done % 25 == 0:
                    log.info("%d/%d files", done, len(files))
        df = pd.DataFrame(rows).sort_values(["file"], kind="stable")
        df.to_csv(args.out, index=False)

    per_file = df.groupby("file").agg(
        entropy=("bits_per_frame", "sum"), actual=("file_bits_per_frame", "first"), frames=("frames", "first")
    )
    ratio = (per_file.entropy * per_file.frames).sum() / (per_file.actual * per_file.frames).sum()
    log.info("entropy estimate / real compressed size (whole blob): %.2f", ratio)
    if args.summary:
        summary = (
            df.assign(weighted=df.bits_per_frame * df.frames)
            .groupby(["component", "point", "dim"], sort=False)
            .agg(weighted=("weighted", "sum"), frames=("frames", "sum"), files=("file", "nunique"))
        )
        summary["bits_per_frame"] = summary.weighted / summary.frames
        summary[["files", "bits_per_frame"]].round(4).to_csv(args.summary)
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        fig_components(df, args.figures)
        if args.frame_pose:
            fig_point_map(df, Pose.read(args.frame_pose.read_bytes()), args.figures, args.frame_s)


if __name__ == "__main__":
    main()
