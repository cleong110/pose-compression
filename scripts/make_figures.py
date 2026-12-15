"""Figures for the README: what each technique does, and what the benchmark found.

Usage:
    python scripts/make_figures.py results/osb-2026-12 POSE_FILE --out docs/figures

POSE_FILE is one MediaPipe Holistic .pose file used to illustrate the techniques
(the README figures use the Estonian MRK 14:3-9 passage from the OSB sample).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyzstd
from pose_format import Pose

from pose_compression.codecs import _zigzag, coordinate_steps, skeleton_tree

# Reference palette (light mode): categorical slots in fixed order, plus chart chrome.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"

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
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
        "lines.linewidth": 2,
    }
)

MAIN = "quant-0.0625px-z1px-parent-zz-shuf-zstd9"


def held_quantized(pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    """Quantized coordinates (frames, points, dims) as the codec sees them, and the mask."""
    data = np.array(np.ma.getdata(pose.body.data)[:, 0], dtype=np.float64)
    mask = np.ma.getmaskarray(pose.body.data)[:, 0, :, 0]
    for t in range(1, len(data)):
        data[t][mask[t]] = data[t - 1][mask[t]]
    steps = coordinate_steps(pose.header, 1 / 16, 1e-4, image_z_step=1.0)
    return np.round(data / steps).astype(np.int64), mask


def point_index(pose: Pose, component: str, point: str) -> int:
    offset = 0
    for c in pose.header.components:
        if c.name == component:
            return offset + c.points.index(point)
        offset += len(c.points)
    raise KeyError(f"{component}/{point}")


def fig_signals(pose: Pose, out: Path, start_s: float = 8.0, seconds: float = 4.0) -> None:
    """One fingertip's x: position, frame delta, skeleton residual."""
    q, _ = held_quantized(pose)
    parent, _ = skeleton_tree(pose.header)
    tip = point_index(pose, "RIGHT_HAND_LANDMARKS", "INDEX_FINGER_TIP")
    d = np.diff(q, axis=0, prepend=q[:1] * 0)
    residual = d.copy()
    child = np.flatnonzero(parent >= 0)
    residual[:, child] -= d[:, parent[child]]

    fps = float(pose.body.fps)
    a, b = int(start_s * fps), int((start_s + seconds) * fps)
    t = np.arange(a, b) / fps
    to_px = 1 / 16
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 5.6), sharex=True, gridspec_kw={"hspace": 0.45})
    axes[0].plot(t, q[a:b, tip, 0] * to_px, color=BLUE)
    axes[0].set_title("1. Quantized position: right index fingertip x (stored in 1/16 px units)")
    axes[0].set_ylabel("x (px)")
    lim = np.abs(d[a:b, tip, 0] * to_px).max() * 1.1
    for ax, series, title in (
        (axes[1], d[a:b, tip, 0], "2. Frame delta: change since the previous frame"),
        (axes[2], residual[a:b, tip, 0], "3. Skeleton residual: this delta minus the parent joint's delta"),
    ):
        ax.bar(t, series * to_px, width=0.8 / fps, color=BLUE)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.set_ylim(-lim, lim)
        ax.set_ylabel("px per frame")
        ax.set_title(f"{title} (mean |value| {np.abs(series).mean() * to_px:.1f} px)")
    axes[2].set_xlabel("time (s)")
    fig.suptitle(
        "What each predictor stores, for one trajectory (smaller numbers compress better)",
        x=0.125,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(out / "technique_signals.png")
    plt.close(fig)


def fig_skeleton_tree(pose: Pose, out: Path, frame_s: float = 14.64) -> None:
    """The parent links the skeleton predictor uses, drawn on one frame (upper body and hands)."""
    parent, _ = skeleton_tree(pose.header)
    t = int(frame_s * pose.body.fps)
    data = np.ma.getdata(pose.body.data)[t, 0, :, :2]
    mask = np.ma.getmaskarray(pose.body.data)[t, 0, :, 0]
    keep = set(range(point_index(pose, "POSE_LANDMARKS", "NOSE"), 23))  # head, arms, hips
    for name in ("LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS"):
        base = point_index(pose, name, "WRIST")
        keep.update(range(base, base + 21))
    face = point_index(pose, "FACE_LANDMARKS", pose.header.components[1].points[0])
    face_pts = data[face : face + 468][~mask[face : face + 468]]

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.grid(False)
    ax.scatter(face_pts[:, 0], face_pts[:, 1], s=2, color=MUTED, zorder=1, label="face mesh")
    for i in sorted(keep):
        p = parent[i]
        if p < 0 or p not in keep or mask[i] or mask[p]:
            continue
        ax.annotate(
            "",
            xy=data[i],
            xytext=data[p],
            arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 1.3, "mutation_scale": 9, "shrinkA": 2, "shrinkB": 2},
            zorder=2,
        )
    pts = np.array([data[i] for i in sorted(keep) if not mask[i]])
    ax.scatter(pts[:, 0], pts[:, 1], s=12, color=INK, zorder=3)
    nose = data[point_index(pose, "POSE_LANDMARKS", "NOSE")]
    ax.annotate(
        "root: nose",
        nose,
        xytext=(-90, 12),
        textcoords="offset points",
        color=INK2,
        arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
    )
    for name, label in (("LEFT_WRIST", "hand roots hang\noff the body wrists"),):
        w = data[point_index(pose, "POSE_LANDMARKS", name)]
        ax.annotate(
            label,
            w,
            xytext=(30, 30),
            textcoords="offset points",
            color=INK2,
            arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
        )
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Skeleton predictor: each arrow runs from a parent joint to its child")
    ax.text(
        0,
        -0.03,
        "A child stores its frame delta minus its parent's, so only the motion relative to its parent is left.\n"
        "The face mesh and the world landmarks use the same rule. One frame of the Estonian MRK 14:3-9 clip.",
        transform=ax.transAxes,
        va="top",
        color=INK2,
        fontsize=8,
    )
    fig.savefig(out / "skeleton_tree.png")
    plt.close(fig)


def fig_zigzag(pose: Pose, out: Path) -> None:
    """Compressed size of each byte plane of the frame-delta stream, with and without zigzag."""

    q, _ = held_quantized(pose)
    d = np.diff(q, axis=0, prepend=q[:1] * 0).astype(np.int32)
    stream = np.ascontiguousarray(d.transpose(1, 2, 0)).reshape(-1)
    sizes = {}
    for label, s in (("plain two's complement", stream), ("zigzag", _zigzag(stream))):
        planes = s.view(np.uint8).reshape(-1, 4).T
        sizes[label] = [len(pyzstd.compress(planes[k].tobytes(), 9)) / 1e6 for k in range(4)]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(4)
    w = 0.38
    for k, (label, color) in enumerate((("plain two's complement", MUTED), ("zigzag", BLUE))):
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), sizes[label], width=w, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", color=INK2, fontsize=8, padding=2)
    ax.set_xticks(x, ["byte 0 (low)", "byte 1", "byte 2", "byte 3 (high)"])
    ax.set_ylabel("compressed size (MB)")
    ax.set_title("Byte shuffle needs zigzag: small negative deltas fill the high bytes with 0xFF")
    ax.legend(loc="center left")
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "zigzag_byte_planes.png")
    plt.close(fig)


def totals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(point_frames=df.frames * df.people * df.points)
    g = df.groupby("codec")
    return pd.DataFrame(
        {
            "files": g.size(),
            "ratio": g.raw_bytes.sum() / g.encoded_bytes.sum(),
            "encode": g.raw_bytes.sum() / 1e6 / g.encode_s.sum(),
            "load": g.raw_bytes.sum() / 1e6 / g.load_s.sum(),
        }
    )


def fig_ladder(tot: pd.DataFrame, out: Path) -> None:
    steps = [
        ("raw", ".pose as written by pose-format"),
        ("zstd-3", "zstd on the file bytes"),
        ("quant-0.0625px-none-shuf-zstd9", "quantize to 1/16 px, byte shuffle, zstd"),
        ("quant-0.0625px-delta-shuf-zstd9", "+ frame delta (no zigzag)"),
        ("quant-0.0625px-delta-zz-shuf-zstd9", "+ zigzag"),
        ("quant-0.0625px-parent-zz-shuf-zstd9", "frame delta -> skeleton residual"),
        (MAIN, "image z at 1 px (new default)"),
        ("quant-0.0625px-noz-parent-zz-shuf-zstd9", "drop image z"),
    ]
    labels = [label for _, label in steps][::-1]
    values = [tot.loc[c, "ratio"] for c, _ in steps][::-1]
    colors = [BLUE if c == MAIN else MUTED for c, _ in steps][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.barh(labels, values, color=colors, height=0.7)
    ax.bar_label(bars, labels=[f"{v:.2f}x" for v in values], padding=3, color=INK2)
    ax.set_xlabel("compression ratio, total over 254 OSB files (higher is better)")
    ax.set_title("Each step, cumulative (x/y max error 0.03 px from step 3 on)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(values) * 1.15)
    fig.savefig(out / "ablation_ladder.png")
    plt.close(fig)


def fig_step_size(tot: pd.DataFrame, out: Path) -> None:
    steps = np.array([1 / 16, 1 / 4, 1.0])
    series = {
        "frame delta": [
            "quant-0.0625px-delta-zz-shuf-zstd9",
            "quant-0.25px-delta-zz-shuf-zstd9",
            "quant-1px-delta-zz-shuf-zstd9",
        ],
        "skeleton residual": [
            "quant-0.0625px-parent-zz-shuf-zstd9",
            "quant-0.25px-parent-zz-shuf-zstd9",
            "quant-1px-parent-zz-shuf-zstd9",
        ],
        "skeleton, z at 1 px": [MAIN, "quant-0.25px-z1px-parent-zz-shuf-zstd9", "quant-1px-parent-zz-shuf-zstd9"],
    }
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for (label, codecs), color in zip(series.items(), (MUTED, BLUE, ORANGE), strict=True):
        y = [tot.loc[c, "ratio"] for c in codecs]
        ax.plot(steps, y, marker="o", markersize=6, color=color, label=label)
        ax.annotate(
            label, (steps[0], y[0]), xytext=(-8, 0), textcoords="offset points", va="center", ha="right", color=INK2
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(steps, ["1/16 px", "1/4 px", "1 px"])
    ax.set_xlabel("x/y quantization step (max error is half a step)")
    ax.set_ylabel("compression ratio")
    ax.set_title("Coarser steps buy size; the skeleton predictor shifts the whole curve up")
    ax.set_xlim(steps[0] / 6, steps[-1] * 1.3)
    fig.savefig(out / "ratio_vs_step.png")
    plt.close(fig)


def fig_speed(tot: pd.DataFrame, out: Path) -> None:
    lossless = ["gzip-6", "zstd-3", "zstd-9", "zstd-19", "bz2-9", "xz-6"]
    pose_aware = {
        "quant-0.0625px-delta-zz-shuf-zstd9": "frame delta",
        "quant-0.0625px-parent-zz-shuf-zstd9": "skeleton",
        MAIN: "skeleton, z 1 px",
        "quant-0.0625px-parent-zz-shuf-zstd19": "skeleton, zstd-19",
    }
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    t = tot.loc[lossless]
    ax.scatter(t.encode, t.ratio, s=40, color=MUTED, label="general-purpose, lossless", zorder=3)
    for name, row in t.iterrows():
        ax.annotate(name, (row.encode, row.ratio), xytext=(5, -10), textcoords="offset points", color=INK2, fontsize=8)
    p = tot.loc[list(pose_aware)]
    ax.scatter(p.encode, p.ratio, s=40, color=BLUE, label="pose-aware, 1/16 px", zorder=3)
    for name, row in p.iterrows():
        ax.annotate(
            pose_aware[name], (row.encode, row.ratio), xytext=(5, 4), textcoords="offset points", color=INK2, fontsize=8
        )
    ax.set_xscale("log")
    ax.set_xlabel("encode throughput, MB of .pose per second per core (log)")
    ax.set_ylabel("compression ratio")
    ax.set_title("Size against encode speed (bz2, xz and zstd-19 on a 51-file subsample)")
    ax.legend(loc="center left")
    fig.savefig(out / "ratio_vs_speed.png")
    plt.close(fig)


def fig_languages(df: pd.DataFrame, out: Path) -> None:
    codecs = {"zstd-3": "zstd-3", "quant-0.0625px-delta-zz-shuf-zstd9": "frame delta", MAIN: "skeleton, z 1 px"}
    sub = df[df.codec.isin(codecs)]
    g = sub.groupby(["subset", "codec"])
    table = (g.raw_bytes.sum() / g.encoded_bytes.sum()).unstack("codec")[list(codecs)]
    table = table.sort_values(MAIN)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    y = np.arange(len(table))
    for (codec, label), color in zip(codecs.items(), (MUTED, ORANGE, BLUE), strict=True):
        ax.scatter(table[codec], y, s=36, color=color, label=label, zorder=3, edgecolors="white", linewidths=1)
    ax.set_yticks(y, table.index)
    ax.set_xlabel("compression ratio, total per language (15 files each)")
    ax.set_title("Consistent across all 17 OSB languages")
    ax.legend(loc="center", bbox_to_anchor=(0.32, 0.5))
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "ratio_by_language.png")
    plt.close(fig)


def fig_smoothing(smooth: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.6, 0.6, len(smooth))  # spread overlapping files sideways
    for col, label, color in (("w9_saving", "window 9", ORANGE), ("w5_saving", "window 5", BLUE)):
        ax.scatter(smooth.fps + jitter, 100 * smooth[col], s=16, color=color, alpha=0.8, label=label, zorder=3)
    ax.set_xlabel("frames per second (points spread sideways to show overlap)")
    ax.set_ylabel("size saved by smoothing (%)")
    ax.set_title("Savitzky-Golay smoothing before quantizing: small savings, larger at 60 fps")
    ax.legend(loc="upper left")
    fig.savefig(out / "smoothing_vs_fps.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="folder with osb_results.csv.gz and smooth_by_fps.csv")
    parser.add_argument("pose", type=Path, help="a MediaPipe Holistic .pose file for the technique figures")
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pose = Pose.read(args.pose.read_bytes())
    fig_signals(pose, args.out)
    fig_skeleton_tree(pose, args.out)
    fig_zigzag(pose, args.out)

    df = pd.read_csv(args.results / "osb_results.csv.gz")
    tot = totals(df)
    fig_ladder(tot, args.out)
    fig_step_size(tot, args.out)
    fig_speed(tot, args.out)
    fig_languages(df, args.out)
    fig_smoothing(pd.read_csv(args.results / "smooth_by_fps.csv"), args.out)
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
