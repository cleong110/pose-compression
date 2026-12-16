"""Tracking glitches in MediaPipe Holistic .pose files: one-frame spikes and left/right hand swaps.

* **Spike**: a point is far off its path for a single frame. Frame t is a spike when
  the point is more than ``SPIKE`` shoulder widths from where a straight line between
  the nearest detections before and after (within 3 frames) puts it, and that
  deviation is more than ``RETURN`` times the distance between those two detections.
  Checked for the body-pose wrists and the two hand-model wrists.
* **Hand swap**: the hand model's left hand sits on the body pose's right wrist, or
  the other way round (MediaPipe labelled the hand with the wrong side). Counted only
  when the body-pose wrists are well apart, so that "closer to the other wrist" means
  something.
* **Duplicate hand**: the left and right hand models are the same hand detected twice:
  their 21 points coincide (mean distance under ``SAME_HAND`` shoulder widths). Two
  real hands touching still differ in finger positions, so they do not count.
* **Parasite hand**: a hand detected in under 10% of the frames, the rule used by
  DEFI-COLaF/sign-similarity (correct_2D_pose.py) to drop it as noise.

Distances are in shoulder widths (body pose, per frame), so the thresholds do not depend
on resolution or on how far the signer stands from the camera.

    python scripts/tracking_glitches.py POSE_DIR --out results/osb-2026-12/tracking_glitches.csv --figures docs/figures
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
from pose_format import Pose

log = logging.getLogger(__name__)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"

SPIKE = 0.4  # shoulder widths, each way
RETURN = 0.5  # deviation must also exceed this fraction of the motion across the gap
SEPARATED = 0.5  # shoulder widths between the body-pose wrists for a swap to count
ON_WRIST = 0.5  # shoulder widths: a hand within this of a body-pose wrist "sits on" it
PARASITE = 0.10  # fraction of frames
SAME_HAND = 0.03  # shoulder widths, mean over the 21 hand points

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


class Tracks:
    """x/y tracks (frames, 2) with NaN where not detected, first person only."""

    def __init__(self, pose: Pose) -> None:
        data = np.ma.getdata(pose.body.data)[:, 0, :, :2].astype(np.float64)
        seen = ~np.ma.getmaskarray(pose.body.data)[:, 0, :, 0]
        self.xy = np.where(seen[..., None], data, np.nan)
        self.offset: dict[str, int] = {}
        self.points: dict[str, list[str]] = {}
        offset = 0
        for c in pose.header.components:
            self.offset[c.name] = offset
            self.points[c.name] = list(c.points)
            offset += len(c.points)
        self.fps = float(pose.body.fps)

    def hand(self, side: str) -> npt.NDArray[np.float64]:
        """All 21 points of one hand model, (frames, 21, 2)."""
        start = self.offset[f"{side}_HAND_LANDMARKS"]
        return self.xy[:, start : start + 21]

    def __call__(self, component: str, point: str) -> npt.NDArray[np.float64]:
        return self.xy[:, self.offset[component] + self.points[component].index(point)]


def spikes(track: npt.NDArray[np.float64], scale: npt.NDArray[np.float64], gap: int = 3) -> npt.NDArray[np.bool_]:
    """Frames where a point sits far off the path between its neighbouring detections.

    The neighbours are the nearest detected frames before and after, within ``gap``
    frames, so a point that reappears in the wrong place for one frame after a dropout
    still counts. The expected position is linear in time between them.
    """
    n = len(track)
    if n < 3:
        return np.zeros(n, dtype=bool)
    seen = np.isfinite(track[:, 0])
    index = pd.Series(np.where(seen, np.arange(n), np.nan))
    prev = index.shift(1).ffill(limit=gap - 1).to_numpy()
    nxt = index.shift(-1).bfill(limit=gap - 1).to_numpy()
    ok = seen & np.isfinite(prev) & np.isfinite(nxt)
    out = np.zeros(n, dtype=bool)
    i = np.flatnonzero(ok)
    p, q = prev[i].astype(int), nxt[i].astype(int)
    w = ((i - p) / (q - p))[:, None]
    expected = track[p] + w * (track[q] - track[p])
    deviation = np.linalg.norm(track[i] - expected, axis=1)
    span = np.linalg.norm(track[q] - track[p], axis=1)
    out[i] = (deviation > SPIKE * scale[i]) & (deviation > RETURN * span)
    return out


def analyse(pose: Pose) -> dict[str, object]:
    t = Tracks(pose)
    ls, rs = t("POSE_LANDMARKS", "LEFT_SHOULDER"), t("POSE_LANDMARKS", "RIGHT_SHOULDER")
    shoulder = np.linalg.norm(ls - rs, axis=1)
    # A frame without shoulders gets the clip's median width.
    shoulder = np.where(np.isfinite(shoulder) & (shoulder > 0), shoulder, np.nanmedian(shoulder))
    pose_l, pose_r = t("POSE_LANDMARKS", "LEFT_WRIST"), t("POSE_LANDMARKS", "RIGHT_WRIST")
    hand_l, hand_r = t("LEFT_HAND_LANDMARKS", "WRIST"), t("RIGHT_HAND_LANDMARKS", "WRIST")
    seen_l, seen_r = np.isfinite(hand_l[:, 0]), np.isfinite(hand_r[:, 0])

    def dist(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
        return np.linalg.norm(a - b, axis=1) / shoulder

    apart = dist(pose_l, pose_r) > SEPARATED
    with np.errstate(invalid="ignore"):
        swap_l = apart & (dist(hand_l, pose_r) < dist(hand_l, pose_l)) & (dist(hand_l, pose_r) < ON_WRIST)
        swap_r = apart & (dist(hand_r, pose_l) < dist(hand_r, pose_r)) & (dist(hand_r, pose_l) < ON_WRIST)
        gap = np.linalg.norm(t.hand("LEFT") - t.hand("RIGHT"), axis=2)  # NaN unless both hands are seen
        both = np.isfinite(gap).any(axis=1)
        mean_gap = np.full(len(gap), np.inf)
        mean_gap[both] = np.nanmean(gap[both], axis=1)
        duplicate = mean_gap / shoulder < SAME_HAND
    frames = len(shoulder)
    return {
        "frames": frames,
        "fps": t.fps,
        "minutes": frames / t.fps / 60,
        "left_hand_seen": float(seen_l.mean()),
        "right_hand_seen": float(seen_r.mean()),
        "parasite_left": bool(0 < seen_l.mean() < PARASITE),
        "parasite_right": bool(0 < seen_r.mean() < PARASITE),
        "spikes_pose_wrists": int(spikes(pose_l, shoulder).sum() + spikes(pose_r, shoulder).sum()),
        "spikes_hand_wrists": int(spikes(hand_l, shoulder).sum() + spikes(hand_r, shoulder).sum()),
        "swap_frames": int((swap_l | swap_r).sum()),
        "duplicate_hand_frames": int(duplicate.sum()),
        "both_hands_seen_frames": int((seen_l & seen_r).sum()),
    }


def file_row(path: str, root: str) -> dict[str, object]:
    pose = Pose.read(Path(path).read_bytes())
    rel = Path(path).relative_to(root)
    return {"file": str(rel), "subset": rel.parts[0], **analyse(pose)}


def fig_rates(df: pd.DataFrame, out: Path) -> None:
    by = df.groupby("subset")
    minutes = by.minutes.sum()
    rates = pd.DataFrame(
        {
            "hand-wrist spikes": by.spikes_hand_wrists.sum() / minutes,
            "body-wrist spikes": by.spikes_pose_wrists.sum() / minutes,
        }
    )
    swap = 100 * by.swap_frames.sum() / by.frames.sum()
    dup = 100 * by.duplicate_hand_frames.sum() / by.frames.sum()
    order = rates.sum(axis=1).sort_values().index
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 5), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(order))
    h = 0.38
    ax.barh(y + h / 2, rates.loc[order, "hand-wrist spikes"], height=h, color=BLUE, label="hand-model wrists")
    ax.barh(y - h / 2, rates.loc[order, "body-wrist spikes"], height=h, color=ORANGE, label="body-pose wrists")
    ax.set_yticks(y, order)
    ax.set_xlabel("one-frame spikes per minute of video")
    ax.set_title("Spikes: a wrist is off its path for one frame")
    ax.legend(loc="lower right")
    ax.grid(axis="x", color=GRID)
    ax2.barh(y + h / 2, swap.loc[order], height=h, color=BLUE, label="hand on the other side's wrist")
    ax2.barh(y - h / 2, dup.loc[order], height=h, color=ORANGE, label="same hand detected twice")
    ax2.set_xlabel("% of frames")
    ax2.set_title("Left/right hand mix-ups")
    ax2.legend(loc="lower right")
    ax2.grid(axis="x", color=GRID)
    fig.suptitle(
        f"Tracking glitches by language, {df.file.nunique()} OSB files ({df.minutes.sum():.0f} minutes)",
        x=0.125,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(out / "tracking_glitches_by_language.png")
    plt.close(fig)


def fig_example(pose: Pose, title: str, out: Path, window_s: float = 20.0) -> None:
    """Wrist x over time for the stretch of one clip with the most glitches, glitches marked."""
    t = Tracks(pose)
    ls, rs = t("POSE_LANDMARKS", "LEFT_SHOULDER"), t("POSE_LANDMARKS", "RIGHT_SHOULDER")
    shoulder = np.linalg.norm(ls - rs, axis=1)
    shoulder = np.where(np.isfinite(shoulder) & (shoulder > 0), shoulder, np.nanmedian(shoulder))
    series = {
        "left hand (hand model)": (t("LEFT_HAND_LANDMARKS", "WRIST"), BLUE),
        "left wrist (body pose)": (t("POSE_LANDMARKS", "LEFT_WRIST"), MUTED),
        "right hand (hand model)": (t("RIGHT_HAND_LANDMARKS", "WRIST"), ORANGE),
        "right wrist (body pose)": (t("POSE_LANDMARKS", "RIGHT_WRIST"), MUTED),
    }
    marks = np.zeros(len(shoulder))
    for track, _ in series.values():
        marks += spikes(track, shoulder)
    n = int(window_s * t.fps)
    counts = np.convolve(marks, np.ones(n), mode="valid") if len(marks) > n else np.array([marks.sum()])
    start = int(np.argmax(counts))
    sl = slice(start, start + n)
    time = np.arange(len(shoulder))[sl] / t.fps
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"hspace": 0.35})
    for ax, side in zip(axes, ("left", "right"), strict=True):
        for name, (track, color) in series.items():
            if not name.startswith(side):
                continue
            ax.plot(time, track[sl, 0], color=color, lw=2 if "hand model" in name else 1.5, label=name)
            hit = spikes(track, shoulder)[sl]
            ax.scatter(time[hit], track[sl, 0][hit], s=40, facecolor="none", edgecolor=INK, lw=1.2, zorder=3)
        ax.set_ylabel("x (px)")
        ax.set_title(f"{side.capitalize()} wrist")
        ax.grid(color=GRID)
        ax.legend(loc="upper right", ncols=2)
    axes[-1].set_xlabel("time (s); circles: detected spikes; gaps: not detected")
    fig.suptitle(title, x=0.125, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.savefig(out / "tracking_glitches_example.png")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pose_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--example", type=Path, help="pose file for the example figure (default: most spikes/min)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--pattern", default="*.pose")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.out.exists():
        df = pd.read_csv(args.out)
    else:
        files = sorted(p for p in args.pose_dir.rglob(args.pattern) if p.is_file())
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {pool.submit(file_row, str(p), str(args.pose_dir)): p for p in files}
            for done, future in enumerate(as_completed(futures), 1):
                try:
                    rows.append(future.result())
                except Exception:
                    log.exception("failed on %s", futures[future])
                if done % 25 == 0:
                    log.info("%d/%d files", done, len(files))
        df = pd.DataFrame(rows).sort_values("file")
        df.to_csv(args.out, index=False)

    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        fig_rates(df, args.figures)
        if args.example:
            example = args.example
        else:
            rate = (df.spikes_hand_wrists + df.spikes_pose_wrists) / df.minutes
            example = args.pose_dir / df.loc[rate.idxmax(), "file"]
        fig_example(Pose.read(example.read_bytes()), f"Tracking glitches: {example.name}", args.figures)


if __name__ == "__main__":
    main()
