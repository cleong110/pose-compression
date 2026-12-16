"""Which hand does the signing, and how often do the hands mirror each other (issue #13)?

Dominant hand follows the idea in DEFI-COLaF/sign-similarity
(feature_extraction/pose_estimation/zelinka/dominant_hand.py): the hand whose wrist moves faster is
dominant. Their rule averages speed over the frames where a hand is detected; here a hand that is
not detected counts as still (it is usually lowered out of frame), so the score is the wrist's
path length per second of video. Both are reported, with the share of 2 s windows where the other
hand dominates: a high share suggests a change of signer or of handedness within the video.

Wrist positions are smoothed over 0.2 s first, so that tracking jitter does not count as motion.

Symmetry: in windows where both hands move (mean wrist speed above 0.3 shoulder widths/s and
detected in 80% of frames), the left and right wrist velocities are correlated twice, once with
the right hand's x mirrored about the body (mirrored motion, as in many two-handed signs) and once
as is (parallel motion). A window counts as mirrored or parallel when that correlation is over 0.5.

    python scripts/dominant_hand.py POSE_DIR --out dominant_hand.csv --figures docs/figures
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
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
WINDOW_S = 2.0
SMOOTH_S = 0.2  # moving-average length applied to wrist positions before taking speeds
MOVING = 0.3  # shoulder widths per second: a hand moving less than this in a window is "still"
SEEN = 0.8  # share of a window's frames a hand must be detected in to count for symmetry
LINKED = 0.5  # velocity correlation for a window to count as mirrored or parallel
DOMINATES = 0.65  # a hand dominates a window when it covers this share of the two hands' path
WINDOW_KINDS = ("right hand leads", "left hand leads", "both, mirrored", "both, parallel", "both, other", "still")
FloatArray = npt.NDArray[np.float64]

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


def _point(pose: Pose, component: str, name: str) -> FloatArray:
    start = 0
    for c in pose.header.components:
        if c.name == component:
            i = start + c.points.index(name)
            xy = np.ma.getdata(pose.body.data)[:, 0, i, :2].astype(np.float64)
            seen = ~np.ma.getmaskarray(pose.body.data)[:, 0, i, 0]
            return np.where(seen[:, None], xy, np.nan)
        start += len(c.points)
    raise KeyError(component)


def wrists(pose: Pose) -> tuple[FloatArray, FloatArray, float]:
    """Hand-model wrist velocities (frames - 1, 2) for the signer's left and right hand, in shoulder widths
    per second with x pointing to the signer's left, and the fps. NaN where a wrist is missing in either frame.

    MediaPipe's LEFT_HAND is the signer's left hand (the one on the image's right when facing the camera).
    """
    fps = float(pose.body.fps)
    ls, rs = _point(pose, "POSE_LANDMARKS", "LEFT_SHOULDER"), _point(pose, "POSE_LANDMARKS", "RIGHT_SHOULDER")
    sw = float(np.nanmedian(np.linalg.norm(ls - rs, axis=1)))
    if not np.isfinite(sw) or sw <= 0:
        sw = float(pose.header.dimensions.width) / 4
    n = max(1, round(SMOOTH_S * fps))
    left = np.diff(_smooth(_point(pose, "LEFT_HAND_LANDMARKS", "WRIST"), n), axis=0) * fps / sw
    right = np.diff(_smooth(_point(pose, "RIGHT_HAND_LANDMARKS", "WRIST"), n), axis=0) * fps / sw
    return left, right, fps


def _smooth(xy: FloatArray, n: int) -> FloatArray:
    """Centred moving average over n frames, ignoring missing frames; NaN where the frame itself is missing.

    Without it, tracking jitter alone moves a still wrist at about the speed threshold, and path length
    is dominated by jitter rather than signing.
    """
    ok = np.isfinite(xy[:, :1])
    kernel = np.ones(n)
    num = np.stack([np.convolve(np.where(ok[:, 0], xy[:, d], 0.0), kernel, "same") for d in range(2)], axis=1)
    den = np.convolve(ok[:, 0].astype(np.float64), kernel, "same")[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, num / den, np.nan)


def _corr(a: FloatArray, b: FloatArray) -> float:
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    den = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def classify_window(left: FloatArray, right: FloatArray) -> tuple[str, float, float]:
    """Kind of a window (see WINDOW_KINDS), and its mirrored and parallel correlations (NaN if not both)."""
    sl = np.nan_to_num(np.linalg.norm(left, axis=1))
    sr = np.nan_to_num(np.linalg.norm(right, axis=1))
    ml, mr = sl.mean(), sr.mean()
    if max(ml, mr) < MOVING:
        return "still", np.nan, np.nan
    both_seen = np.isfinite(left[:, 0]) & np.isfinite(right[:, 0])
    if min(ml, mr) >= MOVING and both_seen.mean() >= SEEN:
        lv, rv = left[both_seen], right[both_seen]
        mirrored = _corr(lv, rv * np.array([-1.0, 1.0]))
        parallel = _corr(lv, rv)
        if mirrored > LINKED:
            return "both, mirrored", mirrored, parallel
        if parallel > LINKED:
            return "both, parallel", mirrored, parallel
        if max(ml, mr) / (ml + mr) < DOMINATES:
            return "both, other", mirrored, parallel
    return ("right hand leads" if mr > ml else "left hand leads"), np.nan, np.nan


def file_row(path: str, root: str) -> dict[str, object]:
    pose = Pose.read(Path(path).read_bytes())
    rel = Path(path).relative_to(root)
    left, right, fps = wrists(pose)
    sl, sr = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
    seconds = len(sl) / fps
    path_l, path_r = np.nansum(sl) / fps, np.nansum(sr) / fps  # shoulder widths travelled
    row: dict[str, object] = {
        "file": str(rel),
        "subset": rel.parts[0],
        "seconds": seconds,
        # path length per second of video (missing = still)
        "left_activity": path_l / seconds,
        "right_activity": path_r / seconds,
        "right_share": path_r / (path_l + path_r) if path_l + path_r > 0 else np.nan,
        # DEFI-COLaF's rule: mean speed over frames where the hand is detected
        "left_mean_speed_seen": float(np.nanmean(sl)) if np.isfinite(sl).any() else np.nan,
        "right_mean_speed_seen": float(np.nanmean(sr)) if np.isfinite(sr).any() else np.nan,
    }
    row["dominant"] = "right" if row["right_share"] >= 0.5 else "left"
    row["dominant_seen_rule"] = "left" if row["left_mean_speed_seen"] > row["right_mean_speed_seen"] else "right"
    n = max(1, round(WINDOW_S * fps))
    kinds, mirrored, parallel = [], [], []
    for s in range(0, len(sl) - n + 1, n):
        k, m, p = classify_window(left[s : s + n], right[s : s + n])
        kinds.append(k)
        if np.isfinite(m):
            mirrored.append(m)
            parallel.append(p)
    counts = pd.Series(kinds).value_counts()
    for k in WINDOW_KINDS:
        row[f"windows_{k}"] = int(counts.get(k, 0))
    one = {"right": counts.get("right hand leads", 0), "left": counts.get("left hand leads", 0)}
    other = "left" if row["dominant"] == "right" else "right"
    row["other_hand_leads_share"] = one[other] / (one["right"] + one["left"]) if one["right"] + one["left"] else np.nan
    row["both_windows_mirrored_corr_median"] = float(np.median(mirrored)) if mirrored else np.nan
    row["both_windows_parallel_corr_median"] = float(np.median(parallel)) if parallel else np.nan
    return row


def fig_dominance(df: pd.DataFrame, out: Path) -> None:
    order = df.groupby("subset")["right_share"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 4.2))
    rng = np.random.default_rng(0)
    for i, s in enumerate(order):
        v = 100 * df.loc[df["subset"] == s, "right_share"].dropna()
        y = i + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(v, y, s=22, color=np.where(v >= 50, BLUE, ORANGE), edgecolor="white", lw=0.8, zorder=3)
        ax.plot(v.median(), i, "|", color=INK, ms=14, mew=2, zorder=4)
    ax.axvline(50, color=AXIS, lw=1)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0, 100)
    ax.set_xlabel("right hand's share of the two wrists' path (%; dot = video, bar = median)")
    ax.text(51, len(order) - 0.4, "right hand dominant →", color=BLUE, fontsize=8)
    ax.text(49, len(order) - 0.4, "← left hand dominant", color=ORANGE, fontsize=8, ha="right")
    ax.set_ylim(-0.6, len(order))
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Which hand does the signing")
    fig.savefig(out / "dominant_hand_by_language.png")
    plt.close(fig)


def fig_windows(df: pd.DataFrame, out: Path) -> None:
    cols = [f"windows_{k}" for k in WINDOW_KINDS]
    by = df.groupby("subset")[cols].sum()
    share = 100 * by.div(by.sum(axis=1), axis=0)
    share = share.sort_values("windows_both, mirrored")
    colors = (BLUE, ORANGE, AQUA, "#0f3d73", MUTED, GRID)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    left = np.zeros(len(share))
    for c, color, k in zip(cols, colors, WINDOW_KINDS, strict=True):
        ax.barh(range(len(share)), share[c], left=left, color=color, height=0.75, label=k, edgecolor="white", lw=1)
        left += share[c].to_numpy()
    ax.set_yticks(range(len(share)), share.index)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"share of {WINDOW_S:g} s windows (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, fontsize=8)
    fig.savefig(out / "hand_use_windows_by_language.png")
    plt.close(fig)


def fig_examples(paths: Sequence[Path], out: Path, seconds: float = 12.0) -> None:
    """Per video: both wrists' speed over a stretch, and where each wrist spends the video."""
    fig, axes = plt.subplots(len(paths), 2, figsize=(12, 2.9 * len(paths)),
                             gridspec_kw={"width_ratios": [2.4, 1], "hspace": 0.6, "wspace": 0.1})  # fmt: skip
    for row, path in zip(np.atleast_2d(axes), paths, strict=True):
        pose = Pose.read(path.read_bytes())
        left, right, fps = wrists(pose)
        sl, sr = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
        share = np.nansum(sr) / (np.nansum(sl) + np.nansum(sr))
        n = round(seconds * fps)
        # the stretch with the most motion of both hands together, so there is something to see
        act = np.convolve(np.nan_to_num(sl) + np.nan_to_num(sr), np.ones(n), "valid")
        start = int(np.argmax(act)) if len(act) else 0
        t = np.arange(start, start + min(n, len(sl))) / fps
        ax = row[0]
        for sp, color, label in ((sr, BLUE, "right hand"), (sl, ORANGE, "left hand")):
            ax.plot(t, sp[start : start + len(t)], color=color, lw=1.4, label=label)
        ax.set_ylabel("wrist speed\n(shoulder widths/s)")
        ax.set_xlabel("time (s)")
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(bottom=0)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        name = path.name.split("_language_")[-1].replace(".pose-mediapipe.pose", "")
        ax.set_title(f"{path.parent.name} {name}: right hand {100 * share:.0f}% of wrist path", fontsize=9)
        ax.legend(loc="upper right", ncols=2, fontsize=8)
        # wrist positions over the whole video, relative to the shoulder midpoint, as the camera sees them
        ls, rs = _point(pose, "POSE_LANDMARKS", "LEFT_SHOULDER"), _point(pose, "POSE_LANDMARKS", "RIGHT_SHOULDER")
        mid = (ls + rs) / 2
        sw = float(np.nanmedian(np.linalg.norm(ls - rs, axis=1)))
        ax = row[1]
        for comp, color in (("RIGHT_HAND_LANDMARKS", BLUE), ("LEFT_HAND_LANDMARKS", ORANGE)):
            xy = (_point(pose, comp, "WRIST") - mid) / sw
            ax.scatter(xy[::3, 0], xy[::3, 1], s=5, color=color, alpha=0.25, lw=0, rasterized=True)
        ax.plot([-0.5, 0.5], [0, 0], color=INK, lw=2)
        ax.text(0, -0.12, "shoulders", ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(1.9, -0.9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title("where each wrist is, whole video\n(camera view: signer's right hand on the left)", fontsize=9)
    fig.savefig(out / "dominant_hand_examples.png")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="directory searched recursively for .pose files")
    ap.add_argument("--out", type=Path, required=True, help="CSV, one row per file")
    ap.add_argument(
        "--figures", type=Path, help="write dominant_hand_by_language.png and hand_use_windows_by_language.png"
    )
    ap.add_argument("--examples", type=Path, nargs="*", default=[], help=".pose files for dominant_hand_examples.png")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paths = sorted(str(p) for p in args.root.rglob("*.pose"))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(file_row, paths, [str(args.root)] * len(paths), chunksize=4))
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, float_format="%.4g")
    agree = (df["dominant"] == df["dominant_seen_rule"]).mean()
    print(f"files {len(df)}; right-dominant {100 * (df['dominant'] == 'right').mean():.1f}%; "
          f"agreement with the detected-frames rule {100 * agree:.1f}%")  # fmt: skip
    cols = [f"windows_{k}" for k in WINDOW_KINDS]
    tot = df[cols].sum()
    print((100 * tot / tot.sum()).round(1).to_string())
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        fig_dominance(df, args.figures)
        fig_windows(df, args.figures)
        if args.examples:
            fig_examples(args.examples, args.figures)


if __name__ == "__main__":
    main()
