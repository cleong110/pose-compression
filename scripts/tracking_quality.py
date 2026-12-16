"""Per-video tracking quality: when each part is detected, and how well two detectors agree.

* **Detection timeline** (issue #9): for every frame, whether MediaPipe found the face,
  the left hand and the right hand. Dropouts, title cards and changes of signer show up
  as gaps.
* **Wrist agreement** (issue #10): the body-pose model and the hand model both place each
  wrist. Their distance, in shoulder widths, is a cheap per-frame quality score: large
  when one of them is wrong (or tracking a different person).

    python scripts/tracking_quality.py POSE_DIR --out results/osb-2026-12/tracking_quality.csv --figures docs/figures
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
PARTS = (("face", "FACE_LANDMARKS", "1"), ("left hand", "LEFT_HAND_LANDMARKS", "WRIST"),
         ("right hand", "RIGHT_HAND_LANDMARKS", "WRIST"))  # fmt: skip
OFF = 0.5  # shoulder widths: a hand wrist this far from its body-pose wrist is "off its arm"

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


def _index(pose: Pose, component: str, point: str) -> int:
    start = 0
    for c in pose.header.components:
        if c.name == component:
            return start + c.points.index(point)
        start += len(c.points)
    raise KeyError(component)


def presence(pose: Pose) -> dict[str, npt.NDArray[np.bool_]]:
    seen = ~np.ma.getmaskarray(pose.body.data)[:, 0, :, 0]
    return {label: seen[:, _index(pose, c, p)] for label, c, p in PARTS}


def wrist_gap(pose: Pose) -> dict[str, npt.NDArray[np.float64]]:
    """Hand-model wrist to body-pose wrist distance, in shoulder widths (NaN if either is missing)."""
    data = np.ma.getdata(pose.body.data)[:, 0, :, :2].astype(np.float64)
    seen = ~np.ma.getmaskarray(pose.body.data)[:, 0, :, 0]
    xy = np.where(seen[..., None], data, np.nan)

    def at(c: str, p: str) -> npt.NDArray[np.float64]:
        return xy[:, _index(pose, c, p)]

    shoulder = np.linalg.norm(at("POSE_LANDMARKS", "LEFT_SHOULDER") - at("POSE_LANDMARKS", "RIGHT_SHOULDER"), axis=1)
    shoulder = np.where(np.isfinite(shoulder) & (shoulder > 0), shoulder, np.nanmedian(shoulder))
    return {
        side: np.linalg.norm(
            at(f"{side.upper()}_HAND_LANDMARKS", "WRIST") - at("POSE_LANDMARKS", f"{side.upper()}_WRIST"), axis=1
        )
        / shoulder
        for side in ("left", "right")
    }


def file_row(path: str, root: str) -> dict[str, object]:
    pose = Pose.read(Path(path).read_bytes())
    rel = Path(path).relative_to(root)
    seen = presence(pose)
    gaps = wrist_gap(pose)
    row: dict[str, object] = {
        "file": str(rel),
        "subset": rel.parts[0],
        "part": next(
            (k for k in ("topic", "dialogue", "more_info", "intro", "passage", "bible", "story") if k in rel.name),
            "other",
        ),
        "frames": len(next(iter(seen.values()))),
        "fps": float(pose.body.fps),
    }
    for label, s in seen.items():
        row[f"{label.replace(' ', '_')}_seen"] = float(s.mean())
        # Dropouts: how many times detection stops (a run of seen frames ends before the video does).
        row[f"{label.replace(' ', '_')}_dropouts"] = int(np.sum(s[:-1] & ~s[1:]))
    for side, g in gaps.items():
        valid = g[np.isfinite(g)]
        row[f"{side}_wrist_gap_median"] = float(np.median(valid)) if valid.size else np.nan
        row[f"{side}_wrist_gap_p95"] = float(np.percentile(valid, 95)) if valid.size else np.nan
        row[f"{side}_off_arm"] = float((valid > OFF).mean()) if valid.size else np.nan
    return row


def fig_timelines(df: pd.DataFrame, root: Path, out: Path, rows: int = 10) -> None:
    """Detection strips for a selection of videos: worst face and hand detection, dialogue and topic parts, typical."""
    picks: list[str] = []

    def add(files: Sequence[str]) -> None:
        for f in files:
            if f not in picks and len(picks) < rows:
                picks.append(f)
                return

    add(df.sort_values("face_seen").file)
    add(df.assign(h=df.left_hand_seen + df.right_hand_seen).sort_values("h").file)
    add(df[df.part == "dialogue"].sort_values("frames", ascending=False).file)
    add(df[df.part == "dialogue"].sort_values("left_off_arm", ascending=False).file)
    add(df[df.part == "topic"].sort_values("frames", ascending=False).file)
    add(df.sort_values("right_off_arm", ascending=False).file)
    typical = df[df.part.isin(["passage", "bible", "story"])].sort_values("frames")
    for f in typical.file.iloc[:: max(1, len(typical) // 4)]:
        add([f])
    fig, axes = plt.subplots(len(picks), 1, figsize=(12, 0.62 * len(picks) + 0.8), sharex=True)
    colors = {"face": AQUA, "left hand": BLUE, "right hand": ORANGE}
    for ax, f in zip(np.atleast_1d(axes), picks, strict=True):
        pose = Pose.read((root / f).read_bytes())
        seen = presence(pose)
        n = len(seen["face"])
        t = np.linspace(0, 1, n)
        for k, (label, s) in enumerate(seen.items()):
            ax.fill_between(t, 2 - k, 2 - k + 0.8, where=s, step="post", color=colors[label], linewidth=0)
        ax.set_ylim(-0.1, 2.9)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        name = Path(f).name.replace(".pose-mediapipe.pose", "")
        title = name.split("sign_language_", 1)[-1].replace("_", " ")
        short = f"{name.split('_', 1)[0]}  {title[:55]}"
        ax.text(-0.005, 0.5, f"{short}\n{n / pose.body.fps / 60:.1f} min", transform=ax.transAxes, ha="right",
                va="center", fontsize=7, color=INK2)  # fmt: skip
    handles = [mpl.patches.Patch(color=c, label=label) for label, c in colors.items()]
    fig.legend(handles=handles, loc="upper right", ncols=3, bbox_to_anchor=(0.9, 1.0))
    np.atleast_1d(axes)[-1].set_xlabel("fraction of the video (coloured: detected)")
    fig.suptitle("When MediaPipe sees the face and each hand", x=0.125, ha="left", fontsize=11, fontweight="bold",
                 color=INK)  # fmt: skip
    fig.savefig(out / "detection_timelines.png")
    plt.close(fig)


def fig_quality(df: pd.DataFrame, out: Path) -> None:
    by = df.groupby("subset")
    seen = pd.DataFrame(
        {k: by[f"{k.replace(' ', '_')}_seen"].mean() * 100 for k in ("face", "left hand", "right hand")}
    )
    off = pd.DataFrame(
        {
            "left": 100
            * by.apply(lambda g: np.average(g.left_off_arm.fillna(0), weights=g.frames), include_groups=False),
            "right": 100
            * by.apply(lambda g: np.average(g.right_off_arm.fillna(0), weights=g.frames), include_groups=False),
        }
    )
    order = seen.mean(axis=1).sort_values().index
    y = np.arange(len(order))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 5), sharey=True, gridspec_kw={"wspace": 0.08})
    for (label, color), dy in zip((("face", AQUA), ("left hand", BLUE), ("right hand", ORANGE)), (0.27, 0, -0.27),
                                  strict=True):  # fmt: skip
        ax.barh(y + dy, seen.loc[order, label], height=0.25, color=color, label=label)
    ax.set_yticks(y, order)
    ax.set_xlabel("% of frames detected (mean over files)")
    ax.set_title("Detection rate")
    ax.legend(loc="lower left", ncols=3, bbox_to_anchor=(0, -0.28))
    ax.grid(axis="x", color=GRID)
    for side, color, dy in (("left", BLUE, 0.2), ("right", ORANGE, -0.2)):
        ax2.barh(y + dy, off.loc[order, side], height=0.38, color=color, label=f"{side} hand")
    ax2.set_xlabel(f"% of frames with the hand's wrist over {OFF} shoulder widths from the body's wrist")
    ax2.set_title("Hand model and body pose disagree")
    ax2.legend(loc="lower right")
    ax2.grid(axis="x", color=GRID)
    fig.suptitle(f"Tracking quality by language, {df.file.nunique()} OSB files", x=0.125, ha="left", fontsize=11,
                 fontweight="bold", color=INK)  # fmt: skip
    fig.savefig(out / "tracking_quality_by_language.png")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pose_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figures", type=Path)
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
            for future in as_completed(futures):
                try:
                    rows.append(future.result())
                except Exception:
                    log.exception("failed on %s", futures[future])
        df = pd.DataFrame(rows).sort_values("file")
        df.to_csv(args.out, index=False)
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        fig_quality(df, args.figures)
        fig_timelines(df, args.pose_dir, args.figures)


if __name__ == "__main__":
    main()
