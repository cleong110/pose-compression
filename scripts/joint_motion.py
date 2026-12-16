"""Which MediaPipe Holistic points move together? Correlations of frame-to-frame motion.

For every pair of image points, the Pearson correlation of their frame-to-frame
velocity (x and y separately, then averaged), over the frames where both points are
detected in this frame and the previous one. Velocity rather than position, because
positions of any two slowly drifting points correlate whatever they are.

Two modes:

    # one clip: heatmap of selected points, and joint traces
    python scripts/joint_motion.py clip POSE_FILE --out docs/figures

    # corpus: per-file group summaries to a CSV, then the summary figure
    python scripts/joint_motion.py corpus POSE_DIR --out results/osb-2026-12/joint_motion.csv --figures docs/figures

"Residual" means motion after the skeleton predictor: each point's velocity minus its
parent joint's (see pose_compression.codecs.skeleton_tree). Correlation left in the
residuals is redundancy that the codec does not yet exploit.
"""

from __future__ import annotations

import argparse
import logging
import os
import textwrap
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

from pose_compression.codecs import skeleton_tree

log = logging.getLogger(__name__)

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, GRID, AXIS, MUTED, MID = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4", "#efefef"
DIVERGING = LinearSegmentedColormap.from_list("corr", [RED, MID, BLUE])
SEQUENTIAL = LinearSegmentedColormap.from_list("corr_high", ["#f2f6fc", BLUE, "#0f3d73"])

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

HAND_SHORT = {
    "WRIST": "wrist",
    "THUMB_CMC": "T1",
    "THUMB_MCP": "T2",
    "THUMB_IP": "T3",
    "THUMB_TIP": "T4",
}
for _finger, _letter in (("INDEX_FINGER", "I"), ("MIDDLE_FINGER", "M"), ("RING_FINGER", "R"), ("PINKY", "P")):
    for _k, _joint in enumerate(("MCP", "PIP", "DIP", "TIP"), 1):
        HAND_SHORT[f"{_finger}_{_joint}"] = f"{_letter}{_k}"
PALM = ("WRIST", "THUMB_CMC", "INDEX_FINGER_MCP", "MIDDLE_FINGER_MCP", "RING_FINGER_MCP", "PINKY_MCP")
TIPS = ("THUMB_TIP", "INDEX_FINGER_TIP", "MIDDLE_FINGER_TIP", "RING_FINGER_TIP", "PINKY_TIP")
# A spread of face-mesh points: nose tip, chin, lips, eye corners, brows, cheeks.
FACE_PICK = {
    "1": "nose tip",
    "13": "upper lip",
    "14": "lower lip",
    "61": "mouth corner L",
    "291": "mouth corner R",
    "152": "chin",
    "33": "eye outer R",
    "133": "eye inner R",
    "362": "eye inner L",
    "263": "eye outer L",
    "70": "brow outer R",
    "105": "brow mid R",
    "334": "brow mid L",
    "300": "brow outer L",
    "234": "cheek R",
    "454": "cheek L",
}
# Contiguous runs of FACE_PICK, for the face detail panel.
FACE_GROUPS = (("nose", 0, 1), ("mouth and chin", 1, 6), ("eyes and brows", 6, 14), ("cheeks", 14, 16))
POSE_PICK = ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW", "LEFT_WRIST", "RIGHT_WRIST")


class Index:
    """Flat point indices by component and point name."""

    def __init__(self, pose: Pose) -> None:
        self.offset: dict[str, int] = {}
        self.points: dict[str, list[str]] = {}
        offset = 0
        for c in pose.header.components:
            self.offset[c.name] = offset
            self.points[c.name] = list(c.points)
            offset += len(c.points)

    def __call__(self, component: str, point: str) -> int:
        return self.offset[component] + self.points[component].index(point)

    def all(self, component: str) -> list[int]:
        return list(range(self.offset[component], self.offset[component] + len(self.points[component])))


def velocities(pose: Pose) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Frame-to-frame x/y velocity in pixels, (frames - 1, points, 2), first person; valid where both frames are."""
    data = np.ma.getdata(pose.body.data)[:, 0, :, :2].astype(np.float64)
    seen = ~np.ma.getmaskarray(pose.body.data)[:, 0, :, 0]
    return np.diff(data, axis=0), seen[1:] & seen[:-1]


def residuals(pose: Pose, vel: npt.NDArray[np.float64], valid: npt.NDArray[np.bool_]):
    """Velocity minus the parent joint's velocity (the skeleton predictor's residual)."""
    parent, _ = skeleton_tree(pose.header)
    res, ok = vel.copy(), valid.copy()
    child = np.flatnonzero(parent >= 0)
    res[:, child] -= vel[:, parent[child]]
    ok[:, child] &= valid[:, parent[child]]
    return res, ok


def pairwise_corr(v: npt.NDArray[np.float64], ok: npt.NDArray[np.bool_], min_frames: int = 25) -> npt.NDArray:
    """Pearson correlation of every pair of points over frames where both are valid; x and y averaged.

    NaN where a pair shares fewer than `min_frames` frames or a point does not move.
    """
    w = ok.astype(np.float64)
    n = w.T @ w
    out = np.zeros(n.shape)
    for d in range(v.shape[-1]):
        x = np.where(ok, v[..., d], 0.0)
        sx = x.T @ w  # sx[i, j]: sum of x_i over frames where i and j are both valid
        sxx = (x * x).T @ w
        sxy = x.T @ x
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_i, mean_j = sx / n, sx.T / n
            cov = sxy / n - mean_i * mean_j
            var_i = sxx / n - mean_i**2
            var_j = sxx.T / n - mean_j**2
            out += cov / np.sqrt(var_i * var_j)
    out /= v.shape[-1]
    out[n < min_frames] = np.nan
    return out


def groups(ix: Index) -> dict[str, tuple[list[int], list[int]]]:
    """Named point-set pairs; the same set twice means pairs within it."""
    face = ix.all("FACE_LANDMARKS")
    left, right = ix.all("LEFT_HAND_LANDMARKS"), ix.all("RIGHT_HAND_LANDMARKS")
    lpalm = [ix("LEFT_HAND_LANDMARKS", p) for p in PALM]
    rpalm = [ix("RIGHT_HAND_LANDMARKS", p) for p in PALM]
    ltips = [ix("LEFT_HAND_LANDMARKS", p) for p in TIPS]
    rtips = [ix("RIGHT_HAND_LANDMARKS", p) for p in TIPS]
    return {
        "face mesh, within": (face, face),
        "left palm, within": (lpalm, lpalm),
        "right palm, within": (rpalm, rpalm),
        "left hand, within": (left, left),
        "right hand, within": (right, right),
        "left fingertips, within": (ltips, ltips),
        "right fingertips, within": (rtips, rtips),
        "left hand vs left elbow": (left, [ix("POSE_LANDMARKS", "LEFT_ELBOW")]),
        "right hand vs right elbow": (right, [ix("POSE_LANDMARKS", "RIGHT_ELBOW")]),
        "left hand vs right hand": (left, right),
        "face vs left hand": (face, left),
        "face vs right hand": (face, right),
    }


def group_mean(corr: npt.NDArray, a: list[int], b: list[int]) -> float:
    block = corr[np.ix_(a, b)]
    if a == b:
        block = block[~np.eye(len(a), dtype=bool)]
    return float(np.nanmean(block)) if np.isfinite(block).any() else float("nan")


def summarize_file(path: str, root: str) -> list[dict]:
    pose = Pose.read(Path(path).read_bytes())
    ix = Index(pose)
    vel, ok = velocities(pose)
    res, res_ok = residuals(pose, vel, ok)
    rel = Path(path).relative_to(root)
    out = []
    for kind, (v, m) in {"velocity": (vel, ok), "residual": (res, res_ok)}.items():
        corr = pairwise_corr(v, m)
        for name, (a, b) in groups(ix).items():
            out.append(
                {
                    "file": str(rel),
                    "subset": rel.parts[0],
                    "fps": float(pose.body.fps),
                    "signal": kind,
                    "group": name,
                    "mean_corr": group_mean(corr, a, b),
                }
            )
    return out


def selection(ix: Index) -> tuple[list[int], list[str], list[tuple[str, int]]]:
    """Points for the heatmap, their labels, and (group name, count) blocks."""
    idx, labels, blocks = [], [], []
    face = [ix("FACE_LANDMARKS", k) for k in FACE_PICK]
    idx += face
    labels += list(FACE_PICK.values())
    blocks.append(("face", len(face)))
    idx += [ix("POSE_LANDMARKS", p) for p in POSE_PICK]
    labels += [p.replace("_", " ").lower().replace("left", "L").replace("right", "R") for p in POSE_PICK]
    blocks.append(("arms", len(POSE_PICK)))
    for side, comp in (("left hand", "LEFT_HAND_LANDMARKS"), ("right hand", "RIGHT_HAND_LANDMARKS")):
        names = ix.points[comp]
        idx += [ix(comp, p) for p in names]
        labels += [f"{side[0].upper()} {HAND_SHORT[p]}" for p in names]
        blocks.append((side, len(names)))
    return idx, labels, blocks


def fig_heatmaps(pose: Pose, out: Path, title_clip: str) -> None:
    ix = Index(pose)
    vel, ok = velocities(pose)
    res, res_ok = residuals(pose, vel, ok)
    idx, labels, blocks = selection(ix)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6), gridspec_kw={"wspace": 0.28})
    for ax, (v, m), title in (
        (axes[0], (vel, ok), "Frame-to-frame motion"),
        (axes[1], (res, res_ok), "After the skeleton predictor (motion minus parent's)"),
    ):
        corr = pairwise_corr(v[:, idx], m[:, idx])
        im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks(range(len(idx)), labels, rotation=90, fontsize=5.5)
        ax.set_yticks(range(len(idx)), labels, fontsize=5.5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        edge = 0
        for _, count in blocks[:-1]:
            edge += count
            ax.axhline(edge - 0.5, color="white", lw=2)
            ax.axvline(edge - 0.5, color="white", lw=2)
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cbar.set_label("correlation of velocity (x and y averaged)", color=INK2)
    cbar.outline.set_visible(False)
    fig.suptitle(
        f"Which points move together: {title_clip}",
        x=0.125,
        y=0.86,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(out / "joint_correlation_heatmap.png")
    plt.close(fig)


def _block_mean(corr: npt.NDArray, rows: range, cols: range) -> float:
    block = corr[rows.start : rows.stop, cols.start : cols.stop]
    if rows == cols:
        block = block[~np.eye(len(rows), dtype=bool)]
    return float(np.nanmean(block))


def _style_matrix(ax: plt.Axes, labels: list[str], fontsize: float) -> None:
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=fontsize)
    ax.set_yticks(range(len(labels)), labels, fontsize=fontsize)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _callout(ax: plt.Axes, xy: tuple[float, float], number: int) -> None:
    ax.text(
        *xy,
        str(number),
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color=INK,
        bbox={"boxstyle": "circle,pad=0.3", "facecolor": "white", "edgecolor": INK, "linewidth": 1},
        zorder=5,
    )


def fig_annotated(pose: Pose, out: Path, title_clip: str) -> None:
    """The frame-to-frame heatmap with numbered callouts explaining its blocks."""
    from matplotlib.patches import Rectangle

    ix = Index(pose)
    vel, ok = velocities(pose)
    idx, labels, blocks = selection(ix)
    corr = pairwise_corr(vel[:, idx], ok[:, idx])
    starts = np.cumsum([0] + [n for _, n in blocks])
    face, arms, left, right = (range(int(a), int(b)) for a, b in zip(starts[:-1], starts[1:], strict=True))
    lw, rw = labels.index("L wrist"), labels.index("R wrist")
    fingers = {f: [i for i in right if labels[i].split()[1].startswith(f)] for f in "TIMRP"}
    same_finger = np.nanmean(
        [_block_mean(corr, range(v[0], v[-1] + 1), range(v[0], v[-1] + 1)) for v in fingers.values()]
    )
    other_finger = np.nanmean([corr[np.ix_(fingers[a], fingers[b])].mean() for a in "TIMRP" for b in "TIMRP" if a < b])
    seen_l = ok[:, ix("LEFT_HAND_LANDMARKS", "WRIST")].mean()
    seen_r = ok[:, ix("RIGHT_HAND_LANDMARKS", "WRIST")].mean()
    speed = {
        side: np.nanmean(np.abs(np.where(ok[:, ix(c, "WRIST")], vel[:, ix(c, "WRIST"), 0], np.nan)))
        for side, c in (("left", "LEFT_HAND_LANDMARKS"), ("right", "RIGHT_HAND_LANDMARKS"))
    }
    face_vs_arm = [
        corr[np.ix_(list(face), [labels.index(n)])].mean() for n in ("L elbow", "R elbow", "L wrist", "R wrist")
    ]

    fig = plt.figure(figsize=(15, 9.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.08)
    ax = fig.add_subplot(grid[0])
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1, interpolation="nearest")
    _style_matrix(ax, labels, 5.5)
    for edge in starts[1:-1]:
        ax.axhline(edge - 0.5, color="white", lw=2)
        ax.axvline(edge - 0.5, color="white", lw=2)
    finger = fingers["I"]
    ax.add_patch(
        Rectangle((finger[0] - 0.5, finger[0] - 0.5), len(finger), len(finger), fill=False, edgecolor=INK, lw=1.2)
    )
    centre = lambda r: (r.start + r.stop - 1) / 2  # noqa: E731
    _callout(ax, (centre(face), centre(face)), 1)
    _callout(ax, (centre(right) + 5, centre(right) + 5), 2)
    _callout(ax, (centre(left), centre(left)), 3)
    _callout(ax, (centre(right), centre(left)), 4)
    _callout(ax, (right.start + 3, rw), 5)
    _callout(ax, (left.start + 3, lw), 5)
    _callout(ax, (centre(right), centre(face)), 6)
    _callout(ax, (finger[-1] + 2.2, finger[0] - 1.2), 7)
    cbar = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02, location="right")
    cbar.set_label("correlation of velocity", color=INK2)
    cbar.outline.set_visible(False)
    ax.set_title(f"Frame-to-frame motion, {title_clip}", loc="left")

    notes = [
        f"Face ({_block_mean(corr, face, face):.2f}). The whole face moves with the head. Eyes and brows move "
        "together more tightly than with the mouth, which also moves on its own (see the face detail).",
        f"Right hand ({_block_mean(corr, right, right):.2f}). The hand moves as one unit, carried by the wrist.",
        f"Left hand ({_block_mean(corr, left, left):.2f}). Paler than the right: it moves less in this clip "
        f"(wrist {speed['left']:.1f} against {speed['right']:.1f} px per frame in x) and is detected in fewer frames "
        f"({seen_l:.0%} against {seen_r:.0%}), so tracking noise is probably a bigger share of its motion.",
        f"Left hand vs right hand ({_block_mean(corr, left, right):.2f}). The two hands move independently.",
        f"Body-pose wrist vs its own hand ({_block_mean(corr, range(lw, lw + 1), left):.2f} left, "
        f"{_block_mean(corr, range(rw, rw + 1), right):.2f} right): two detectors, pose and hand, tracking the "
        "same wrist. The stripes fade going up the arm (elbow, shoulder): see the arm detail.",
        f"Face vs arms and hands (elbows and wrists {min(face_vs_arm):.2f} to {max(face_vs_arm):.2f}): faintly "
        "negative. Possibly the head moving slightly against the hands, or the face mesh shifting when a hand "
        "passes in front of it; not checked.",
        f"Inside a hand, a checkerboard: points on the same finger ({same_finger:.2f}) move together more than "
        f"points on different fingers ({other_finger:.2f}). Box: the right index finger. See the hand detail.",
    ]
    text_ax = fig.add_subplot(grid[1])
    text_ax.axis("off")
    y = 0.97
    for k, note in enumerate(notes, 1):
        _callout(text_ax, (0.02, y - 0.012), k)
        wrapped = textwrap.fill(note, 62)
        text_ax.text(0.07, y, wrapped, va="top", ha="left", color=INK, fontsize=9.5, transform=text_ax.transAxes)
        y -= 0.04 + 0.032 * wrapped.count("\n") + 0.035
    text_ax.text(
        0.07,
        y - 0.01,
        "Numbers are mean correlations over each block, off the diagonal.",
        va="top",
        ha="left",
        color=INK2,
        fontsize=8.5,
        transform=text_ax.transAxes,
    )
    fig.savefig(out / "joint_correlation_annotated.png")
    plt.close(fig)


def fig_details(pose: Pose, out: Path, title_clip: str) -> None:
    """Close-ups of the frame-to-frame heatmap: face, arm chain, right hand."""
    from matplotlib.patches import Rectangle

    ix = Index(pose)
    vel, ok = velocities(pose)
    idx, labels, blocks = selection(ix)
    corr = pairwise_corr(vel[:, idx], ok[:, idx])
    starts = np.cumsum([0] + [n for _, n in blocks])
    face, arms, _, right = (range(int(a), int(b)) for a, b in zip(starts[:-1], starts[1:], strict=True))

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.4), gridspec_kw={"width_ratios": [16, 6, 21], "wspace": 0.35})

    def cells(ax: plt.Axes, sub: npt.NDArray, fontsize: float, dark: float = 0.6) -> None:
        for (r, c), v in np.ndenumerate(sub):
            if r != c and np.isfinite(v):
                text = ".00" if abs(v) < 0.005 else f"{v:.2f}".replace("0.", ".", 1)
                ax.text(c, r, text, ha="center", va="center", fontsize=fontsize, color="white" if v > dark else INK)

    # Face, grouped.
    ax = axes[0]
    sub = corr[face.start : face.stop, face.start : face.stop]
    ax.imshow(sub, cmap=DIVERGING, vmin=-1, vmax=1, interpolation="nearest")
    _style_matrix(ax, labels[face.start : face.stop], 7)
    cells(ax, sub, 5.5)
    for _name, a, b in FACE_GROUPS:
        if b - a > 1:
            ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False, edgecolor=INK, lw=1.2))
    mouth, eyes, cheeks = range(1, 6), range(6, 14), range(14, 16)
    mouth_vs_eyes = sub[mouth.start : mouth.stop, eyes.start : eyes.stop].mean()
    cheeks_vs_rest = sub[cheeks.start : cheeks.stop, : cheeks.start].mean()
    ax.set_title("Detail: face", loc="left")
    ax.set_xlabel(
        f"Eyes and brows {_block_mean(sub, eyes, eyes):.2f}, mouth and chin {_block_mean(sub, mouth, mouth):.2f}, "
        f"mouth vs eyes {mouth_vs_eyes:.2f}:\nthe mouth also moves on its own (mouthing).\n"
        f"Cheeks vs the rest {cheeks_vs_rest:.2f}: probably because the face's edges\nmove differently when the head "
        "turns.",
        color=INK2,
        fontsize=8.5,
        labelpad=8,
    )

    # Arm chain.
    ax = axes[1]
    order = [labels.index(n) for n in ("L shoulder", "L elbow", "L wrist", "R shoulder", "R elbow", "R wrist")]
    sub = corr[np.ix_(order, order)]
    ax.imshow(sub, cmap=DIVERGING, vmin=-1, vmax=1, interpolation="nearest")
    _style_matrix(ax, [labels[i] for i in order], 8)
    cells(ax, sub, 8)
    ax.axhline(2.5, color="white", lw=2)
    ax.axvline(2.5, color="white", lw=2)
    ax.set_title("Detail: arms", loc="left")
    ax.set_xlabel(
        "Neighbours along an arm correlate;\nthe link gets stronger toward the\nhand (shoulder-elbow "
        f"{sub[0, 1]:.2f}/{sub[3, 4]:.2f},\nelbow-wrist {sub[1, 2]:.2f}/{sub[4, 5]:.2f}). Left and right\n"
        "arms barely correlate.",
        color=INK2,
        fontsize=8.5,
        labelpad=8,
    )

    # Right hand, by finger.
    ax = axes[2]
    sub = corr[right.start : right.stop, right.start : right.stop]
    # A narrower, one-hue scale: every value here is high, and the full -1..1 scale hides the pattern.
    hand_im = ax.imshow(sub, cmap=SEQUENTIAL, vmin=0.5, vmax=1, interpolation="nearest")
    _style_matrix(ax, labels[right.start : right.stop], 7)
    cells(ax, sub, 4.8, dark=0.82)
    hand_bar = fig.colorbar(hand_im, ax=ax, shrink=0.6, pad=0.02)
    hand_bar.set_label("correlation (scale 0.5-1 in this panel only)", color=INK2)
    hand_bar.outline.set_visible(False)
    names = labels[right.start : right.stop]
    finger_means = {}
    for f, word in (("T", "thumb"), ("I", "index"), ("M", "middle"), ("R", "ring"), ("P", "pinky")):
        members = [i for i, n in enumerate(names) if n.split()[1].startswith(f)]
        a, b = members[0], members[-1] + 1
        ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False, edgecolor=INK, lw=1.2))
        finger_means[word] = _block_mean(sub, range(a, b), range(a, b))
        ax.text((a + b - 1) / 2, -0.8, word, fontsize=7.5, color=INK, ha="center", va="bottom", clip_on=False)
    thumb = range(1, 5)
    rest = [i for i in range(1, 21) if i not in thumb]
    tips = [names.index(f"R {f}4") for f in "TIMRP"]
    mcps = [names.index(f"R {f}1") for f in "IMRP"]
    thumb_vs_rest = sub[np.ix_(list(thumb), rest)].mean()
    ax.set_title("Detail: right hand", loc="left", pad=16)
    ax.set_xlabel(
        "Boxes: one finger each (joints 1-4 run from knuckle to tip). Within a finger "
        f"{min(finger_means.values()):.2f}-{max(finger_means.values()):.2f}.\n"
        f"The thumb is the most independent finger (thumb vs the other fingers {thumb_vs_rest:.2f}).\n"
        f"Away from the wrist the link weakens: wrist vs knuckles {sub[0, mcps].mean():.2f}, wrist vs fingertips "
        f"{sub[0, tips].mean():.2f}.",
        color=INK2,
        fontsize=8.5,
        labelpad=8,
    )
    fig.suptitle(
        f"Details of the frame-to-frame heatmap, {title_clip} (numbers are correlations of velocity)",
        x=0.125,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(out / "joint_correlation_details.png")
    plt.close(fig)


def fig_traces(pose: Pose, out: Path, start_s: float = 8.0, seconds: float = 4.0) -> None:
    """Velocity of several joints in a stack, then the same joints' skeleton residuals."""
    ix = Index(pose)
    vel, ok = velocities(pose)
    res, res_ok = residuals(pose, vel, ok)
    traces = [
        ("nose (body pose)", ix("POSE_LANDMARKS", "NOSE")),
        ("chin (face mesh)", ix("FACE_LANDMARKS", "152")),
        ("right shoulder", ix("POSE_LANDMARKS", "RIGHT_SHOULDER")),
        ("right elbow", ix("POSE_LANDMARKS", "RIGHT_ELBOW")),
        ("right wrist (hand)", ix("RIGHT_HAND_LANDMARKS", "WRIST")),
        ("right index MCP", ix("RIGHT_HAND_LANDMARKS", "INDEX_FINGER_MCP")),
        ("right index tip", ix("RIGHT_HAND_LANDMARKS", "INDEX_FINGER_TIP")),
        ("right thumb tip", ix("RIGHT_HAND_LANDMARKS", "THUMB_TIP")),
        ("right pinky tip", ix("RIGHT_HAND_LANDMARKS", "PINKY_TIP")),
        ("left wrist (hand)", ix("LEFT_HAND_LANDMARKS", "WRIST")),
        ("left index tip", ix("LEFT_HAND_LANDMARKS", "INDEX_FINGER_TIP")),
    ]
    fps = float(pose.body.fps)
    a, b = int(start_s * fps), int((start_s + seconds) * fps)
    t = np.arange(a, b) / fps
    shown = np.concatenate([np.abs(vel[a:b, i, 0][ok[a:b, i]]) for _, i in traces])
    lim = float(np.percentile(shown, 99)) * 1.2  # a tracking glitch can be ten times larger than real motion
    fig, axes = plt.subplots(len(traces), 2, figsize=(10, 9), sharex=True, sharey=True)
    for row, (label, i) in enumerate(traces):
        for col, (v, m) in enumerate(((vel, ok), (res, res_ok))):
            ax = axes[row, col]
            y = np.where(m[a:b, i], v[a:b, i, 0], np.nan)
            ax.bar(t, y, width=0.8 / fps, color=BLUE if col == 0 else ORANGE)
            ax.axhline(0, color=AXIS, lw=0.6)
            ax.set_ylim(-lim, lim)
            ax.set_clip_on(True)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.grid(False)
            if col == 0:
                ax.text(-0.01, 0.5, label, transform=ax.transAxes, ha="right", va="center", color=INK2, fontsize=8)
            mean = np.nanmean(np.abs(y))
            ax.text(1.01, 0.5, f"{mean:.1f} px", transform=ax.transAxes, ha="left", va="center", color=INK2, fontsize=7)
    axes[0, 0].set_title("x velocity (px per frame)")
    axes[0, 1].set_title("skeleton residual: velocity minus parent's")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.suptitle(
        f"Tracing joints together: same scale in every row (±{lim:.0f} px per frame, larger bars cut off); "
        "mean |value| at right of each row",
        x=0.02,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(out / "joint_traces.png")
    plt.close(fig)


def fig_corpus(df: pd.DataFrame, out: Path) -> None:
    order = list(dict.fromkeys(df.group))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    rng = np.random.default_rng(0)
    for ax, (signal, title, color) in zip(
        axes,
        (
            ("velocity", "Frame-to-frame motion", BLUE),
            ("residual", "After the skeleton predictor", ORANGE),
        ),
        strict=True,
    ):
        sub = df[df.signal == signal]
        for k, g in enumerate(order):
            vals = sub[sub.group == g].mean_corr.dropna().to_numpy()
            y = len(order) - 1 - k + rng.uniform(-0.25, 0.25, len(vals))
            ax.scatter(vals, y, s=6, color=color, alpha=0.35, linewidths=0, zorder=2)
            if len(vals):
                med = np.median(vals)
                ax.plot([med, med], [len(order) - 1 - k - 0.38, len(order) - 1 - k + 0.38], color=INK, lw=2, zorder=3)
                label = f"{med:.2f}".replace("-0.00", "0.00")
                ax.annotate(
                    label,
                    (max(vals.max(), med), len(order) - 1 - k),
                    xytext=(6, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    color=INK,
                    fontsize=7,
                )
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlim(-0.3, 1.08)
        ax.set_title(title)
        ax.set_xlabel(f"mean pairwise correlation of {'velocity' if signal == 'velocity' else 'residuals'}, per file")
        ax.grid(axis="x", color=GRID)
    axes[0].set_yticks(range(len(order)), order[::-1])
    files = df.file.nunique()
    fig.suptitle(
        f"How much points move together, across {files} OSB files (dot = one file, bar and number = median)",
        x=0.125,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(out / "joint_correlation_groups.png")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    clip = sub.add_parser("clip")
    clip.add_argument("pose", type=Path)
    clip.add_argument("--out", type=Path, default=Path("docs/figures"))
    clip.add_argument("--title", default="Estonian Sign Language, Mark 14:3-9")
    corpus = sub.add_parser("corpus")
    corpus.add_argument("pose_dir", type=Path)
    corpus.add_argument("--out", type=Path, required=True, help="CSV of per-file group correlations")
    corpus.add_argument("--figures", type=Path, help="also draw the summary figure here")
    corpus.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    corpus.add_argument("--pattern", default="*.pose")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.mode == "clip":
        args.out.mkdir(parents=True, exist_ok=True)
        pose = Pose.read(args.pose.read_bytes())
        fig_heatmaps(pose, args.out, args.title)
        fig_annotated(pose, args.out, args.title)
        fig_details(pose, args.out, args.title)
        fig_traces(pose, args.out)
        return

    if args.out.exists():
        df = pd.read_csv(args.out)
    else:
        files = sorted(p for p in args.pose_dir.rglob(args.pattern) if p.is_file())
        rows: list[dict] = []
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {pool.submit(summarize_file, str(p), str(args.pose_dir)): p for p in files}
            for done, future in enumerate(as_completed(futures), 1):
                try:
                    rows.extend(future.result())
                except Exception:
                    log.exception("failed on %s", futures[future])
                if done % 25 == 0:
                    log.info("%d/%d files", done, len(files))
        df = pd.DataFrame(rows).sort_values(["file", "signal"], kind="stable")
        df.to_csv(args.out, index=False)
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        fig_corpus(df, args.figures)


if __name__ == "__main__":
    main()
