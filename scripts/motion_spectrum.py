"""Motion spectrum per joint group: how frame-to-frame motion splits across frequencies (issue #11).

For each video and joint group the script estimates the power spectrum of velocity
(Welch's method, Hann window, ~2.5 s segments, only over stretches where the points are
detected), in shoulder widths per second. Real signing motion sits at low frequencies; tracking
jitter is close to white noise in position, which after differencing rises towards the
Nyquist frequency. Comparing 24-30 fps with 60 fps videos shows where that jitter starts and
whether a low-pass filter at 60 fps would remove noise or signing.

    python scripts/motion_spectrum.py POSE_DIR --out results/osb-2026-12/motion_spectrum.csv --figures docs/figures
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable, Sequence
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
SEGMENT_S = 2.56  # Welch segment length, seconds
FREQS = np.arange(0.0, 30.001, 0.25)  # common grid, Hz
CUTOFFS = (3.0, 6.0, 10.0)  # Hz, for "share of velocity energy above"
FINGERTIPS = ("THUMB_TIP", "INDEX_FINGER_TIP", "MIDDLE_FINGER_TIP", "RING_FINGER_TIP", "PINKY_TIP")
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


class Tracks:
    """Image x/y of one person in shoulder widths, NaN where a point is not detected."""

    def __init__(self, pose: Pose) -> None:
        self.header = pose.header
        data = np.ma.getdata(pose.body.data)[:, 0, :, :2].astype(np.float64)
        seen = ~np.ma.getmaskarray(pose.body.data)[:, 0, :, 0]
        self.xy = np.where(seen[..., None], data, np.nan)
        sw = np.linalg.norm(
            self.point("POSE_LANDMARKS", "LEFT_SHOULDER") - self.point("POSE_LANDMARKS", "RIGHT_SHOULDER"), axis=1
        )
        scale = np.nanmedian(sw)
        self.shoulder_px = float(scale) if np.isfinite(scale) and scale > 0 else float(pose.header.dimensions.width)
        self.xy /= self.shoulder_px
        self.fps = float(pose.body.fps)

    def _start(self, component: str) -> int:
        start = 0
        for c in self.header.components:
            if c.name == component:
                return start
            start += len(c.points)
        raise KeyError(component)

    def points(self, component: str, names: Sequence[str] | None = None) -> FloatArray:
        """(frames, n, 2) for the named points of a component (all of them if names is None)."""
        comp = next(c for c in self.header.components if c.name == component)
        idx = range(len(comp.points)) if names is None else [comp.points.index(n) for n in names]
        start = self._start(component)
        return self.xy[:, [start + i for i in idx]]

    def point(self, component: str, name: str) -> FloatArray:
        return self.points(component, [name])[:, 0]


def groups(t: Tracks) -> dict[str, FloatArray]:
    """Joint groups as (frames, n, 2). Face mesh and fingertips are taken relative to their anchor,
    so their spectra show motion within the face or hand, not of the head or arm."""
    nose = t.points("FACE_LANDMARKS", ["1"])
    out = {
        "head (nose tip)": nose,
        "face mesh, relative to nose": t.points("FACE_LANDMARKS") - nose,
        "body-pose wrists": t.points("POSE_LANDMARKS", ["LEFT_WRIST", "RIGHT_WRIST"]),
        "hand-model wrists": np.concatenate(
            [t.points(f"{s}_HAND_LANDMARKS", ["WRIST"]) for s in ("LEFT", "RIGHT")], axis=1
        ),
        "fingertips, relative to wrist": np.concatenate(
            [
                t.points(f"{s}_HAND_LANDMARKS", FINGERTIPS) - t.points(f"{s}_HAND_LANDMARKS", ["WRIST"])
                for s in ("LEFT", "RIGHT")
            ],  # fmt: skip
            axis=1,
        ),
    }
    return out


def welch_velocity(track: FloatArray, fps: float) -> tuple[FloatArray, FloatArray, int]:
    """Welch PSD of velocity, averaged over the points of a (frames, n, 2) track and summed over x and y.

    Returns (freqs, psd per point, number of point-segments). Velocity is the frame difference times fps, so the
    spectrum is in (shoulder widths / s)^2 per Hz. Segments overlap by half and never span a gap.
    """
    n = round(SEGMENT_S * fps)
    window = np.hanning(n)
    norm = fps * np.sum(window**2)
    freqs = np.fft.rfftfreq(n, d=1 / fps)
    total = np.zeros_like(freqs)
    count = 0
    vel = np.diff(track, axis=0) * fps  # (frames-1, points, 2)
    for p in range(vel.shape[1]):
        ok = np.all(np.isfinite(vel[:, p]), axis=1)
        # contiguous runs of valid velocity
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            for s in range(start, stop - n + 1, n // 2):
                seg = vel[s : s + n, p]
                seg = seg - seg.mean(axis=0)
                spec = np.abs(np.fft.rfft(seg * window[:, None], axis=0)) ** 2 / norm
                spec[1:-1] *= 2  # one-sided
                total += spec.sum(axis=1)
                count += 1
    return freqs, total / max(count, 1), count


def file_rows(path: str, root: str) -> list[dict[str, object]]:
    pose = Pose.read(Path(path).read_bytes())
    t = Tracks(pose)
    rel = Path(path).relative_to(root)
    rows: list[dict[str, object]] = []
    for name, track in groups(t).items():
        freqs, psd, count = welch_velocity(track, t.fps)
        if not count:
            continue
        df = freqs[1] - freqs[0]
        energy = psd.sum() * df
        row: dict[str, object] = {
            "file": str(rel),
            "subset": rel.parts[0],
            "fps": t.fps,
            "group": name,
            "segments": count,
            "shoulder_px": t.shoulder_px,
            "velocity_rms": float(np.sqrt(energy)),  # per point (x and y together), sw/s
        }
        # Position spectrum from the velocity one: the frame difference times fps has gain
        # 2 fps sin(pi f / fps). Its tail above a cutoff is what a low-pass filter would move each point.
        gain2 = (2 * t.fps * np.sin(np.pi * freqs / t.fps)) ** 2
        pos = np.divide(psd, gain2, out=np.zeros_like(psd), where=gain2 > 0)
        for c in CUTOFFS:
            above = freqs > c
            row[f"share_above_{c:g}hz"] = float(psd[above].sum() * df / energy) if energy > 0 else np.nan
            row[f"pos_rms_px_above_{c:g}hz"] = float(np.sqrt(pos[above].sum() * df) * t.shoulder_px)
        # The Nyquist bin has no mirrored half, so it is left out of the per-file grid.
        grid = np.interp(FREQS, freqs[:-1], psd[:-1], right=np.nan)
        row.update({f"psd_{f:g}": float(v) for f, v in zip(FREQS, grid, strict=True)})
        rows.append(row)
    return rows


def fps_class(fps: float) -> str:
    return "50–60 fps" if fps > 40 else "24–30 fps"


def fig_spectrum(df: pd.DataFrame, out: Path) -> None:
    names = list(dict.fromkeys(df["group"]))
    cols = [c for c in df.columns if c.startswith("psd_")]
    freqs = np.array([float(c[4:]) for c in cols])
    fig, axes = plt.subplots(1, len(names), figsize=(13.5, 3.2), sharey=False, gridspec_kw={"wspace": 0.38})
    for ax, name in zip(axes, names, strict=True):
        sub = df[df["group"] == name]
        for cls, color in (("24–30 fps", BLUE), ("50–60 fps", ORANGE)):
            rows = sub[sub["fps"].map(fps_class) == cls]
            # geometric mean over files, so a few very active videos do not dominate
            vals = np.log10(rows[cols].to_numpy(dtype=float))
            # Plot a frequency only where nearly every video reaches it (25 fps stops at 12.5 Hz).
            ok = (freqs > 0) & (np.isfinite(vals).mean(axis=0) > 0.9)
            vals = vals[:, ok]
            med = np.median(vals, axis=0)
            lo, hi = np.percentile(vals, [25, 75], axis=0)
            ax.fill_between(freqs[ok], 10**lo, 10**hi, color=color, alpha=0.15, lw=0)
            ax.plot(freqs[ok], 10**med, color=color, lw=2, label=f"{cls} ({rows['file'].nunique()} videos)")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(subs=(1.0, 3.0)))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xlim(0, 25)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("frequency (Hz)")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.minorticks_off()
    axes[0].set_ylabel("velocity power\n((shoulder widths/s)² per Hz)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 1.12), ncol=2, fontsize=8)
    first = axes[0]
    first.annotate("signing motion", xy=(1.5, first.get_ylim()[1] * 0.5), xytext=(6, first.get_ylim()[1] * 0.35),
                   fontsize=8, color=INK2, arrowprops={"arrowstyle": "-", "color": MUTED})  # fmt: skip
    first.text(12, first.get_ylim()[0] * 3, "flat floor:\njitter and glitches", fontsize=8, color=INK2)
    fig.suptitle(
        "Where frame-to-frame motion sits in frequency (median video, shaded 25–75%)",
        x=0.01, y=1.1, ha="left", fontsize=11, fontweight="bold", color=INK,
    )  # fmt: skip
    fig.savefig(out / "motion_spectrum.png")
    plt.close(fig)


def fig_share(df: pd.DataFrame, out: Path, cutoff: float = 6.0) -> None:
    col = f"share_above_{cutoff:g}hz"
    names = list(dict.fromkeys(df["group"]))
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, name in enumerate(names):
        sub = df[df["group"] == name]
        for j, (cls, color) in enumerate((("24–30 fps", BLUE), ("50–60 fps", ORANGE))):
            v = 100 * sub.loc[sub["fps"].map(fps_class) == cls, col].dropna()
            y = i + (j - 0.5) * 0.3
            ax.plot([v.quantile(0.25), v.quantile(0.75)], [y, y], color=color, lw=6, alpha=0.3, solid_capstyle="butt")
            ax.plot(v.median(), y, "o", color=color, ms=8, mec="white", mew=1.5, label=cls if i == 0 else None)
            ax.text(v.quantile(0.75) + 1.5, y, f"{v.median():.0f}%", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel(f"share of velocity energy above {cutoff:g} Hz (%; dot = median video, bar = 25–75%)")
    ax.set_xlim(0, 100)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"How much motion is faster than {cutoff:g} Hz")
    fig.savefig(out / "motion_share_above_cutoff.png")
    plt.close(fig)


def lowpass(x: FloatArray, fps: float, cutoff: float, taps_s: float = 0.4) -> FloatArray:
    """Zero-phase low-pass along axis 0: a Hamming-windowed sinc FIR, edges padded by reflection."""
    half = round(taps_s * fps / 2)
    t = np.arange(-half, half + 1) / fps
    h = 2 * cutoff / fps * np.sinc(2 * cutoff * t) * np.hamming(len(t))
    h /= h.sum()
    padded = np.pad(x, [(half, half)] + [(0, 0)] * (x.ndim - 1), mode="reflect")
    return np.apply_along_axis(lambda v: np.convolve(v, h, mode="valid"), 0, padded)


def fig_trace_example(path: Path, out: Path, cutoff: float = 10.0, seconds: float = 4.0) -> None:
    """A few seconds of one fingertip (relative to its wrist) at 60 fps, raw and low-passed at `cutoff`."""
    pose = Pose.read(path.read_bytes())
    t = Tracks(pose)
    tip = (
        t.point("RIGHT_HAND_LANDMARKS", "INDEX_FINGER_TIP") - t.point("RIGHT_HAND_LANDMARKS", "WRIST")
    ) * t.shoulder_px
    n = round(seconds * t.fps)
    ok = np.isfinite(tip[:, 0])
    run = np.convolve(ok, np.ones(n), "valid") == n  # windows fully detected
    path_len = np.convolve(np.nan_to_num(np.linalg.norm(np.diff(tip, axis=0), axis=1)), np.ones(n), "valid")[: len(run)]
    starts = np.flatnonzero(run[: len(path_len)])
    # the window whose motion is closest to the median of fully detected windows: typical, not extreme
    start = int(starts[np.argmin(np.abs(path_len[starts] - np.median(path_len[starts])))])
    seg = tip[start : start + n]
    smooth = lowpass(seg, t.fps, cutoff)
    time = np.arange(n) / t.fps
    fig, axes = plt.subplots(
        3, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1.2], "hspace": 0.25}
    )
    for ax, d, label in zip(axes[:2], (0, 1), ("x", "y"), strict=True):
        ax.plot(time, seg[:, d], color=MUTED, lw=1, marker="o", ms=2.2, label="raw (every frame)")
        ax.plot(time, smooth[:, d], color=BLUE, lw=2, label=f"low-passed at {cutoff:g} Hz")
        ax.set_ylabel(f"{label} (px)")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, fontsize=8)
    diff = np.linalg.norm(seg - smooth, axis=1)
    axes[2].fill_between(time, diff, color=ORANGE, alpha=0.35, lw=0)
    axes[2].plot(time, diff, color=ORANGE, lw=1)
    axes[2].set_ylabel("removed (px)")
    axes[2].set_xlabel("time (s)")
    axes[2].grid(True, color=GRID, lw=0.6)
    rms = f"RMS {np.sqrt(np.mean(diff**2)):.1f} px"
    axes[2].text(0.99, 0.92, rms, transform=axes[2].transAxes, ha="right", va="top", fontsize=8, color=INK2)
    rel = path.relative_to(path.parents[1])
    fig.suptitle(
        f"Right index fingertip relative to the wrist, {seconds:g} s of a {t.fps:.0f} fps {rel.parts[0]} video",
        x=0.125, y=1.0, ha="left", fontsize=11, fontweight="bold", color=INK,
    )  # fmt: skip
    fig.savefig(out / "motion_lowpass_example.png")
    plt.close(fig)


def run(root: Path, workers: int, fn: Callable[[str, str], list[dict[str, object]]] = file_rows) -> pd.DataFrame:
    paths = sorted(str(p) for p in root.rglob("*.pose"))
    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(fn, p, str(root)): p for p in paths}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                rows.extend(fut.result())
            except Exception:  # one bad file should not stop the corpus run
                log.exception("failed: %s", futures[fut])
            if i % 25 == 0:
                log.info("%d/%d files", i, len(paths))
    return pd.DataFrame(rows).sort_values(["file", "group"], ignore_index=True)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="directory searched recursively for .pose files")
    ap.add_argument("--out", type=Path, required=True, help="CSV, one row per (file, group), with spectra")
    ap.add_argument("--figures", type=Path, help="write motion_spectrum.png and motion_share_above_cutoff.png here")
    ap.add_argument("--example", type=Path, help="a 60 fps .pose file for motion_lowpass_example.png")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = run(args.root, args.workers)
    df.to_csv(args.out, index=False, float_format="%.6g")
    shares = [c for c in df.columns if c.startswith(("share_", "pos_rms_"))]
    summary = df.assign(fps=df["fps"].map(fps_class)).groupby(["group", "fps"])[["velocity_rms", *shares]].median()
    print(summary.round(3).to_string())
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        fig_spectrum(df, args.figures)
        fig_share(df, args.figures)
        if args.example:
            fig_trace_example(args.example, args.figures)


if __name__ == "__main__":
    main()
