"""Does a parent joint lead its child? Lagged velocity correlation and a lag-aware predictor (issue #12).

The skeleton predictor codes a child point's frame-to-frame change minus its parent's change in
the same frame. If parents lead their children (the elbow starts moving a frame before the
wrist), the parent's previous frame would help too. This script

1. correlates every child's velocity with its parent's velocity shifted by -3..3 frames
   (negative lag = parent earlier), averaged over x and y, per joint group; and
2. compares predictors on the quantized (1/16 px) image x/y, by order-0 entropy of the residual:
   delta, skeleton (parent now), skeleton + parent's previous frame, and skeleton + the child's own
   previous residual (momentum). The extra coefficients are least-squares fits per joint group on
   half of the files (by sorted position) and scored on the other half.

    python scripts/lagged_correlation.py POSE_DIR --out lagged_correlation.json --figures docs/figures
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from pose_format import Pose

from pose_compression.codecs import skeleton_tree

log = logging.getLogger(__name__)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"
STEP = 1 / 16  # px, the codec's default image x/y step
LAGS = range(-3, 4)
GROUPS = ("body pose", "hand wrist (from body wrist)", "fingers", "face mesh")
# Features beyond the parent's current change: name -> columns of the design matrix used.
PREDICTORS = {
    "delta": (),
    "skeleton": (),
    "+ parent previous frame": ("parent_prev",),
    "+ own previous residual": ("own_prev",),
    "+ both": ("parent_prev", "own_prev"),
}
BINS = 1 << 16  # residual histogram range, centred on zero
IntArray = npt.NDArray[np.int64]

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


def child_groups(pose: Pose) -> tuple[IntArray, dict[str, IntArray]]:
    """Each point's parent, and the children (points with a parent) of each joint group."""
    parent, _ = skeleton_tree(pose.header)
    out: dict[str, list[int]] = {g: [] for g in GROUPS}
    start = 0
    for c in pose.header.components:
        for i in range(len(c.points)):
            p = start + i
            if parent[p] < 0:
                continue
            if c.name == "POSE_LANDMARKS":
                out["body pose"].append(p)
            elif c.name.endswith("HAND_LANDMARKS"):
                out["hand wrist (from body wrist)" if i == 0 else "fingers"].append(p)
            elif c.name == "FACE_LANDMARKS":
                out["face mesh"].append(p)
        start += len(c.points)
    return parent, {g: np.array(v, dtype=np.int64) for g, v in out.items()}


def load(path: str) -> tuple[IntArray, npt.NDArray[np.bool_], IntArray, dict[str, IntArray]]:
    """Quantized image x/y (frames, points, 2), seen mask, parents and groups."""
    pose = Pose.read(Path(path).read_bytes())
    data = np.ma.getdata(pose.body.data)[:, 0, :, :2].astype(np.float64)
    seen = ~np.ma.getmaskarray(pose.body.data)[:, 0, :, 0]
    q = np.rint(np.where(seen[..., None], data, 0.0) / STEP).astype(np.int64)
    parent, groups = child_groups(pose)
    return q, seen, parent, groups


def features(q: IntArray, seen: npt.NDArray[np.bool_], parent: IntArray, kids: IntArray) -> dict[str, IntArray]:
    """Per (frame, child, dim) values at frames t >= 2 where child and parent are seen at t, t-1, t-2.

    target = the child's change; parent = the parent's change (same frame); parent_prev = the
    parent's change one frame earlier; own_prev = the child's skeleton residual one frame earlier.
    """
    par = parent[kids]
    dc = np.diff(q[:, kids], axis=0)  # change into frame t (index t-1)
    dp = np.diff(q[:, par], axis=0)
    ok = seen[:, kids] & seen[:, par]
    ok = ok[2:] & ok[1:-1] & ok[:-2]  # frames t >= 2
    pick = np.broadcast_to(ok[..., None], dc[1:].shape)
    return {
        "target": dc[1:][pick],
        "parent": dp[1:][pick],
        "parent_prev": dp[:-1][pick],
        "own_prev": (dc[:-1] - dp[:-1])[pick],
    }


CHUNK = 32  # children per block, to bound memory on the 468-point face mesh


def lag_corr(q: IntArray, seen: npt.NDArray[np.bool_], parent: IntArray, kids: IntArray) -> list[float]:
    """Mean over children and x/y of corr(child change at t, parent change at t + lag)."""
    sums = np.zeros(len(LAGS))
    counts = np.zeros(len(LAGS))
    for i in range(0, len(kids), CHUNK):
        r = _lag_corr_block(q, seen, parent, kids[i : i + CHUNK])
        sums += np.nansum(r, axis=1)
        counts += np.isfinite(r).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return list((sums / counts).astype(float))


def _lag_corr_block(q: IntArray, seen: npt.NDArray[np.bool_], parent: IntArray, kids: IntArray) -> npt.NDArray:
    """(lags, children * 2) correlations, NaN where fewer than 25 frames overlap."""
    par = parent[kids]
    dc = np.diff(q[:, kids], axis=0).astype(np.float64)
    dp = np.diff(q[:, par], axis=0).astype(np.float64)
    ok = (seen[1:] & seen[:-1])[:, kids] & (seen[1:] & seen[:-1])[:, par]
    out: list[npt.NDArray] = []
    n = len(dc)
    for lag in LAGS:
        a = slice(max(0, -lag), n - max(0, lag))
        b = slice(max(0, lag), n - max(0, -lag))
        m = (ok[a] & ok[b])[..., None]
        x, y = np.where(m, dc[a], np.nan), np.where(m, dp[b], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            xm, ym = x - np.nanmean(x, axis=0), y - np.nanmean(y, axis=0)
            r = np.nansum(xm * ym, axis=0) / np.sqrt(np.nansum(xm**2, axis=0) * np.nansum(ym**2, axis=0))
        enough = m.sum(axis=0) >= 25
        out.append(np.where(enough, r, np.nan).ravel())
    return np.array(out)


def pass_fit(path: str) -> dict[str, object]:
    """Lag correlations and least-squares normal equations (for the extra coefficients) of one file."""
    q, seen, parent, groups = load(path)
    res: dict[str, object] = {"lags": {}, "normal": {}}
    for g, kids in groups.items():
        if not kids.size:
            continue
        res["lags"][g] = lag_corr(q, seen, parent, kids)  # type: ignore[index]
        xtx, xty = np.zeros((2, 2)), np.zeros(2)
        for i in range(0, len(kids), CHUNK):
            f = features(q, seen, parent, kids[i : i + CHUNK])
            # residual after the skeleton predictor, regressed on the extra features
            y = (f["target"] - f["parent"]).astype(np.float64)
            x = np.stack([f["parent_prev"], f["own_prev"]], axis=1).astype(np.float64)
            xtx += x.T @ x
            xty += x.T @ y
        res["normal"][g] = (xtx, xty)  # type: ignore[index]
    return res


def pass_score(path: str, coef: dict[str, dict[str, npt.NDArray[np.float64]]]) -> dict[str, dict[str, IntArray]]:
    """Residual histograms per group and predictor for one file."""
    q, seen, parent, groups = load(path)
    out: dict[str, dict[str, IntArray]] = {}
    cols = {"parent_prev": 0, "own_prev": 1}
    for g, kids in groups.items():
        if not kids.size or g not in coef:
            continue
        out[g] = {name: np.zeros(BINS, dtype=np.int64) for name in PREDICTORS}
        for i in range(0, len(kids), CHUNK):
            f = features(q, seen, parent, kids[i : i + CHUNK])
            for name, extra in PREDICTORS.items():
                if name == "delta":
                    r = f["target"]
                else:
                    pred = f["parent"].astype(np.float64)
                    for e in extra:
                        pred = pred + coef[g][name][cols[e]] * f[e]
                    r = f["target"] - np.rint(pred).astype(np.int64)
                out[g][name] += np.bincount(np.clip(r + BINS // 2, 0, BINS - 1), minlength=BINS)
    return out


def entropy(counts: IntArray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def fit(normals: list[dict[str, tuple]]) -> dict[str, dict[str, npt.NDArray[np.float64]]]:
    """Per group and predictor, the extra coefficients (zeros for unused features)."""
    out: dict[str, dict[str, npt.NDArray[np.float64]]] = {}
    for g in GROUPS:
        parts = [n[g] for n in normals if g in n]
        if not parts:
            continue
        xtx = sum(p[0] for p in parts)
        xty = sum(p[1] for p in parts)
        out[g] = {}
        for name, extra in PREDICTORS.items():
            c = np.zeros(2)
            idx = [("parent_prev", "own_prev").index(e) for e in extra]
            if idx:
                c[idx] = np.linalg.solve(xtx[np.ix_(idx, idx)], xty[idx])
            out[g][name] = c
    return out


def fig_lags(lags: dict[str, list[float]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for g, color in zip(GROUPS, (BLUE, ORANGE, AQUA, INK2), strict=True):
        ax.plot(list(LAGS), lags[g], "-o", color=color, lw=2, ms=6, mec="white", mew=1.2, label=g)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_xlabel("lag (frames; negative = parent's change earlier than the child's)")
    ax.set_ylabel("velocity correlation, child vs parent")
    ax.set_xticks(list(LAGS))
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", fontsize=8, ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Children move with their parent, not after it", pad=48)
    fig.savefig(out / "lagged_correlation.png")
    plt.close(fig)


def fig_bits(bits: dict[str, dict[str, float]], out: Path) -> None:
    shown = (("delta", MUTED), ("skeleton", BLUE), ("+ both", ORANGE))
    labels = {"delta": "delta", "skeleton": "skeleton (parent now)",
              "+ both": "skeleton + parent's previous frame + own previous residual"}  # fmt: skip
    fig, ax = plt.subplots(figsize=(7, 3.4))
    h = 0.26
    for i, g in enumerate(GROUPS):
        for j, (n, color) in enumerate(shown):
            y = i + (j - 1) * h
            ax.barh(y, bits[g][n], height=h * 0.85, color=color, label=labels[n] if i == 0 else None)
            ax.text(bits[g][n] + 0.08, y, f"{bits[g][n]:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(GROUPS)), GROUPS)
    ax.invert_yaxis()
    ax.set_xlabel("residual entropy (bits per x or y value, 1/16 px steps, held-out files)")
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=8, bbox_to_anchor=(0, 1.0), ncol=1)
    fig.savefig(out / "lagged_predictor_bits.png")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="directory searched recursively for .pose files")
    ap.add_argument("--out", type=Path, required=True, help="JSON with lag correlations, coefficients and entropies")
    ap.add_argument("--figures", type=Path, help="write lagged_correlation.png and lagged_predictor_bits.png here")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paths = sorted(str(p) for p in args.root.rglob("*.pose"))
    train, test = paths[::2], paths[1::2]
    with ProcessPoolExecutor(args.workers) as pool:
        log.info("pass 1: lag correlations and fits on %d files", len(paths))
        first = list(pool.map(pass_fit, paths, chunksize=4))
        coef = fit([r["normal"] for r in first[::2]])  # train files only
        log.info("pass 2: scoring %d held-out files", len(test))
        hists = list(pool.map(pass_score, test, [coef] * len(test), chunksize=4))
    lags = {g: list(np.nanmean([r["lags"][g] for r in first if g in r["lags"]], axis=0)) for g in GROUPS}
    bits: dict[str, dict[str, float]] = {}
    for g in GROUPS:
        bits[g] = {}
        for n in PREDICTORS:
            total = sum(h[g][n] for h in hists if g in h)
            bits[g][n] = entropy(total)
    result = {
        "files": len(paths),
        "train_files": len(train),
        "test_files": len(test),
        "lags": list(LAGS),
        "lag_correlation": lags,
        "coefficients": {
            g: {n: c.tolist() for n, c in d.items() if n not in ("delta", "skeleton")} for g, d in coef.items()
        },
        "bits_per_value": bits,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps({"lag_correlation": lags, "bits_per_value": bits, "coefficients": result["coefficients"]}, indent=1)
    )
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        fig_lags(lags, args.figures)
        fig_bits(bits, args.figures)


if __name__ == "__main__":
    main()
