"""Can points be predicted from their neighbours? Three experiments for issue #7.

1. **Hand synergies.** PCA of hand motion (frame-to-frame velocity) and of skeleton
   residuals: how many components cover 90% of the variance?
2. **Lossless: predict a hand point's residual from the hand's earlier points.** In the
   codec's decode order, every earlier point of the same hand is already known when a
   point is decoded, so a linear predictor fitted on training files can be applied
   without loss. Measured as the change in order-0 entropy of the stored integers, on
   held-out files.
3. **Lossy: drop points and rebuild them.** Face mesh rebuilt from K anchor points, and
   each hand point rebuilt from the rest of its hand, with linear maps fitted on
   training files; error in pixels on held-out files.

Files are split by name parity within each language subset, so train and test share no
file (signers can still overlap). Each file contributes at most ``--frames`` frames.

    python scripts/neighbour_prediction.py POSE_DIR --out results/osb-2026-12/neighbour_prediction.json \
        --figures docs/figures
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

from pose_compression.codecs import QuantizedPoseCodec

log = logging.getLogger(__name__)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"
CODEC = QuantizedPoseCodec(predictor="parent", zstd_level=9)
STEP = 1 / 16  # the codec's x/y step in px
HANDS = ("LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS")
FACE_N = 468  # the first 468 face points exist in both OSB headers (576 and 586 points)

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


def extract(path: str, max_frames: int, seed: int) -> dict[str, npt.NDArray]:
    """Per hand: positions relative to the wrist, velocities and skeleton residuals (x/y only);
    face: positions relative to the nose tip. Only frames where the part is fully detected."""
    pose = Pose.read(Path(path).read_bytes())
    offset, start = {}, 0
    for c in pose.header.components:
        offset[c.name] = start
        start += len(c.points)
    xy = np.ma.getdata(pose.body.data)[:, 0, :, :2].astype(np.float64)
    seen = ~np.ma.getmaskarray(pose.body.data)[:, 0, :, 0]
    residual = CODEC.residuals(pose)[:, 0, :, :2].astype(np.float64) * STEP  # px
    rng = np.random.default_rng(seed)
    out: dict[str, npt.NDArray] = {}
    for hand in HANDS:
        idx = np.arange(offset[hand], offset[hand] + 21)
        ok = seen[:, idx].all(axis=1)
        ok[1:] &= ok[:-1]  # velocity and residual need the previous frame too
        ok[0] = False
        frames = np.flatnonzero(ok)
        if len(frames) > max_frames:
            frames = np.sort(rng.choice(frames, max_frames, replace=False))
        pos = xy[frames][:, idx]
        out[f"{hand}/pos"] = pos - pos[:, :1]
        out[f"{hand}/vel"] = xy[frames][:, idx] - xy[frames - 1][:, idx]
        out[f"{hand}/res"] = residual[frames][:, idx]
    idx = np.arange(offset["FACE_LANDMARKS"], offset["FACE_LANDMARKS"] + FACE_N)
    ok = seen[:, idx].all(axis=1)
    frames = np.flatnonzero(ok)
    if len(frames) > max_frames:
        frames = np.sort(rng.choice(frames, max_frames, replace=False))
    face = xy[frames][:, idx]
    out["face/pos"] = face - face[:, 1:2]  # relative to the nose tip (face point 1)
    return out


def stack(parts: list[dict[str, npt.NDArray]], key: str) -> npt.NDArray:
    arrays = [p[key] for p in parts if key in p and len(p[key])]
    return np.concatenate(arrays) if arrays else np.empty((0,))


def entropy_bits(values: npt.NDArray) -> float:
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def lstsq(x: npt.NDArray, y: npt.NDArray, ridge: float = 1e-3) -> npt.NDArray:
    """Least squares with a small ridge and an intercept column."""
    x1 = np.hstack([x, np.ones((len(x), 1))])
    gram = x1.T @ x1
    gram[np.diag_indices_from(gram)] += ridge * np.trace(gram) / len(gram)
    return np.linalg.solve(gram, x1.T @ y)


def apply(w: npt.NDArray, x: npt.NDArray) -> npt.NDArray:
    return np.hstack([x, np.ones((len(x), 1))]) @ w


def pca_components(data: npt.NDArray, share: float = 0.9) -> tuple[int, list[float]]:
    flat = data.reshape(len(data), -1)
    flat = flat - flat.mean(axis=0)
    s = np.linalg.svd(flat, compute_uv=False) ** 2
    cumulative = np.cumsum(s) / s.sum()
    return int(np.searchsorted(cumulative, share) + 1), cumulative.tolist()


def experiment_synergies(train: list, test: list) -> dict:
    out = {}
    for hand in HANDS:
        for kind in ("vel", "res"):
            data = np.concatenate([stack(train, f"{hand}/{kind}"), stack(test, f"{hand}/{kind}")])
            n90, curve = pca_components(data)
            out[f"{hand}/{kind}"] = {"components_90": n90, "cumulative": curve[:42]}
    return out


def experiment_causal(train: list, test: list) -> dict:
    """Predict each hand point's residual (x, y) from the residuals of the hand's earlier points."""
    out = {}
    for hand in HANDS:
        tr, te = stack(train, f"{hand}/res"), stack(test, f"{hand}/res")
        before, after = 0.0, 0.0
        per_point = []
        for i in range(1, 21):
            x_tr, x_te = tr[:, :i].reshape(len(tr), -1), te[:, :i].reshape(len(te), -1)
            w = lstsq(x_tr, tr[:, i])
            # The decoder adds back round(prediction) in the codec's integer units.
            stored = np.round(te[:, i] / STEP)
            predicted = np.round(apply(w, x_te) / STEP)
            b = sum(entropy_bits(stored[:, d]) for d in range(2))
            a = sum(entropy_bits(stored[:, d] - predicted[:, d]) for d in range(2))
            before += b
            after += a
            per_point.append({"point": i, "bits_before": b, "bits_after": a})
        out[hand] = {"bits_before": before, "bits_after": after, "saving": 1 - after / before, "points": per_point}
    return out


def farthest_points(mean_shape: npt.NDArray, k: int) -> list[int]:
    """Spread-out anchors on the mean face: start at the nose tip, add the farthest point each time."""
    chosen = [1]
    d = np.linalg.norm(mean_shape - mean_shape[1], axis=1)
    while len(chosen) < k:
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(mean_shape - mean_shape[nxt], axis=1))
    return chosen


def experiment_face(train: list, test: list, ks: Sequence[int]) -> dict:
    tr, te = stack(train, "face/pos"), stack(test, "face/pos")
    mean_shape = tr.mean(axis=0)
    out = {}
    for k in ks:
        anchors = farthest_points(mean_shape, k)
        rest = [i for i in range(FACE_N) if i not in anchors]
        w = lstsq(tr[:, anchors].reshape(len(tr), -1), tr[:, rest].reshape(len(tr), -1))
        pred = apply(w, te[:, anchors].reshape(len(te), -1)).reshape(len(te), len(rest), 2)
        err = np.linalg.norm(pred - te[:, rest], axis=2)
        out[str(k)] = {
            "anchors": anchors,
            "median_px": float(np.median(err)),
            "p95_px": float(np.percentile(err, 95)),
            "max_point_p95_px": float(np.percentile(err, 95, axis=0).max()),
        }
    return out


def experiment_drop_hand(train: list, test: list) -> dict:
    """Rebuild each hand point (relative to the wrist) from the other 19 non-wrist points."""
    out = {}
    for hand in HANDS:
        tr, te = stack(train, f"{hand}/pos"), stack(test, f"{hand}/pos")
        rows = []
        for i in range(1, 21):
            others = [j for j in range(1, 21) if j != i]
            w = lstsq(tr[:, others].reshape(len(tr), -1), tr[:, i])
            err = np.linalg.norm(apply(w, te[:, others].reshape(len(te), -1)) - te[:, i], axis=1)
            rows.append({"point": i, "median_px": float(np.median(err)), "p95_px": float(np.percentile(err, 95))})
        out[hand] = rows
    return out


def run(files: list[Path], frames: int, workers: int) -> dict:
    by_subset: dict[str, list[Path]] = {}
    for f in files:
        by_subset.setdefault(f.parent.name, []).append(f)
    split = {f: k % 2 for fs in by_subset.values() for k, f in enumerate(sorted(fs))}
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(extract, map(str, files), [frames] * len(files), range(len(files))))
    train = [p for f, p in zip(files, parts, strict=True) if split[f] == 0]
    test = [p for f, p in zip(files, parts, strict=True) if split[f] == 1]
    log.info("train %d files, test %d files", len(train), len(test))
    return {
        "files": {"train": len(train), "test": len(test), "frames_per_file": frames},
        "synergies": experiment_synergies(train, test),
        "causal": experiment_causal(train, test),
        "face": experiment_face(train, test, (5, 10, 20, 40, 80, 160)),
        "drop_hand": experiment_drop_hand(train, test),
    }


def figure(result: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"wspace": 0.32})
    ax = axes[0]
    for key, label, color in (
        ("RIGHT_HAND_LANDMARKS/vel", "velocity", BLUE),
        ("RIGHT_HAND_LANDMARKS/res", "skeleton residual", ORANGE),
    ):
        curve = 100 * np.array(result["synergies"][key]["cumulative"])
        n = result["synergies"][key]["components_90"]
        ax.plot(np.arange(1, len(curve) + 1), curve, color=color, lw=2, label=f"{label} (90% at {n})")
    ax.axhline(90, color=AXIS, lw=0.8)
    ax.set_xlabel("principal components (of 42: 21 points x, y)")
    ax.set_ylabel("variance covered (%)")
    ax.set_title("Right-hand motion: how many dimensions?")
    ax.legend(loc="lower right")
    ax.grid(color=GRID)

    ax = axes[1]
    face = result["face"]
    ks = [int(k) for k in face]
    ax.plot(ks, [face[str(k)]["median_px"] for k in ks], marker="o", color=BLUE, lw=2, label="median")
    ax.plot(ks, [face[str(k)]["p95_px"] for k in ks], marker="o", color=ORANGE, lw=2, label="95th percentile")
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlabel("anchor points kept (of 468)")
    ax.set_ylabel("error of rebuilt points (px)")
    ax.set_title("Face mesh rebuilt from K anchors")
    ax.legend(loc="upper right")
    ax.grid(color=GRID)

    ax = axes[2]
    rows = result["drop_hand"]["RIGHT_HAND_LANDMARKS"]
    names = ["T1", "T2", "T3", "T4"] + [f"{f}{j}" for f in "IMRP" for j in range(1, 5)]
    ax.bar(names, [r["median_px"] for r in rows], color=BLUE, label="median")
    ax.scatter(names, [r["p95_px"] for r in rows], color=ORANGE, s=24, zorder=3, label="95th percentile")
    ax.set_ylabel("error when rebuilt from the other points (px)")
    ax.set_title("Right hand: drop one point, rebuild it")
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(0, max(r["p95_px"] for r in rows) * 1.3)
    ax.legend(loc="upper right", ncols=2)
    ax.grid(axis="y", color=GRID)
    files = result["files"]
    fig.suptitle(
        f"Predicting points from their neighbours (fitted on {files['train']} OSB files, tested on {files['test']})",
        x=0.125,
        y=1.04,
        ha="left",
        fontsize=11,
        fontweight="bold",
        color=INK,
    )
    fig.savefig(out / "neighbour_prediction.png")
    plt.close(fig)


def face_example(files: list[Path], out: Path, k: int = 40, frames: int = 300, workers: int = 2) -> None:
    """One real face next to the same face rebuilt from k anchors, and the error per point.

    The rebuild is fitted on the training half of `files` (same split as `run`) and the example frame is
    the one closest to the median error in the first test file that has a fully detected face.
    """
    by_subset: dict[str, list[Path]] = {}
    for f in files:
        by_subset.setdefault(f.parent.name, []).append(f)
    train_files = [f for fs in by_subset.values() for i, f in enumerate(sorted(fs)) if i % 2 == 0]
    test_files = [f for fs in by_subset.values() for i, f in enumerate(sorted(fs)) if i % 2 == 1]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(extract, map(str, train_files), [frames] * len(train_files), range(len(train_files))))
    tr = stack(parts, "face/pos")
    anchors = farthest_points(tr.mean(axis=0), k)
    rest = [i for i in range(FACE_N) if i not in anchors]
    w = lstsq(tr[:, anchors].reshape(len(tr), -1), tr[:, rest].reshape(len(tr), -1))
    for f in test_files:
        te = extract(str(f), frames, 0)["face/pos"]
        if len(te):
            break
    pred = apply(w, te[:, anchors].reshape(len(te), -1)).reshape(len(te), len(rest), 2)
    err = np.linalg.norm(pred - te[:, rest], axis=2)
    pick = int(np.argmin(np.abs(np.median(err, axis=1) - np.median(err))))
    real = te[pick]
    rebuilt = real.copy()
    rebuilt[rest] = pred[pick]
    e = np.zeros(FACE_N)
    e[rest] = err[pick]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5), gridspec_kw={"wspace": 0.05})
    for ax in axes:
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    ax = axes[0]
    ax.scatter(*real.T, s=4, color=INK2, lw=0)
    ax.scatter(*real[anchors].T, s=28, color=ORANGE, edgecolor="white", lw=0.6, zorder=3)
    ax.set_title(f"Real face mesh: {FACE_N} points,\nthe {k} kept anchors in orange", loc="left")
    ax = axes[1]
    ax.scatter(*real.T, s=10, color=MUTED, lw=0, label="real")
    ax.scatter(*rebuilt[rest].T, s=3, color=BLUE, lw=0, label=f"rebuilt from {k} anchors")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), ncols=2, markerscale=3)
    ax.set_title("Rebuilt (blue) over real (grey)", loc="left")
    ax = axes[2]
    seq = mpl.colors.LinearSegmentedColormap.from_list("seq", ["#dbe9fa", BLUE, "#0f3d73"])
    sc = ax.scatter(*real.T, s=9, c=e, cmap=seq, vmin=0, vmax=max(2.0, float(np.percentile(e, 99))), lw=0)
    ax.scatter(*real[anchors].T, s=10, color="white", edgecolor=INK2, lw=0.5, zorder=3)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("error (px)", color=INK2)
    cb.outline.set_visible(False)
    worst = f"max {err[pick].max():.1f} px (anchors white)"
    ax.set_title(f"Error per point: median {np.median(err[pick]):.2f} px,\n{worst}", loc="left")
    name = f.name.split("_cb")[0].split("_kgh")[0][:3]
    fig.suptitle(
        f"One frame from a held-out {name} video: the face mesh is nearly a function of {k} of its points "
        f"(face about {np.ptp(real[:, 0]):.0f} px wide)",
        x=0.125, y=1.0, ha="left", fontsize=11, fontweight="bold", color=INK,
    )  # fmt: skip
    fig.savefig(out / "face_from_anchors_example.png")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pose_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="JSON of results")
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--frames", type=int, default=1500, help="frames sampled per file")
    parser.add_argument("--per-subset", type=int, default=6, help="files per language subset")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--pattern", default="*.pose")
    parser.add_argument("--face-example", action="store_true", help="also draw face_from_anchors_example.png")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.out.exists():
        result = json.loads(args.out.read_text())
    else:
        files = []
        for subset in sorted(p for p in args.pose_dir.iterdir() if p.is_dir()):
            files += sorted(subset.glob(args.pattern))[: args.per_subset]
        result = run(files, args.frames, args.workers)
        args.out.write_text(json.dumps(result, indent=1))
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        figure(result, args.figures)
        if args.face_example:
            files = []
            for subset in sorted(p for p in args.pose_dir.iterdir() if p.is_dir()):
                files += sorted(subset.glob(args.pattern))[: args.per_subset]
            face_example(files, args.figures, workers=min(args.workers, 3))


if __name__ == "__main__":
    main()
