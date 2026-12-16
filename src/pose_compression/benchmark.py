"""Benchmark codecs on a folder of .pose files.

For every file and codec this records the compressed size, the time to encode
and the time to load back a Pose, and how far the loaded Pose is from the
original (exact byte equality for lossless codecs, max/p99 coordinate error for
lossy ones). Results go to a CSV, one row per (file, codec).

Usage:
    python -m pose_compression.benchmark POSE_DIR --out results.csv [--workers 3]
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TypeVar

import numpy as np
from pose_format import Pose

from pose_compression.codecs import (
    Bz2Codec,
    Codec,
    GzipCodec,
    QuantizedPoseCodec,
    RawCodec,
    XzCodec,
    ZstdCodec,
    unit_scale,
)

log = logging.getLogger(__name__)
T = TypeVar("T")


CODEC_SETS = ("fast", "slow", "all")


def codec_set(name: str) -> list[Codec]:
    """Codecs to run. "fast" suits every file; "slow" (minutes per 100 MB) suits a subsample."""
    if name not in CODEC_SETS:
        raise ValueError(f"codec set must be one of {CODEC_SETS}, got {name!r}")
    # The ablations keep image z at the x/y step (image_z_step=None), as in results/osb-2026-12.
    same_z = {"image_z_step": None}
    fast: list[Codec] = [
        RawCodec(),
        GzipCodec(6),
        ZstdCodec(3),
        ZstdCodec(9),
        # ablations at 1/16 px: prediction, byte shuffle and zigzag
        QuantizedPoseCodec(predictor="none", zigzag=False, shuffle=True, zstd_level=9, **same_z),
        QuantizedPoseCodec(predictor="delta", zigzag=False, shuffle=False, zstd_level=9, **same_z),
        QuantizedPoseCodec(predictor="delta", zigzag=False, shuffle=True, zstd_level=9, **same_z),
        QuantizedPoseCodec(predictor="delta", zigzag=True, shuffle=True, zstd_level=3, **same_z),
        QuantizedPoseCodec(predictor="delta", zigzag=True, shuffle=True, zstd_level=9, **same_z),
        # coarser steps
        QuantizedPoseCodec(image_step=1 / 4, zstd_level=9, **same_z),
        QuantizedPoseCodec(image_step=1.0, world_step=1e-3, zstd_level=9, **same_z),
        # skeleton (parent-joint) prediction
        QuantizedPoseCodec(predictor="parent", zstd_level=9, **same_z),
        QuantizedPoseCodec(image_step=1 / 4, predictor="parent", zstd_level=9, **same_z),
        QuantizedPoseCodec(image_step=1.0, world_step=1e-3, predictor="parent", zstd_level=9, **same_z),
        # default z step (1 px)
        QuantizedPoseCodec(predictor="parent", zstd_level=9),
        QuantizedPoseCodec(image_step=1 / 4, predictor="parent", zstd_level=9),
        QuantizedPoseCodec(predictor="parent", zstd_level=9, drop_image_z=True),
    ]
    slow: list[Codec] = [
        ZstdCodec(19),
        Bz2Codec(9),
        XzCodec(6),
        QuantizedPoseCodec(zstd_level=19, **same_z),
        QuantizedPoseCodec(predictor="parent", zstd_level=19, **same_z),
    ]
    return {"fast": fast, "slow": slow, "all": fast + slow}[name]


@dataclass(frozen=True)
class Row:
    file: str
    subset: str
    codec: str
    lossless_codec: bool
    frames: int
    people: int
    points: int
    unmasked_fraction: float
    raw_bytes: int
    encoded_bytes: int
    ratio: float
    bits_per_point_frame: float
    encode_s: float
    load_s: float
    roundtrip_ok: bool
    mask_equal: bool
    image_max_err: float
    image_p99_err: float
    image_xy_max_err: float
    image_z_max_err: float
    world_max_err: float
    conf_max_err: float


def best_time(fn: Callable[[], T], repeats: int) -> tuple[T, float]:
    """Run fn `repeats` times; return its last result and the fastest wall time."""
    best = float("inf")
    result: T
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    return result, best


def compare(original: Pose, loaded: Pose) -> dict[str, float | bool]:
    """Errors of `loaded` against `original` on unmasked points, in pixels (image) and metres (world).

    Every dimension counts, z included, converted with :func:`unit_scale`; image x/y and image z
    maxima are also reported separately.
    """
    a = np.ma.getdata(original.body.data).astype(np.float32, copy=False)
    b = np.ma.getdata(loaded.body.data).astype(np.float32, copy=False)
    mask_a = np.ma.getmaskarray(original.body.data)[..., 0]
    mask_b = np.ma.getmaskarray(loaded.body.data)[..., 0]
    if a.shape != b.shape:
        raise ValueError(f"shape changed: {a.shape} -> {b.shape}")

    scale, world = unit_scale(original.header)
    err = np.abs(a - b) * scale.astype(np.float32)[None, None]
    valid = ~mask_a
    image_points = err[:, :, ~world][valid[:, :, ~world]]  # (n, dims)
    image_err = image_points.ravel()
    world_err = err[:, :, world][valid[:, :, world]].ravel()
    conf_err = np.abs(np.asarray(original.body.confidence, np.float64) - np.asarray(loaded.body.confidence, np.float64))
    return {
        "mask_equal": bool(np.array_equal(mask_a, mask_b)),
        "image_max_err": float(image_err.max(initial=0.0)),
        "image_p99_err": float(np.percentile(image_err, 99)) if image_err.size else 0.0,
        "image_xy_max_err": float(image_points[:, :2].max(initial=0.0)),
        "image_z_max_err": float(image_points[:, 2:].max(initial=0.0)),
        "world_max_err": float(world_err.max(initial=0.0)),
        "conf_max_err": float(conf_err.max(initial=0.0)),
    }


def benchmark_file(path: Path, root: Path, codecs: Sequence[Codec], repeats: int) -> list[Row]:
    raw = path.read_bytes()
    original = Pose.read(raw)
    frames, people, points, _ = original.body.data.shape
    unmasked = float(1 - np.ma.getmaskarray(original.body.data)[..., 0].mean())
    rel = path.relative_to(root)
    subset = rel.parts[0] if len(rel.parts) > 1 else ""

    rows = []
    for codec in codecs:
        blob, encode_s = best_time(partial(codec.encode, raw), repeats)
        loaded, load_s = best_time(partial(codec.load, blob), repeats)
        # Lossless codecs must give back the exact bytes; lossy ones are judged by the error columns.
        roundtrip_ok = not codec.lossless or codec.decompress(blob) == raw  # type: ignore[attr-defined]
        errors = compare(original, loaded)
        rows.append(
            Row(
                file=str(rel),
                subset=subset,
                codec=codec.name,
                lossless_codec=codec.lossless,
                frames=frames,
                people=people,
                points=points,
                unmasked_fraction=unmasked,
                raw_bytes=len(raw),
                encoded_bytes=len(blob),
                ratio=len(raw) / len(blob),
                bits_per_point_frame=8 * len(blob) / max(frames * people * points, 1),
                encode_s=encode_s,
                load_s=load_s,
                roundtrip_ok=roundtrip_ok,
                **errors,  # type: ignore[arg-type]
            )
        )
    return rows


def _worker(path: str, root: str, codecs: str, only: str | None, repeats: int) -> list[dict]:
    chosen = [c for c in codec_set(codecs) if only is None or re.search(only, c.name)]
    rows = benchmark_file(Path(path), Path(root), chosen, repeats)
    return [asdict(r) for r in rows]


def find_pose_files(root: Path, pattern: str) -> list[Path]:
    return sorted(p for p in root.rglob(pattern) if p.is_file())


def write_rows(out: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pose_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="CSV of per-file, per-codec results")
    parser.add_argument("--pattern", default="*.pose", help="glob for pose files (default: *.pose)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--repeats", type=int, default=1, help="timing repeats per operation; the fastest is kept")
    parser.add_argument("--codecs", choices=CODEC_SETS, default="fast", help="which codec set to run (default: fast)")
    parser.add_argument("--only", help="regex: keep only codecs whose name matches")
    parser.add_argument("--files", type=Path, help="text file listing pose files (relative to pose_dir) to use")
    parser.add_argument("--limit", type=int, help="only the first N files (for a quick run)")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.files:
        files = [args.pose_dir / line.strip() for line in args.files.read_text().splitlines() if line.strip()]
    else:
        files = find_pose_files(args.pose_dir, args.pattern)
    files = files[: args.limit]
    if not files:
        parser.error(f"no files matching {args.pattern!r} under {args.pose_dir}")
    log.info("%d files, %d workers", len(files), args.workers)

    rows: list[dict] = []
    failures = 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(_worker, str(p), str(args.pose_dir), args.codecs, args.only, args.repeats): p for p in files
        }
        for done, future in enumerate(as_completed(futures), 1):
            try:
                rows.extend(future.result())
            except Exception:
                failures += 1
                log.exception("failed on %s", futures[future])
            if done % 10 == 0 or done == len(files):
                write_rows(args.out, rows)
                log.info("%d/%d files done", done, len(files))
    write_rows(args.out, rows)
    log.info("wrote %d rows to %s (%d files failed)", len(rows), args.out, failures)


if __name__ == "__main__":
    main()
