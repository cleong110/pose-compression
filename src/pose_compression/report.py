"""Summarize benchmark CSVs as Markdown tables.

Usage:
    python -m pose_compression.report results.csv [more.csv ...] --out report.md
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

MB = 1e6


def codec_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per codec. Ratios and throughput are totals over all files (big files weigh more)."""
    df = df.assign(point_frames=df.frames * df.people * df.points)
    g = df.groupby("codec", sort=False)
    out = pd.DataFrame(
        {
            "files": g.size(),
            "ratio (total)": g.raw_bytes.sum() / g.encoded_bytes.sum(),
            "ratio (median file)": g.ratio.median(),
            "ratio (min file)": g.ratio.min(),
            "bits/point/frame": 8 * g.encoded_bytes.sum() / g.point_frames.sum(),
            "encode MB/s": g.raw_bytes.sum() / MB / g.encode_s.sum(),
            "load MB/s": g.raw_bytes.sum() / MB / g.load_s.sum(),
            "max err px": g.image_max_err.max(),
            "max x/y err px": g.image_xy_max_err.max() if "image_xy_max_err" in df else float("nan"),
            "max z err px": g.image_z_max_err.max() if "image_z_max_err" in df else float("nan"),
            "p99 err px (worst file)": g.image_p99_err.max(),
            "max world err mm": 1000 * g.world_max_err.max(),
            "all round-trips ok": g.roundtrip_ok.all() & g.mask_equal.all(),
        }
    )
    return out.dropna(axis="columns", how="all").sort_values("ratio (total)")


def subset_ratios(df: pd.DataFrame, codecs: Sequence[str]) -> pd.DataFrame:
    """Total compression ratio per language subset for the chosen codecs."""
    sub = df[df.codec.isin(codecs)]
    g = sub.groupby(["subset", "codec"])
    table = (g.raw_bytes.sum() / g.encoded_bytes.sum()).unstack("codec")[list(codecs)]
    files = sub[sub.codec == codecs[0]].groupby("subset")
    table.insert(0, "files", files.size())
    table.insert(1, "GB", files.raw_bytes.sum() / 1e9)
    table.insert(2, "unmasked", files.unmasked_fraction.mean())
    return table.sort_values(codecs[-1])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csvs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--subset-codecs",
        nargs="+",
        default=["zstd-3", "quant-0.0625px-delta-zz-shuf-zstd9", "quant-0.0625px-z1px-parent-zz-shuf-zstd9"],
    )
    args = parser.parse_args(argv)

    df = pd.concat([pd.read_csv(csv) for csv in args.csvs], ignore_index=True)
    df = df.drop_duplicates(["file", "codec"], keep="last")
    sections = [
        f"# {df.file.nunique()} files, {df.drop_duplicates('file').raw_bytes.sum() / 1e9:.1f} GB\n",
        "Codecs run on a subsample report only those files: compare `files` before comparing rows.\n",
        codec_summary(df).to_markdown(floatfmt=".3g") + "\n",
    ]
    present = [c for c in args.subset_codecs if c in set(df.codec)]
    if present:
        sections.append("## Total ratio by language subset\n")
        sections.append(subset_ratios(df, present).to_markdown(floatfmt=".3g") + "\n")
    args.out.write_text("\n".join(sections))


if __name__ == "__main__":
    main()
