"""Download the .pose files of an Open Sign Bibles sample from the Hugging Face Hub.

The published dataset (bible-nlp/sign-bibles) is a set of WebDataset tar shards that
also hold the videos. This reads only the tar headers and the wanted members, with
HTTP range requests, so it never downloads a video.

Usage:
    python scripts/fetch_osb_sample.py results/osb-2026-12/sample.csv OUT_DIR

sample.csv has columns key (sample key, which starts with the language subset) and
shard (path of the tar in the dataset repo). Files land in OUT_DIR/<subset>/.
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

log = logging.getLogger(__name__)
BASE = "https://huggingface.co/datasets/bible-nlp/sign-bibles/resolve/main/"
DEFAULT_SUFFIXES = ("pose-mediapipe.pose",)


class HttpFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, backed by HTTP range requests."""

    def __init__(self, url: str) -> None:
        self.session = requests.Session()
        response = self.session.head(url, allow_redirects=True, timeout=60)
        response.raise_for_status()
        self.url = response.url
        self.size = int(response.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer: bytearray | memoryview) -> int:  # type: ignore[override]
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        response = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=300)
        response.raise_for_status()
        if response.status_code != 206:  # a server that ignores Range sends the whole file
            raise OSError(f"range request not honoured ({response.status_code}) for {self.url}")
        data = response.content
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_shard(shard: str, keys: set[str], out: Path, suffixes: tuple[str, ...]) -> int:
    fetched = 0
    stream = io.BufferedReader(HttpFile(BASE + shard), buffer_size=4096)
    with tarfile.open(fileobj=stream, mode="r:") as tar:
        for member in tar:
            basename = member.name.rsplit("/", 1)[-1]
            key, _, suffix = basename.partition(".")
            if key not in keys or suffix not in suffixes:
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            dest = out / key.split("_", 1)[0] / basename
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_name(dest.name + ".part")
            partial.write_bytes(extracted.read())
            partial.replace(dest)
            fetched += 1
    return fetched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path, help="CSV with key and shard columns")
    parser.add_argument("out", type=Path)
    parser.add_argument("--suffix", action="append", help="member suffix to fetch (default: pose-mediapipe.pose)")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    suffixes = tuple(args.suffix or DEFAULT_SUFFIXES)

    by_shard: dict[str, set[str]] = defaultdict(set)
    with args.sample.open(newline="") as f:
        for row in csv.DictReader(f):
            by_shard[row["shard"]].add(row["key"])

    total = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch_shard, s, k, args.out, suffixes): s for s, k in by_shard.items()}
        for future in as_completed(futures):
            try:
                total += future.result()
            except Exception:
                log.exception("failed on shard %s", futures[future])
    log.info("fetched %d files from %d shards into %s", total, len(by_shard), args.out)


if __name__ == "__main__":
    main()
