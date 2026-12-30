#!/usr/bin/env python3
"""Split corpus/jawiki/*.text.txt (1 article/line) into 1 sentence/line (4..=128 chars)."""

import time
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "corpus" / "jawiki"
MIN_CHARS = 4
MAX_CHARS = 128


def is_jp(s: str) -> bool:
    return any("\u3040" <= c <= "\u9fff" for c in s)


def split_file(path: Path) -> int:
    tmp = path.with_suffix(".tmp")
    written = 0
    with path.open("r", encoding="utf-8", errors="ignore", buffering=1 << 20) as src, \
         tmp.open("w", encoding="utf-8", buffering=1 << 20) as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            start = 0
            n = len(line)
            for i, ch in enumerate(line):
                if ch in "。！？":
                    s = line[start:i + 1].strip()
                    slen = len(s)
                    if MIN_CHARS <= slen <= MAX_CHARS and is_jp(s):
                        dst.write(s)
                        dst.write("\n")
                        written += 1
                    start = i + 1
            if start < n:
                s = line[start:].strip()
                slen = len(s)
                if MIN_CHARS <= slen <= MAX_CHARS and is_jp(s):
                    dst.write(s)
                    dst.write("\n")
                    written += 1
    tmp.replace(path)
    return written


def main():
    t0 = time.time()
    files = sorted(DIR.glob("jawiki_*.text.txt"))
    total = 0
    for fp in files:
        cnt = split_file(fp)
        total += cnt
        print(f"[OK] {fp.name}: {cnt:,} sentences")
    print(f"[DONE] {len(files)} files, {total:,} sentences ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
