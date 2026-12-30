#!/usr/bin/env python3
"""
Build clean 1-sentence-per-line corpora under ./corpus/ without Sudachi.
Filters out URLs, HTML/markup noise, overly short/long lines, and splits long lines on '。'.
"""

import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "corpus"

MIN_CHARS = 4
MAX_CHARS = 128

URL_RE = re.compile(r"https?://|www\.|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
NOISE_RE = re.compile(r"[<>\\{}\[\]|`~^]|&(?:amp|lt|gt|quot|nbsp);")
JP_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
MULTI_SPACE_RE = re.compile(r"\s+")


def is_clean_sentence(s: str) -> bool:
    n = len(s)
    if n < MIN_CHARS or n > MAX_CHARS:
        return False
    if URL_RE.search(s) or NOISE_RE.search(s):
        return False
    # 日本語文字が半分以上含まれること
    jp_count = len(JP_CHAR_RE.findall(s))
    if jp_count * 2 < n:
        return False
    return True


def iter_clean_sentences(line: str):
    line = MULTI_SPACE_RE.sub(" ", line.strip())
    if not line:
        return
    if len(line) <= MAX_CHARS and "。" not in line:
        if is_clean_sentence(line):
            yield line
        return
    for part in line.split("。"):
        p = part.strip()
        if not p:
            continue
        if len(p) + 1 <= MAX_CHARS:
            sent = p + "。"
            if is_clean_sentence(sent):
                yield sent


SHARD_SENTENCES = 500_000


def process_source(name: str, src_dir: Path, out_dir: Path, max_sentences: int = 0) -> None:
    if not src_dir.exists():
        print(f"[SKIP] {src_dir} not found")
        return
    files = sorted(p for p in src_dir.rglob("*.txt") if p.is_file())
    if not files:
        print(f"[SKIP] no .txt files in {src_dir}")
        return

    t0 = time.time()
    written = 0
    shard_written = 0
    shard_idx = 1
    scanned_lines = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}_{shard_idx:03d}.txt"
    out = out_path.open("w", encoding="utf-8", buffering=1 << 20)
    try:
        for fp in files:
            try:
                with fp.open("r", encoding="utf-8", errors="ignore", buffering=1 << 20) as f:
                    for line in f:
                        scanned_lines += 1
                        for sent in iter_clean_sentences(line):
                            if shard_written >= SHARD_SENTENCES:
                                out.close()
                                shard_idx += 1
                                shard_written = 0
                                out_path = out_dir / f"{name}_{shard_idx:03d}.txt"
                                out = out_path.open("w", encoding="utf-8", buffering=1 << 20)
                            out.write(sent)
                            out.write("\n")
                            written += 1
                            shard_written += 1
                            if max_sentences > 0 and written >= max_sentences:
                                break
                        if max_sentences > 0 and written >= max_sentences:
                            break
            except Exception as e:
                print(f"[WARN] failed reading {fp}: {e}", file=sys.stderr)
            if max_sentences > 0 and written >= max_sentences:
                break
    finally:
        out.close()

    elapsed = time.time() - t0
    print(
        f"[DONE] {name}: {written:,} sentences in {shard_idx} shard(s) (scanned {scanned_lines:,} lines, {elapsed:.1f}s) -> {out_dir}/{name}_*.txt"
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sources = [
        ("zenz", ROOT / "corpus_zenz", OUT_DIR, 0),
        ("jawiki", ROOT / "corpus_jawiki", OUT_DIR, 0),
        ("fineweb", ROOT / "corpus_fineweb", OUT_DIR, 2_000_000),
    ]
    for name, src_dir, out_dir, max_s in sources:
        process_source(name, src_dir, out_dir, max_s)


if __name__ == "__main__":
    main()
