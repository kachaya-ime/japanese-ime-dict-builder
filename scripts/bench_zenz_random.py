#!/usr/bin/env python3
"""downloads/zenz/*.jsonl（巨大オリジナル JSONL）からランダムシークで高速サンプリングし、
target/release/ajimee-bench.exe で 3 段階 IME エンジンの精度をテストする PC 用スクリプト。

使用例:
  # 毎回ランダムに 1,000 件（文脈あり 500 / なし 500）を抽出してテスト
  python scripts/bench_zenz_random.py

  # シード固定・3,000 件・beam=8 でテスト
  python scripts/bench_zenz_random.py --count 3000 --seed 42 --beam 8 -j 8

  # 特定ファイルのみ指定し、抽出した JSON を work/ に保存
  python scripts/bench_zenz_random.py --input downloads/zenz/train_wikipedia.jsonl --count 500 --save-json work/zenz_sample.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def resolve_inputs(inputs: list[str] | None) -> list[Path]:
    if inputs:
        paths = [Path(p) for p in inputs]
    else:
        default_dir = Path("downloads/zenz")
        paths = sorted(default_dir.glob("*.jsonl"))
    existing = [p for p in paths if p.is_file() and p.stat().st_size > 0]
    if not existing:
        raise FileNotFoundError(
            "入力 JSONL ファイルが見つかりません。downloads/zenz/*.jsonl を配置するか --input で指定してください。"
        )
    return existing


def sample_one_record(fp, file_size: int, rng: random.Random) -> dict | None:
    """ファイル内のランダムバイト位置にシークし、次の完全な 1 行を JSON として読み込む。"""
    offset = rng.randrange(0, file_size)
    fp.seek(offset)
    if offset > 0:
        # 途中行を読み飛ばす
        fp.readline()
    raw = fp.readline()
    if not raw:
        # ファイル末尾に当たった場合は先頭から 1 行読む
        fp.seek(0)
        raw = fp.readline()
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def sample_zenz_items(
    paths: list[Path],
    count: int,
    with_context_ratio: float,
    min_chars: int,
    max_chars: int,
    rng: random.Random,
) -> list[dict]:
    target_with_ctx = int(round(count * with_context_ratio))
    target_no_ctx = count - target_with_ctx

    # ファイルサイズに応じた重み付き選択（複数 JSONL 時）
    sizes = [p.stat().st_size for p in paths]
    files = [open(p, "rb") for p in paths]

    with_ctx_items: list[dict] = []
    no_ctx_items: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()

    max_attempts = max(count * 40, 20_000)
    attempts = 0
    try:
        while (len(with_ctx_items) < target_with_ctx or len(no_ctx_items) < target_no_ctx) and attempts < max_attempts:
            attempts += 1
            idx = rng.choices(range(len(files)), weights=sizes, k=1)[0]
            rec = sample_one_record(files[idx], sizes[idx], rng)
            if not isinstance(rec, dict):
                continue

            inp = rec.get("input")
            out = rec.get("output")
            ctx = rec.get("left_context")
            if not isinstance(inp, str) or not isinstance(out, str):
                continue
            inp = inp.strip()
            out = out.strip()
            ctx_str = ctx.strip() if isinstance(ctx, str) else ""

            if not inp or not out:
                continue
            out_len = len(out)
            if out_len < min_chars or out_len > max_chars:
                continue
            if "\n" in inp or "\n" in out or "\n" in ctx_str:
                continue

            has_ctx = bool(ctx_str)
            if has_ctx and len(with_ctx_items) >= target_with_ctx:
                continue
            if not has_ctx and len(no_ctx_items) >= target_no_ctx:
                continue

            key = (ctx_str, inp)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            item = {
                "index": f"{paths[idx].stem}:{attempts}",
                "context_text": ctx_str,
                "input": inp,
                "expected_output": [out],
            }
            if has_ctx:
                with_ctx_items.append(item)
            else:
                no_ctx_items.append(item)
    finally:
        for fp in files:
            fp.close()

    combined = with_ctx_items + no_ctx_items
    rng.shuffle(combined)
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(
        description="downloads/zenz/*.jsonl からランダムサンプリングして ajimee-bench で評価します。"
    )
    parser.add_argument(
        "--input",
        action="append",
        help="入力 JSONL パス（複数指定可。省略時は downloads/zenz/*.jsonl を自動検出）",
    )
    parser.add_argument("-n", "--count", type=int, default=1000, help="抽出件数（既定: 1000）")
    parser.add_argument(
        "--with-context-ratio",
        type=float,
        default=0.5,
        help="左文脈ありサンプルの割合 0.0〜1.0（既定: 0.5）",
    )
    parser.add_argument("--min-chars", type=int, default=4, help="出力の最小文字数（既定: 4）")
    parser.add_argument("--max-chars", type=int, default=40, help="出力の最大文字数（既定: 40）")
    parser.add_argument("--seed", type=int, default=None, help="乱数シード（省略時は毎回ランダム）")
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="抽出した評価セットを保存する JSON パス（省略時は一時ファイルを使用）",
    )
    parser.add_argument(
        "--ajimee-bench",
        type=Path,
        default=Path("target/release/ajimee-bench.exe") if os.name == "nt" else Path("target/release/ajimee-bench"),
        help="ajimee-bench バイナリのパス",
    )
    parser.add_argument(
        "--bilstm-seg",
        type=Path,
        default=Path("output/bilstm_seg_v2_2l_3src.bin"),
        help="Stage (1) BSEG v2 モデルパス",
    )
    parser.add_argument(
        "--span-dict",
        type=Path,
        default=Path("output/span_dict.db"),
        help="Stage (2) span_dict.db パス",
    )
    parser.add_argument(
        "--reranker-db",
        type=Path,
        default=Path("output/reranker_dict_modeb_3src.db"),
        help="Stage (3) リランカー DB パス（'none' 指定でリランカー無効）",
    )
    parser.add_argument("--beam", type=int, default=0, help="前方ビーム幅（既定: 0, 高精度: 8）")
    parser.add_argument("-j", "--jobs", type=int, default=8, help="並列評価スレッド数（既定: 8）")
    parser.add_argument("--show-errors", type=int, default=10, help="不一致サンプル表示件数（既定: 10）")
    parser.add_argument("--no-context", action="store_true", help="--use-context を渡さずに評価する")
    args = parser.parse_args()

    if not args.ajimee_bench.is_file():
        print(
            f"[ERROR] {args.ajimee_bench} が見つかりません。先に `cargo build --release --bin ajimee-bench` を実行してください。",
            file=sys.stderr,
        )
        return 1

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(0, 2**32)
    rng = random.Random(seed)
    inputs = resolve_inputs(args.input)

    t0 = time.perf_counter()
    items = sample_zenz_items(
        paths=inputs,
        count=args.count,
        with_context_ratio=max(0.0, min(1.0, args.with_context_ratio)),
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        rng=rng,
    )
    elapsed = time.perf_counter() - t0
    with_ctx_n = sum(1 for it in items if it["context_text"])
    no_ctx_n = len(items) - with_ctx_n

    print(
        f"[sample] seed={seed} | {len(items)} 件抽出 (WithCtx={with_ctx_n}, NoCtx={no_ctx_n}) "
        f"in {elapsed:.2f}s from {[p.name for p in inputs]}",
        flush=True,
    )
    if not items:
        print("[ERROR] 条件に一致するサンプルを抽出できませんでした。", file=sys.stderr)
        return 1

    tmp_path: Path | None = None
    try:
        if args.save_json is not None:
            args.save_json.parent.mkdir(parents=True, exist_ok=True)
            bench_json = args.save_json
        else:
            fd, raw_name = tempfile.mkstemp(prefix="zenz_random_", suffix=".json")
            os.close(fd)
            tmp_path = Path(raw_name)
            bench_json = tmp_path

        bench_json.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            str(args.ajimee_bench),
            "-f",
            str(bench_json),
            "--bilstm-seg",
            str(args.bilstm_seg),
            "--span-dict",
            str(args.span_dict),
            "--surface-beam-width",
            str(args.beam),
            "-j",
            str(args.jobs),
            "--show-errors",
            str(args.show_errors),
        ]
        if str(args.reranker_db).lower() != "none":
            cmd.extend(["--reranker-db", str(args.reranker_db)])
        if not args.no_context:
            cmd.append("--use-context")

        completed = subprocess.run(cmd)
        return completed.returncode
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
