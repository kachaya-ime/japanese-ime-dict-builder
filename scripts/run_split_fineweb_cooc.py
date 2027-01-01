import argparse
import glob
import math
import os
import subprocess
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FineWeb などの大規模コーパスを分割して cooc-counter.exe で集計するスクリプト"
    )
    parser.add_argument(
        "--input-glob",
        default="corpus_fineweb/train-*.txt",
        help="入力テキストの glob パターン (default: corpus_fineweb/train-*.txt)",
    )
    parser.add_argument(
        "--exe",
        default="target/release/cooc-counter.exe",
        help="cooc-counter 実行ファイルのパス",
    )
    parser.add_argument(
        "--span-dict",
        default="artifacts/span_dict.db",
        help="span_dict.db のパス",
    )
    parser.add_argument(
        "--config",
        default="config/sudachi_no_yomigana.json",
        help="Sudachi 設定 JSON のパス",
    )
    parser.add_argument(
        "--out-dir",
        default="work",
        help="中間 TSV の出力ディレクトリ (default: work)",
    )
    parser.add_argument(
        "--prefix",
        default="fineweb_w4",
        help="出力ファイル名の接頭辞 (default: fineweb_w4)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=120,
        help="処理する最大ファイル数 (0 で全件, default: 120)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=30,
        help="1 パートあたりのファイル数 (default: 30)",
    )
    parser.add_argument("--window", type=int, default=4, help="共起ウィンドウ幅 (default: 4)")
    parser.add_argument("--min-count", type=int, default=5, help="最小出現回数 (default: 5)")
    parser.add_argument(
        "--max-entries",
        type=int,
        default=2000000,
        help="1 パートあたりの最大エントリ数 (default: 2000000)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=8,
        help="並列スレッド数 (default: 8)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="cooc / case / bigram の出力 TSV がすべて存在するパートをスキップ（再開用）",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="いずれかのパートが非 0 で終了したら即座に停止する",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="実行コマンドだけ表示して実際には実行しない",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    exe_path = os.path.abspath(args.exe)
    span_dict_path = os.path.abspath(args.span_dict)
    config_path = os.path.abspath(args.config)
    out_dir = os.path.abspath(args.out_dir)

    all_files = sorted(glob.glob(args.input_glob))
    if args.max_files > 0:
        all_files = all_files[: args.max_files]

    if not all_files:
        print(f"[ERROR] 入力ファイルが見つかりません: {args.input_glob}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    total_parts = math.ceil(len(all_files) / args.chunk_size)
    total_start = time.time()
    failed_parts = []

    for part_index, i in enumerate(range(0, len(all_files), args.chunk_size), start=1):
        chunk_files = [os.path.abspath(f) for f in all_files[i : i + args.chunk_size]]
        cooc_out = os.path.join(out_dir, f"{args.prefix}_part{part_index}_cooc.tsv")
        case_out = os.path.join(out_dir, f"{args.prefix}_part{part_index}_case.tsv")
        bigram_out = os.path.join(out_dir, f"{args.prefix}_part{part_index}_bigram.tsv")

        if args.skip_existing and all(os.path.exists(p) for p in (cooc_out, case_out, bigram_out)):
            print(f"[SKIP] Part {part_index} / {total_parts} : 出力ファイルが既に存在します")
            sys.stdout.flush()
            continue

        print("========================================================================")
        print(f"開始 Part {part_index} / {total_parts} : {len(chunk_files)} ファイル")
        print("========================================================================")
        sys.stdout.flush()

        cmd = [
            exe_path,
            *chunk_files,
            "--span-dict", span_dict_path,
            "--mode", "b",
            "--include-affixes",
            "--hybrid-proper",
            "--config", config_path,
            "--window", str(args.window),
            "--min-count", str(args.min_count),
            "--max-entries", str(args.max_entries),
            "-j", str(args.jobs),
            "-o", cooc_out,
            "--case-output", case_out,
            "--bigram-output", bigram_out,
            "--no-progress",
        ]

        if args.dry_run:
            print("[DRY-RUN]", " ".join(cmd))
            continue

        t0 = time.time()
        ret = subprocess.run(cmd)
        t1 = time.time()
        print(f"完了 Part {part_index} / {total_parts} in {(t1 - t0) / 60.0:.2f} 分 (exit code: {ret.returncode})")
        sys.stdout.flush()

        if ret.returncode != 0:
            failed_parts.append((part_index, ret.returncode))
            if args.fail_fast:
                print(f"[ERROR] Part {part_index} が失敗したため停止します。", file=sys.stderr)
                sys.exit(ret.returncode)

    total_min = (time.time() - total_start) / 60.0
    print("========================================================================")
    if failed_parts:
        print(f"完了（失敗パートあり: {failed_parts}） / 合計 {total_min:.2f} 分")
        sys.exit(1)
    print(f"全 {total_parts} パートの分割集計が完了しました！ (合計 {total_min:.2f} 分)")
    print("========================================================================")


if __name__ == "__main__":
    main()

