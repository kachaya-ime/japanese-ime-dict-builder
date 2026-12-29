import os
import sys
import glob
import time
import subprocess

def main():
    exe_path = os.path.abspath("target/release/cooc-counter.exe")
    all_files = sorted(glob.glob("corpus_fineweb/train-*.txt"))[:120]
    chunk_size = 30
    part_index = 1

    for i in range(0, len(all_files), chunk_size):
        chunk_files = [os.path.abspath(f) for f in all_files[i : i + chunk_size]]
        cooc_out = os.path.abspath(f"work/fineweb_w4_part{part_index}_cooc.tsv")
        case_out = os.path.abspath(f"work/fineweb_w4_part{part_index}_case.tsv")
        bigram_out = os.path.abspath(f"work/fineweb_w4_part{part_index}_bigram.tsv")

        print(f"========================================================================")
        print(f"開始 Part {part_index} / 4 : {len(chunk_files)} ファイル")
        print(f"========================================================================")
        sys.stdout.flush()

        t0 = time.time()
        cmd = [
            exe_path,
            *chunk_files,
            "--span-dict", os.path.abspath("output/span_dict.db"),
            "--mode", "b",
            "--include-affixes",
            "--hybrid-proper",
            "--config", os.path.abspath("config/sudachi_no_yomigana.json"),
            "--window", "4",
            "--min-count", "5",
            "--max-entries", "2000000",
            "-j", "8",
            "-o", cooc_out,
            "--case-output", case_out,
            "--bigram-output", bigram_out,
            "--no-progress",
        ]
        ret = subprocess.run(cmd)
        t1 = time.time()
        print(f"完了 Part {part_index} in {(t1 - t0) / 60.0:.2f} 分 (exit code: {ret.returncode})")
        sys.stdout.flush()
        part_index += 1

    print("========================================================================")
    print("全 4 パートの FineWeb 分割集計が完了しました！")
    print("========================================================================")

if __name__ == "__main__":
    main()
