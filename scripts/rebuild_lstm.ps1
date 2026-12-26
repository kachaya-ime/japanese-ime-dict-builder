<#
.SYNOPSIS
    `lstm` ブランチ（スパン展開＋PPMI リランキング方式 v15）の一括再構築・ベンチマークスクリプト。
    git clone 直後に環境構築（Rust + `pip install -r scripts/requirements.txt`）および
    コーパス配置（corpus_zenz / corpus_jawiki / corpus_fineweb / counts）を済ませた状態で実行します。

.EXAMPLE
    # 全ステージを再構築して ajimee-bench を実行
    .\scripts\rebuild_lstm.ps1

.EXAMPLE
    # ビルドと Stage (2) 辞書生成のみ実行（モデル学習・共起集計をスキップ）
    .\scripts\rebuild_lstm.ps1 -SkipBseg -SkipReranker -SkipBench
#>
[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$SkipSpanDict,
    [switch]$SkipBseg,
    [switch]$SkipReranker,
    [switch]$SkipBench,
    [int]$FinewebFiles = 20,
    [int]$CoocJobs = 8,
    [int]$Epochs = 4
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = "Stop"

$Root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
Push-Location $Root
try {
    if (-not (Test-Path "work")) {
        New-Item -ItemType Directory -Path "work" | Out-Null
    }
    if (-not (Test-Path "output")) {
        New-Item -ItemType Directory -Path "output" | Out-Null
    }

    # 1. Rust テスト & リリースビルド
    if (-not $SkipBuild) {
        Write-Host "=== [1/5] cargo test & release build ===" -ForegroundColor Cyan
        cargo test
        if ($LASTEXITCODE -ne 0) { throw "cargo test failed" }
        cargo build --release --bin seg-data-builder --bin span-dict-builder --bin cooc-counter --bin reranker-sqlite-builder --bin ajimee-bench
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }
    }

    # 2. Stage (2) span_dict.db 生成
    if (-not $SkipSpanDict) {
        Write-Host "=== [2/5] Build Stage (2) output\span_dict.db ===" -ForegroundColor Cyan
        .\target\release\span-dict-builder.exe --output output\span_dict.db
        if ($LASTEXITCODE -ne 0) { throw "span-dict-builder failed" }
    }

    $fwFiles = @()
    if (Test-Path "corpus_fineweb") {
        $fwFiles = @(Get-ChildItem "corpus_fineweb\train-*.txt" | Sort-Object Name | Select-Object -First $FinewebFiles -ExpandProperty FullName)
    }

    # 3. Stage (1) クリーン 3 ソース教師データ生成 & 2 層 BSEG v2 学習
    if (-not $SkipBseg) {
        Write-Host "=== [3/5] Generate 3-source dataset & train 2-layer BSEG v2 ===" -ForegroundColor Cyan
        .\target\release\seg-data-builder.exe corpus_zenz corpus_jawiki --max-sentences 300000 --output work\bilstm_seg_train_300k.tsv
        if ($LASTEXITCODE -ne 0) { throw "seg-data-builder (zenz+jawiki) failed" }

        if ($fwFiles.Count -gt 0) {
            .\target\release\seg-data-builder.exe $fwFiles --max-sentences 150000 --output work\bilstm_seg_train_fineweb_150k.tsv
            if ($LASTEXITCODE -ne 0) { throw "seg-data-builder (fineweb) failed" }
            cmd /c copy /b work\bilstm_seg_train_300k.tsv+work\bilstm_seg_train_fineweb_150k.tsv work\bilstm_seg_train_3src.tsv | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "dataset merge failed" }
            $trainTsv = "work/bilstm_seg_train_3src.tsv"
        } else {
            Write-Warning "corpus_fineweb が見つからないため zenz+jawiki のみで学習します。"
            $trainTsv = "work/bilstm_seg_train_300k.tsv"
        }

        python scripts/train_bilstm_seg.py `
            --input $trainTsv `
            --embed-dim 32 --hidden-dim 96 --num-layers 2 --num-roles 27 `
            --dropout 0.15 --mid-sentence-aug 0.25 --batch-size 256 --epochs $Epochs `
            --output output/bilstm_seg_v2_2l_3src.bin
        if ($LASTEXITCODE -ne 0) { throw "train_bilstm_seg.py failed" }
    }

    # 4. Stage (3) Mode B + 接辞 + 固有名詞ハイブリッド版リランカー DB 生成
    if (-not $SkipReranker) {
        Write-Host "=== [4/5] Build Stage (3) Mode B hybrid reranker DB ===" -ForegroundColor Cyan
        .\target\release\cooc-counter.exe corpus_zenz corpus_jawiki `
            --span-dict output\span_dict.db --mode b --include-affixes --hybrid-proper `
            --config config\sudachi_no_yomigana.json --window 2 --min-count 5 --max-entries 2000000 -j $CoocJobs `
            -o work\modeb_cooc.tsv --case-output work\modeb_case.tsv --bigram-output work\modeb_bigram.tsv --no-progress
        if ($LASTEXITCODE -ne 0) { throw "cooc-counter (zenz+jawiki) failed" }

        $coocArgs = @("-i", "work\modeb_cooc.tsv")
        $caseArgs = @("--case-frames", "work\modeb_case.tsv")
        $bgArgs   = @("--bigrams", "work\modeb_bigram.tsv")

        if ($fwFiles.Count -gt 0) {
            .\target\release\cooc-counter.exe $fwFiles `
                --span-dict output\span_dict.db --mode b --include-affixes --hybrid-proper `
                --config config\sudachi_no_yomigana.json --window 2 --min-count 5 --max-entries 2000000 -j $CoocJobs `
                -o work\modeb_fineweb_cooc.tsv --case-output work\modeb_fineweb_case.tsv --bigram-output work\modeb_fineweb_bigram.tsv --no-progress
            if ($LASTEXITCODE -ne 0) { throw "cooc-counter (fineweb) failed" }

            $coocArgs += @("-i", "work\modeb_fineweb_cooc.tsv")
            $caseArgs += @("--case-frames", "work\modeb_fineweb_case.tsv")
            $bgArgs   += @("--bigrams", "work\modeb_fineweb_bigram.tsv")
        }

        $builderArgs = @() + $coocArgs + $caseArgs + @(
            "--case-scoring", "kn", "--case-per-word-top-ratio", "0.5"
        ) + $bgArgs + @(
            "--bigram-scoring", "kn", "--bigram-per-word-top-k", "80",
            "--per-word-top-k", "200",
            "--role-trans-tsv", "work\bilstm_seg_train_3src.tsv",
            "--no-gzip", "--no-sha256",
            "-o", "output\reranker_dict_modeb_3src.db"
        )
        .\target\release\reranker-sqlite-builder.exe @builderArgs
        if ($LASTEXITCODE -ne 0) { throw "reranker-sqlite-builder failed" }
    }

    # 5. ajimee-bench 評価（-j 1 実測）
    if (-not $SkipBench) {
        Write-Host "=== [5/5] Evaluate on ajimee-bench (-j 1) ===" -ForegroundColor Cyan
        Write-Host "--- beam=0 (fast: ~21ms) ---"
        .\target\release\ajimee-bench.exe `
            --bilstm-seg output\bilstm_seg_v2_2l_3src.bin `
            --span-dict output\span_dict.db `
            --reranker-db output\reranker_dict_modeb_3src.db `
            --use-context --span-role-weight 100 --surface-beam-width 0 --bigram-weight 1 -j 1
        Write-Host "--- beam=8 (high accuracy: ~31ms) ---"
        .\target\release\ajimee-bench.exe `
            --bilstm-seg output\bilstm_seg_v2_2l_3src.bin `
            --span-dict output\span_dict.db `
            --reranker-db output\reranker_dict_modeb_3src.db `
            --use-context --span-role-weight 100 --surface-beam-width 8 --bigram-weight 1 -j 1
    }
}
finally {
    Pop-Location
}
