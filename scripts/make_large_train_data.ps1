# 現代語・口語・Web対話・百科事典の最適なサンプリング比率による 110万文 32クラス教師データ生成
# 比率構成:
# 1. zenz (現代口語・日常対話) : ~400,000 文 (全量抽出)
# 2. fineweb (Webブログ・SNS・日常文章) : ~500,000 文
# 3. jawiki (百科事典・固有名詞・知識文) : ~200,000 文

$ErrorActionPreference = "Stop"

Write-Host "=== 1. cargo build (seg-data-builder) ==="
cargo build --release --bin seg-data-builder
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$bin = "target\release\seg-data-builder.exe"

# Output target files
$tsvZenz = "work/bilstm_seg_train_zenz.tsv"
$tsvFineweb = "work/bilstm_seg_train_fineweb.tsv"
$tsvJawiki = "work/bilstm_seg_train_jawiki.tsv"
$tsvMerged = "work/bilstm_seg_train_1200k.tsv"

New-Item -ItemType Directory -Force -Path "work" | Out-Null

# 1. zenz 抽出 (現代口語・対話表現)
Write-Host "=== 2. zenz 抽出 (現代口語・日常対話: 40万文) ==="
if (-not (Test-Path $tsvZenz)) {
    & $bin corpus_zenz -o $tsvZenz --max-sentences 400000 --min-chars 4 --max-chars 128
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 2. fineweb 抽出 (Webブログ・SNS・日常Web文)
Write-Host "=== 3. fineweb 抽出 (Web口語・一般テキスト: 50万文) ==="
if (-not (Test-Path $tsvFineweb)) {
    & $bin corpus_fineweb -o $tsvFineweb --max-sentences 500000 --min-chars 4 --max-chars 128
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 3. jawiki 抽出 (固有名詞・知識文)
Write-Host "=== 4. jawiki 抽出 (百科事典・固有名詞: 20万文) ==="
if (-not (Test-Path $tsvJawiki)) {
    & $bin corpus_jawiki -o $tsvJawiki --max-sentences 200000 --min-chars 4 --max-chars 128
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 4. UTF-8 でマージ & 保存
Write-Host "=== 5. 口語・現代語・固有名詞 最適比率 TSV のマージ生成 (UTF-8) ==="
Get-Content $tsvZenz, $tsvFineweb, $tsvJawiki -Encoding utf8 | Set-Content $tsvMerged -Encoding utf8

Write-Host "110万文規模の現代口語・Web文・固有名詞最適比率 TSV の生成が完了しました！ ($tsvMerged)"
