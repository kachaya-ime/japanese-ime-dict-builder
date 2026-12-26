# プロジェクト方針（`lstm` ブランチ）

## 目的
Sudachi 辞書をベースにした **IME（かな漢字変換）用辞書・モデル** を構築するため、HMM / Viterbi および品詞 ID 集約を廃した **3 段階「スパン展開 ＋ PPMI リランキング方式（Seg-Expand-Rerank / かな分割 ＋ 表記ゆれ展開型変換）」** を実装・検証する。

## エンジン設計ポリシー
- **平仮名優先（「漢字やカタカナにしなくてもよいもの・平仮名が望ましいものは平仮名のままにする」）**:
  - 「いかに多くの平仮名を漢字にできるか」ではなく、読みやすさと自然な現代日本語表記を優先する。
  - 助詞・助動詞・補助動詞（`てくる`/`ていく`/`てみる`/`ておく`/`てくれる`/`てしまう` 等）・形式名詞（`こと`/`もの`/`ため`/`よう`/`ところ`）・機能語表現（`において`/`について`/`という`/`かもしれない`/`なくちゃ` 等）・接頭辞（`ご`/`お`）など、平仮名が望ましい語は平仮名のまま維持する（`ATTR_PREFER_KANA` 保護・文脈優先ボーナス・カタカナのみ助詞の除外）。
  - 過剰な当て字漢字化や不自然なカタカナ化を避け、漢字・カタカナ変換は意味弁別や慣用上必要な箇所に絞る。
- **読み間違い（誤読・非標準読み）に対しては一切候補を出さない**:
  - `じゅうふく→重複`、`はっそく→発足`、`そうきゅう→早急`、`だいがえ→代替`、`てんぷ→貼付`、`ひっしゅ→必須`、`ぶんぴ→分泌`、`てっかく→的確`、`いそん→依存`、`そうさつ→相殺`、`もんじょ→文書` のような読み間違い・非標準読みに対する変換候補は、エイリアス補完の対象にしないだけでなく、`span-dict-builder` の `MISREADING_BLOCKLIST` で辞書 DB（`output/span_dict.db`）からも完全に除外する。
  - `MISREADING_BLOCKLIST` の選定根拠・出典：外部リストや著作物を転載せず、Sudachi 辞書（`sudachidict_full`）内に実在する複数読みエントリを一般的な標準読み（国語辞典・文化庁「国語に関する世論調査」等で本来読みと区別される語）と独自に照合して選定（複合語後半の連濁や専門分野の標準読みは対象外）。
- **HMM / Viterbi および 327 品詞集約の廃止**:
  - 品詞間の連接コスト行列（`conn_costs`）や HMM 生起コスト、327 品詞への集約パイプライン（`pos-id-builder` 等）は使用しない。
  - Stage (1)〜(3) を貫通するロール表現は **1 バイト `RoleFlag`（下位 6 bit: `BaseRole` 27 クラス・最大 64 枠 ＋ 上位 2 bit: `ATTR_PREFER_KANA` / `ATTR_USER_LEARNED`）＋ `role_mask: u64`** のみで賄う。
- **Sudachi 辞書にない候補を短い語のつなぎ合わせで勝手に作り出さない／原辞書にない新規エントリーを追加しない**:
  - Stage (1) のスパン分割時に `span_dict.db`（Sudachi 辞書登録語ベース）に存在する読みのみを許容し、過分割・不自然な細切れ連結を抑止する。
  - `span-dict-builder` 側での補正（`PREFER_KANA_ADVERB_READINGS`・和語日付優先度補正等）は **元の Sudachi 辞書（`system.dic`）に既存登録されているエントリーの優先度調整・誤読除外のみ** に限定し、原辞書に存在しない新規エントリーは追加しない。
  - 教師データ生成（`seg-data-builder`）でも Sudachi 未知語（`m.is_oov()`）を含む文は丸ごと除外する。
- **Android 側は Pure Kotlin 必須**:
  - JNI・ONNX Runtime・TFLite 等のネイティブライブラリを使わず、Python (PyTorch) で学習・INT8 per-row 量子化した独自バイナリ（`BSEG` v2）を Rust（検証）と Pure Kotlin（[kotlin/BilstmSegmenter.kt](kotlin/BilstmSegmenter.kt)）で共有する。
- **ユーザー学習の即時反映**:
  - ニューラルモデル本体の重みは固定とし、Stage (3) の軽量レイヤー（`ATTR_USER_LEARNED`・`priority > 10_000` の確定履歴／ユーザー辞書）で即時反映する。

## 3 段階アーキテクチャの前提
1. **Stage (1) かな分割（Char-BiLSTM `BSEG` v2 INT8）**:
   - 文字単位 2 層 BiLSTM（`embed=32`, `hidden=96`, 約 340 KB INT8）が各文字の **BMES 境界確率（4 クラス）** と **`BaseRole` 確率（27 クラス）** を同時出力する。
   - 辞書読みユニグラム対数確率（`span_readings`）＋ スパン数ペナルティを組み合わせて N-best スパン分割を生成する（Mode B 統一）。
2. **Stage (2) 表記ゆれグループ展開（`output/span_dict.db`, `SPAN_SCHEMA_VERSION = 5`）**:
   - 読み単位で全品詞の表記候補を束ね、上限 **`MAX_SPAN_PRIORITY = 10_000`** からの対数頻度比（`scale = 150.0`）を `priority` として付与する。
   - 推論時は `BSEG` v2 のスパン `BaseRole` 対数確率（`role_mask` 上の最大値 × `role_weight`）を加算して機能語／内容語・固有名詞を文脈に応じて切り分ける。
   - 動的複合数詞（`numeral.rs`）・Rewriter（`rewriter.rs`）・活用語 `base_form`（Sudachi `system.dic` 由来）を統合する。
3. **Stage (3) リランキング（`PpmiReranker` ＋ Mode B ハイブリッド DB）**:
   - Stage (1) と同じ **Mode B 粒度**・**接辞（接頭辞／接尾辞）込み**・**固有名詞ハイブリッド（表層優先＋未ヒット時クラス代表フォールバック、数詞は `<数詞>` 維持）** で集計した SQLite DB（`reranker_dict_modeb_3src.db`, 58.1 MB, 3,971,748 ペア）を使用。
   - 候補単位 `RoleFlag` 参照、`ATTR_PREFER_KANA` 保護（`+250`）、動的サイズ `BaseRole` 遷移 PMI テーブル（`meta.role_trans_pmi`, 27×27, `role_trans_weight=40`）、長距離トピック共起（末尾 128 文字 / 最大 16 語, `left_topic_weight=75`）、スパン上限 20 候補・優先度ギャップ枝刈り（`1600`）、常駐 `vocab_cache` / `score_cache`、および前方ビーム探索（`--surface-beam-width`）に対応。

## ツール構成（現役バイナリ）
- `jawiki-text-extractor`: `.json` / `.jsonl` / `.json.bz2` / `.json.gz` から初出年ごとに本文テキストを抽出する。
- `parquet-text-extractor`: `.parquet` ファイルから指定カラムのテキストを抽出する。
- `zenz-text-extractor`: zenz コーパスから文テキストを抽出する。
- `corpus-oov-filter`: 未知語（OOV/特殊語）を含まないテキストのみを抽出する。
- `corpus-counter`: コーパスを Sudachi で形態素解析し、生カウント TSV（`counts/*_readings.tsv`）を出力する。
- `seg-data-builder`: コーパスを Sudachi **Mode B** で解析し、`ひらがな列\tBMES\t6bit_role_code` TSV を生成する（OOV 除外・`補助記号/記号/空白` の `"キゴウ"` 漏れ防止・連続アラビア数字の自然な漢数詞読み変換対応）。
- `span-dict-builder`: `counts/*_readings.tsv` と Sudachi `system.dic` から品詞集約を経由せず直接 `output/span_dict.db`（Schema v5）を生成する。
- `cooc-counter`: `span_dict.db`（`--span-dict`）を対象語彙として、コーパスから無向共起・格フレーム・バイグラム（＋任意トライグラム）を 1 パス集計する（`--mode b --include-affixes --hybrid-proper` 対応）。
- `reranker-sqlite-builder`: 共起・格フレーム・バイグラム TSV（複数ファイル合算可）から PPMI / Interpolated Kneser-Ney リランカー用 SQLite DB を生成する。
- `skk-dict-builder`: `output/span_dict.db` から SKK 形式のテキスト辞書（`SKK-JISYO.sudachi.utf8`）および SQLite DB（`output/skk_dict.db`）を生成する。
- `ajimee-bench`: `downloads/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json`（200 文、文脈あり/なし各 100 文）に対する Acc@1 / Acc@5 / Acc@10 / CandOracle@10 / Avg MinCER / 推論時間を計測する。
- `span-dict-dump` / `sudachi-dict-dump`: DB ダンプ用ユーティリティ。
- `scripts/train_bilstm_seg.py`: `BSEG` v2（BMES + 27 クラス `BaseRole`）を学習し INT8 バイナリを出力する。
- `scripts/rebuild_lstm.ps1`: `git clone` 後から v15 構成を一括再構築・評価する PowerShell スクリプト。

## 解析・集計・検証の前提
- **Sudachi 設定**: `config\sudachi_no_yomigana.json` を使用する。
- **辞書語句の基準**: Sudachi 辞書登録語句をベースとし、未知語（OOV）は除外する（`--skip-oov`）。
- **ビルド・検証**: コード変更時は `cargo test` と `cargo build --release` で検証する。
- **ディレクトリ責務**:
  - `work/` に中間 TSV（教師データ・共起/格フレーム/バイグラム・ダンプ）を配置する。
  - `output/` に最終モデル・SQLite DB（`bilstm_seg_v2_2l_3src.bin`, `span_dict.db`, `reranker_dict_modeb_3src.db`, `skk_dict.db` 等）を配置する。

## エンジン改善・デグレード検証サイクル
1. 未使用シードで `python scripts/bench_zenz_random.py --count 1000 --seed <DEV_SEED> --save-json work/zenz_dev_1000_s<DEV_SEED>.json --beam 4 -j 8 --show-errors 80` を実行し、誤変換を分析する。
2. 汎用的に直せる不具合のみ修正する。文脈非依存の補正は `span-dict-builder` 側へ焼き込み、推論ロジック修正は Rust と Pure Kotlin（`kotlin/*.kt`）で 1:1 同期する。
3. `cargo test`・`cargo build --release`（必要に応じ `output/span_dict.db` 再生成）後、`AJIMEE-Bench` / `eval/benchmark.tsv` / `numeral_counter_probe.tsv` / 今回 dev / 基準 dev (`s42`) / 新規未使用シード held-out（1,000 文）でデグレードなしを確認する。

## 現在の到達精度（3 コーパス `zenz+jawiki+fineweb`・27 クラス化＋遷移テーブル＋長距離トピック共起・Cycle 32 完了時点）
- **`ajimee-bench`（`--use-context` / `beam=4` / `--role-trans-weight 40` / `--left-topic-weight 75`）**:
  - `AJIMEE-Bench` (200 文): **Acc@1 58.50% (117/200)**（NoCtx 61.00% / WithCtx 56.00%）/ **CandOracle@10 98.00% (196/200)** / **Avg MinCER 0.0548**（Titan 2 実機 Pure Kotlin v15 実測: 58.00% / Micro CER 4.92% / 平均 **18.57 ms**, 起動 40.1 ms）
  - `eval/benchmark.tsv` (100 文): **Acc@1 88.00% (88/100)** / **Acc@5 95.00%** / **Acc@10 95.00%** / **CandOracle@10 100.00%** / **Avg MinCER 0.0200**
  - `zenz_dev_1000_s42.json` (1,000 文): **Acc@1 54.00% (540/1000)**（初期 48.00% から +6.00pt, WithCtx **60.80%**）/ **Acc@5 65.00%** / **Acc@10 67.10%** / **CandOracle@10 90.70%** / **Avg MinCER 0.1043**
  - 新規 held-out 累計（Cycle 13〜32 / `s2014`〜`s2033`, 計 20,000 文）: 平均 **Acc@1 51.51%**（最大 54.30%）
- **モデル・DB サイズ**: `BSEG` v2 **339.8 KB** / `span_dict.db` **77.7 MB**（629,669 読み / 1,164,852 候補）/ 3 ソースリランカー DB **58.1 MB**（456,663 語 / 3,971,748 ペア）
- **使用済みシード**: dev `s42`, `s1001`〜`s1032` / held-out `s2001`〜`s2033`
