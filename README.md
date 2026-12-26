# japanese-ime-dict-builder

Sudachi システム辞書（`system.dic`）と日本語コーパス（`zenz` / Wikipedia / FineWeb-2-Edu-Japanese）から、**3 段階「スパン展開 ＋ PPMI リランキング方式（Seg-Expand-Rerank）」** の日本語 IME 辞書・軽量ニューラル分割モデル・SKK 辞書を構築・検証するツール群です。

Android 側は **Pure Kotlin（JNI / ONNX Runtime / TFLite 不使用）** で同一の INT8 量子化バイナリ・SQLite DB を実行できる設計になっています。

### 変換ポリシー
一般的な IME のように「いかに多くの平仮名を漢字にできるか」を目指すのではなく、**「漢字やカタカナにしなくてもよいもの・平仮名が望ましいものは平仮名のままにする」** ことを基本方針としています。

- 助詞・助動詞・補助動詞・形式名詞（`こと`/`もの`/`ため`/`よう`）・機能語表現（`において`/`について`/`という`/`かもしれない` 等）・敬語接頭辞（`ご`/`お`）など、平仮名が自然な語は `ATTR_PREFER_KANA` 等で平仮名のまま保護します。
- カタカナのみの助詞・助動詞ノイズを辞書構築段階で除外し、過剰な当て字漢字化・カタカナ化を抑止します。
- **読み間違い（誤読・非標準読み）に対しては一切候補を出しません**（例: `じゅうふく→重複`、`はっそく→発足`、`そうきゅう→早急`、`だいがえ→代替`、`てんぷ→貼付`、`ひっしゅ→必須`、`ぶんぴ→分泌`、`てっかく→的確`、`いそん→依存`、`そうさつ→相殺`、`もんじょ→文書` 等）。
  - `span-dict-builder` の `MISREADING_BLOCKLIST` は、外部データセットや著作物の転載を行わず、Sudachi 辞書（`sudachidict_full`）内に実在する複数読みエントリを一般的な標準読み（国語辞典・文化庁「国語に関する世論調査」等で本来読みと区別される語）と独自に照合して選定したものです（複合語後半の連濁や専門分野の標準読みは除外対象外）。

---

## アーキテクチャ概要（3 段階パイプライン）

```text
[ひらがな入力 (例: くるまをみる / にせんにじゅうにねん)]
        │
        ▼
Stage (1) かな分割（2 層 Char-BiLSTM `BSEG` v2 INT8, 約 340 KB）
          ・BMES 境界確率（4 クラス）＋ BaseRole 確率（27 クラス）を同時予測
          ・辞書読みユニグラム確率＋スパン数ペナルティで N-best スパン列を生成（Mode B 統一）
        │
        ▼
Stage (2) 表記ゆれグループ展開（`span_dict.db`, Schema v5）
          ・読み単位に束ねた表記候補群を 1 バイト `RoleFlag` + `u64 role_mask` で評価
          ・動的複合数詞（`numeral.rs`）・Rewriter（`rewriter.rs`）・活用語 `base_form` を統合
        │
        ▼
Stage (3) 文脈リランキング（Mode B ＋ 接辞 ＋ 固有名詞ハイブリッド PPMI/KN DB, 約 58.1 MB）
          ・候補単位 `RoleFlag` 参照・`ATTR_PREFER_KANA` 保護・27×27 `BaseRole` 遷移 PMI
          ・近距離共起／格フレーム／2-gram ＋ 長距離トピック共起・前方ビーム探索
          ・ユーザー確定履歴（`ATTR_USER_LEARNED` / `priority > 10_000`）で即時学習に対応
```

### エンジン方式の特徴
- **3 段階パイプライン構成**: かな分割（Stage 1）→ 表記ゆれ展開（Stage 2）→ 文脈リランキング（Stage 3）の 3 段階に分離して処理します。
- **1 バイト `RoleFlag` ＋ `u64 role_mask` による軽量ロール表現**: 下位 6 bit に基本ロール（現在 27 クラス・最大 64 枠まで無変更拡張可）、上位 2 bit に補助属性（`ATTR_PREFER_KANA` / `ATTR_USER_LEARNED`）を格納し、多品詞候補は 64-bit ビットマスクで表現します。
- **超軽量 Char-BiLSTM による同時予測（Stage 1）**: 文字単位 2 層 BiLSTM（`embed=32`, `hidden=96`, INT8 量子化 **339.8 KB**）が 1 パスで BMES 分割境界と 27 クラス `BaseRole` 分布を同時出力し、Sudachi 辞書登録読みのみを許容することで未知語・不自然な細切れ分割を抑止します。
- **読み単位の表記展開と動的数詞・助数詞合成（Stage 2）**: 読みごとに全品詞の表記を束ねた `span_dict.db`（Schema v5）を展開し、`BSEG` v2 の `BaseRole` 確率・動的複合数詞（`さんびゃく` → `300`）・促音/連濁助数詞（`ごじゅういっぷん` → `51分`）・和語日付（`11月ここのか` → `11月9日`）を統合します。
- **多層文脈リランキング ＋ 前方ビーム探索（Stage 3）**: Mode B 粒度・接辞込み・固有名詞ハイブリッド（表層優先＋クラス代表フォールバック）の PPMI / Kneser-Ney DB（58.1 MB, 397 万ペア）に対し、以下を組み合わせて前方ビーム探索（既定 `beam=4`）で最適化します：
  - 近距離ウィンドウ共起（内容語 4 語）・有向格フレーム（`arg:助詞 → 述語`）・有向隣接バイグラム
  - **長距離トピック共起**（カーソル左側の末尾 128 文字 / 最大 16 内容語から Sudachi 不使用で軽量抽出、`left_topic_weight=75`）
  - **動的サイズ `BaseRole` 遷移 PMI テーブル**（`meta.role_trans_pmi`, 27×27・約 3.2 KB, `role_trans_weight=40`）による文法接続制約
- **Pure Kotlin・JNI / 外部推論ランタイム不使用**: Rust（構築・検証）と Pure Kotlin（Android 実機推論）で同一アルゴリズム・同一バイナリ／SQLite DB を共有し、スマートフォン実機（Unihertz Titan 2）上で起動 **約 40 ms**・1 文変換 **平均 18.6 ms** で動作します。
- **ニューラル重み固定＋軽量レイヤーでの即時ユーザー学習**: BiLSTM の重みは固定のまま、確定履歴・ユーザー辞書に `ATTR_USER_LEARNED` と `priority > 10_000` を付与することで即時反映・保護します。

---

## ディレクトリ構成

| ディレクトリ | 役割 | 主なファイル |
| --- | --- | --- |
| `src/` | Rust ライブラリ・CLI バイナリ群 | `bilstm_seg.rs`, `span_dict.rs`, `ppmi.rs`, `sqlite_dict.rs`, `skk.rs`, `numeral.rs`, `rewriter.rs` |
| `kotlin/` | Android 用 Pure Kotlin 推論クラス | `BilstmSegmenter.kt`, `SpanExpandEngine.kt`, `PpmiReranker.kt`, `AndroidImeSupport.kt` 等 |
| `scripts/` | Python 学習スクリプト・一括再構築スクリプト | `train_bilstm_seg.py`, `requirements.txt`, `rebuild_lstm.ps1` |
| `config/` | Sudachi・スタイルルール設定（Git 管理） | `sudachi_no_yomigana.json`, `decoder_style_rules.json`, `dict_style_rules.json`, `engine_config.json`, `prefer_hiragana.tsv` |
| `docs/` | 設計・引き継ぎドキュメント | `lstm_handoff.md`, `skk_dict.md`, `android_kotlin_handoff.md` |
| `eval/` | 変換精度評価用データ（Git 管理） | `benchmark.tsv`（100 文・左文脈あり/なし） |
| `corpus_*/` | 抽出済みコーパステキスト（Git 管理外） | `corpus_zenz/`, `corpus_jawiki/`, `corpus_fineweb/` |
| `counts/` | `corpus-counter` の生カウント TSV（Git 管理外・再利用可能） | `*_readings.tsv` |
| `work/` | Stage (1)〜(3) の中間データ・ダンプ TSV（Git 管理外） | `bilstm_seg_train_3src.tsv`, `modeb_*.tsv` |
| `output/` | 最終モデル・SQLite DB（Git 管理外） | `bilstm_seg_v2_2l_3src.bin`, `span_dict.db`, `reranker_dict_modeb_3src.db`, `skk_dict.db` |

---

## クイックスタート（`git clone` 直後から再開）

### 1. 環境セットアップ
```powershell
git clone <REPO_URL>
cd japanese-ime-dict-builder

# Python 依存関係（PyTorch / NumPy / tqdm / sudachidict-full）
pip install -r scripts/requirements.txt
```

### 2. コーパス配置（Git 管理外）
以下を配置してください：
- `corpus_zenz/`, `corpus_jawiki/`, `corpus_fineweb/`（抽出済みテキスト）
- `counts/*_readings.tsv`（`corpus-counter` の集計結果）
- `downloads/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json`（ベンチマーク評価用）

### 3. 一括ビルド・学習・評価（ワンコマンド）
```powershell
.\scripts\rebuild_lstm.ps1
```
※ 特定のステージを飛ばす場合は `-SkipBuild`, `-SkipSpanDict`, `-SkipBseg`, `-SkipReranker`, `-SkipBench` を指定できます。

---

## 主な CLI ツール一覧

| ツール | 役割 |
| --- | --- |
| `jawiki-text-extractor` / `parquet-text-extractor` / `zenz-text-extractor` | Wikipedia / Parquet (FineWeb-2-Edu) / zenz から本文テキストを抽出 |
| `corpus-oov-filter` | Sudachi 未知語（OOV）を含まない文・行を抽出 |
| `corpus-counter` | コーパスを Sudachi 解析し、生カウント TSV（`counts/*_readings.tsv`）を集計 |
| `span-dict-builder` | `counts/*_readings.tsv` と `system.dic` から Stage (2) 辞書 `output/span_dict.db` を直接生成（約 7.5 秒） |
| `seg-data-builder` | コーパスを Sudachi Mode B で解析し、`BSEG` v2 用教師データ TSV を生成（OOV 除外・記号 `"キゴウ"` 漏れ防止・アラビア数字の自然な漢数詞読み変換対応） |
| `cooc-counter` | `span_dict.db`（`--span-dict`）を対象語彙として、Mode B ＋ 接辞 ＋ 固有名詞ハイブリッドの共起・格フレーム・バイグラムを集計 |
| `reranker-sqlite-builder` | 共起・格フレーム・バイグラム TSV（複数コーパス合算可）から PPMI / Kneser-Ney リランカー DB を生成 |
| `skk-dict-builder` | `output/span_dict.db` から SKK 形式テキスト辞書（`SKK-JISYO.sudachi.utf8`）および SQLite DB（`output/skk_dict.db`）を直接生成 |
| `ajimee-bench` | AJIMEE-Bench（JSON）や `eval/benchmark.tsv`（TSV）に対する Acc@1 / Acc@5 / Acc@10 / CandOracle@10 / Avg MinCER / レイテンシを計測 |

---

## SKK 辞書の生成

`span_dict.db` から直接 SKK 辞書（テキスト ＋ SQLite DB）を生成できます：

```powershell
.\target\release\skk-dict-builder.exe `
  --db output\span_dict.db `
  --out SKK-JISYO.sudachi.utf8 `
  --out-db output\skk_dict.db
```

---

## 継続的なエンジン改善・デグレード検証サイクル

本リポジトリでは、過学習を防ぎつつ変換精度と辞書品質を継続的に改善するため、以下のサイクルで評価・修正・回帰確認を行っています：

1. **ランダム dev セットの抽出と評価（未使用シード・1,000 件）**
   ```powershell
   python scripts/bench_zenz_random.py `
     --count 1000 --seed <DEV_SEED> `
     --save-json work/zenz_dev_1000_s<DEV_SEED>.json `
     --beam 4 -j 8 --show-errors 80
   ```
   `downloads/zenz/*.jsonl` から文脈あり・なし各 500 件をランダム抽出し、`ajimee-bench` で誤変換サンプルを確認します。
2. **誤変換の原因分析と汎用的な修正**
   - データセット側の読みノイズは対象外とし、数詞・助数詞・表記ゆれ・平仮名優先ポリシー違反・辞書欠落など汎用的な課題を特定します。
   - 文脈に依存しない補正（平仮名優先副詞・UniDic 別読みエイリアス・誤読ブロックリスト・助数詞ロール分類等）は可能な限り `span-dict-builder`（`output/span_dict.db` 構築側）へ取り込み、文脈依存ロジックは Rust と Pure Kotlin（`kotlin/*.kt`）で 1:1 同期します。
3. **ビルド・テスト・多面的なデグレードチェック**
   - `cargo test` と `cargo build --release`（辞書ビルダー変更時は `output/span_dict.db` 再生成）を実行します。
   - 修正前後の精度を `AJIMEE-Bench`（200 文）・`eval/benchmark.tsv`（100 文）・今回の dev セット・基準 dev セット（`s42`）・**新規未使用シードの held-out セット（1,000 文）** で比較し、デグレードがないことを確認します。

---

## 到達精度（`--use-context` 実測）

### 1. Android 実機（Unihertz Titan 2 / Pure Kotlin）`AJIMEE-Bench` 評価（`JWTD_v2/v1`, 200 問）

| 構成 | 件数 | Acc@1 | Acc@5 | Acc@10 | CandOracle@10 | CER (Micro) | CER (Macro) | 平均時間 (P50 / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Titan 2 実機（Pure Kotlin, `beam=4`）** | 200 | **58.00% (116)** | **73.50%** | **75.00%** | **98.00% (196)** | **4.92%** | **5.92%** | **18.57 ms** (15.04 / 45.03 ms) |
| ├ No Context | 100 | **59.00% (59)** | 74.00% | 77.00% | 98.00% (98) | **4.03%** | 4.71% | 17.37 ms (15.21 / 40.46 ms) |
| └ With Context | 100 | **57.00% (57)** | 73.00% | 73.00% | 98.00% (98) | **5.89%** | 7.14% | 19.78 ms (14.66 / 50.54 ms) |
| **Titan 2 実機（Pure Kotlin, `beam=0`）** | 200 | 55.00% (110) | 73.00% | 76.50% | 98.00% (196) | 5.03% | 6.15% | **17.25 ms** (13.85 / 41.15 ms) |

- 実機環境: Unihertz Titan 2（`arm64-v8a`, Android API 37）、1 スレッド、起動ロード **40.1 ms**（`BSEG` v2 340 KB ＋ `span_dict.db` 82.5 MB ＋ `reranker_dict_modeb_3src.db` 50.7 MB）。
- `beam=4`（`role_trans_w=40`, `left_topic_w=75`）は PC Rust 版と Acc@1・CER が一致します。

### 2. 他エンジン公開報告値との比較形式（`AJIMEE-Bench / JWTD_v2 v1`, 200 問）

| 変換モデル・エンジン | 方式 / モデル・辞書サイズ | Acc@1 (正解率) | CER (Micro) | 備考・特徴 |
| :--- | :--- | :---: | :---: | :--- |
| **本エンジン（Seg-Expand-Rerank v15, 27 クラス）** | **Char-BiLSTM INT8 (340 KB) ＋ SQLite DB (133 MB) / Pure Kotlin** | **58.00%** *(116/200)* | **4.92%** *(209/4249)* | JNI 不使用。Titan 2 実機平均 **18.6 ms**。平仮名優先・誤読候補ゼロ方針。 |
| **素の Mozc（参考・公開報告値）** | 統計的ラティス（OSS 辞書） | 55.00% | 4.99% | C++ ネイティブ。 |
| **Jasmine 変換（軽量版・公開報告値）** | 事前計算テーブル ＋ GBDT（約 1 GB） | 84.50% | 1.60% | Mozc ラティス ＋ 大規模統計・LightGBM。 |
| **zenz-v3.2-small（Q5_K_M・公開報告値）** | GPT-2 系ローカル LLM（約 70 MB） | 85.00% | 1.77% | llama.cpp 等のネイティブ推論基盤を使用。 |
| **Jasmine 変換（標準版・公開報告値）** | 事前計算テーブル ＋ GBDT（約 5 GB） | 88.50% | 1.23% | 大規模事前計算テーブル版。 |
| **mitsume-v1-small（公開報告値）** | ニューラル変換モデル（47.7M / 約 83.5 MB） | 91.00% | 1.09% | オンデバイス向け軽量ニューラルモデル。 |
| **mitsume-v1-medium（公開報告値）** | ニューラル変換モデル（252.5M / 約 422.5 MB） | 95.50% | 0.49% | 高精度ニューラルモデル。 |

*(注: 他エンジンの数値は公開レポート値であり、実行環境・正規化条件が異なります)*

### 3. その他ベンチマーク（PC Rust 版、`beam=4`, `--use-context`, Cycle 32 完了時点）

| ベンチマーク | 件数 | Overall Acc@1 | Acc@5 | Acc@10 | CandOracle@10 | Avg MinCER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AJIMEE-Bench（PC Rust 最新）** | 200 | **58.50% (117)** *(NoCtx 61% / WithCtx 56%)* | **73.00%** | **74.50%** | **98.00% (196)** | **0.0548** |
| **eval/benchmark.tsv** | 100 | **88.00% (88)** | **95.00%** | **95.00%** | **100.00% (100)** | **0.0200** |
| **zenz ランダム基準 dev `s42`** | 1,000 | **54.00% (540)** *(初期 48.00% / WithCtx 60.80%)* | **65.00%** | **67.10%** | **90.70% (907)** | **0.1043** |
| **zenz 新規 held-out 20 回平均 (`s2014`〜`s2033`)** | 20,000 | **51.51%** *(最大 54.30%)* | — | — | — | — |

*(モデル・DB サイズ: `bilstm_seg_v2_2l_3src.bin` **339.8 KB** / `span_dict.db` **77.7 MB** / `reranker_dict_modeb_3src.db` **58.1 MB**)*

詳細な設計・ベンチマーク経緯は [docs/lstm_handoff.md](docs/lstm_handoff.md)、Android（Pure Kotlin）組み込み手順は [docs/android_kotlin_handoff.md](docs/android_kotlin_handoff.md)、SKK 辞書仕様は [docs/skk_dict.md](docs/skk_dict.md) を参照してください。
