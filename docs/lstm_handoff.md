# 3 段階 IME エンジン 設計・実装ドキュメント

最終更新: 2026-12-27（Cycle 32 完了時点）

---

## 1. 目的と設計方針

**3 段階「スパン展開 ＋ PPMI リランキング方式（かな分割 ＋ 表記ゆれ展開型変換 / Seg-Expand-Rerank 方式）」** の日本語 IME 辞書・軽量ニューラル分割モデルを構築・検証する。

### 設計制約・方針
- **1 バイト `RoleFlag` + `role_mask: u64` による軽量ロール表現**: Stage (1)〜(3) で必要となる品詞・機能語属性を、各表記候補に付与する 1 バイトの役割フラグ（下位 6 bit: `BaseRole` 27 クラス・最大 64 枠 ＋ 上位 2 bit: 属性）と 64-bit ビットマスクのみで表現する。
- **Android 側は Pure Kotlin 必須**（JNI / ONNX Runtime / TFLite などのネイティブライブラリ不使用）。
- **モデル共有**: Python (PyTorch) で学習 → INT8 per-row 量子化した独自バイナリ（`BSEG` v2）を出力 → Rust（本リポジトリでの評価・検証）と Pure Kotlin（Android 本番）で**同一バイナリ・同一アルゴリズム**を実行する。
- **過分割・不自然な細切れ連結の抑止**: Stage (1) のスパン分割時に「辞書に存在する読みであること」を制約として維持する。
- **ユーザー学習の即時反映**: ニューラルモデル本体の重みは固定とし、Stage (3) の軽量レイヤー（確定履歴・ユーザー辞書・時間減衰ボーナス）でユーザー選択表記を即時反映する。

---

## 2. エンジン構成：スパン展開 ＋ PPMI リランキング方式（Seg-Expand-Rerank）

```text
[平仮名入力 (例: くるまをみる / おこなう)]
        │
        ▼
(1) かな分割（Char-BiLSTM による BMES スパン分割 ＋ BaseRole 予測）
    ※ 辞書に存在する読みスパンのみを許容し、上位 N-best スパン列を生成
        │
        ▼
(2) 表記ゆれグループ展開（Normalized Surface / Equivalence Class）
    例: 「みる」     → [見る, 観る, 診る, みる]
        「おこなう」 → [行う, 行なう, おこなう]
    ※ 辞書側で読み単位（または代表語単位）に「表記ゆれ集合」として束ね、
       読み全体での自然な優先度順で展開する
        │
        ▼
(3) リランカー（PPMI 共起 ＋ 確定履歴 ＋ ユーザー辞書）
    入力: 確定済みの直前語群（＋各表記の語彙ID/表層）
    出力: 展開された表記候補の順位付け（ユーザーが選択可能）
```

### Stage (2) 表記ゆれグループ辞書の最小スキーマ方針（`SPAN_SCHEMA_VERSION = 5`）
Stage (1)〜(3) を貫通する **1 バイト `RoleFlag`（下位 6 bit: 基本ロール最大 64 枠・現在 27 クラス ＋ 上位 2 bit: 属性）** ＋ **`role_mask: u64`（SQLite 64-bit INTEGER 1 列）**：
- **下位 6 bit（`0x3F`・現在 27 クラス定義、最大 64 クラスまでフォーマット無変更で拡張可）**:
  - 機能語系: `0: OtherParticle` / `1: CaseParticle` / `2: TopicParticle` / `3: ConjParticle` / `4: Aux` / `25: AuxVerb` / `26: Interjection`
  - 名詞系: `5: Noun` / `6: SahenNoun` / `7: FormalNoun` / `8: TempNoun` / `9: Pronoun`
  - 用言・修飾系: `10: Verb` / `11: VerbRenyou` / `12: Adj` / `13: Adv` / `14: Adnominal` / `15: Conjunction`
  - 接辞・数詞・固有・記号: `16: Prefix` / `17: Suffix` / `18: Counter` / `19: Numeral` / `20: Place` / `21: Country` / `22: Person` / `23: Proper` / `24: Symbol`
- **上位 2 bit（`0xC0`・補助属性ビット）**:
  - `0x40: ATTR_PREFER_KANA`（ひらがな優先）
  - `0x80: ATTR_USER_LEARNED`（ユーザー辞書・確定履歴由来・ランタイム用）
- **`role_mask`（64-bit ビットマスク）**: 1 つの表記が取り得る全 `BaseRole`（出現率 1% 以上）を保持し、`BSEG` v2 推論時は取り得るロールのうち最大対数確率を採用する。

---

## 3. ローカル学習環境（確認済み）

| 項目 | 内容 |
| :--- | :--- |
| CPU | AMD Ryzen 7 7735HS（8 コア / 16 スレッド） |
| GPU | AMD Radeon 内蔵 GPU のみ（NVIDIA / CUDA なし → ローカルは CPU 学習） |
| RAM / Disk | RAM 30.8 GB / D: 空き約 212 GB |
| Python | Python 3.12.10（`torch 2.15.0+cpu`, `tokenizers 0.22.2`, `numpy 2.5.4`, `tqdm 4.70.1` 導入済み） |
| コーパス | `corpus_zenz` (795 MB), `corpus_jawiki` (7.2 GB), `corpus_fineweb` (111 GB) |

---

## 4. 実装済みファイル一覧

### A. Stage (1)〜(3) コア：スパン展開 ＋ PPMI リランキング方式（`BSEG` v2 ＋ `span_dict.db` ＋ Mode B ハイブリッド DB）
| ファイル | 役割 |
| :--- | :--- |
| [src/bin/seg-data-builder.rs](../src/bin/seg-data-builder.rs) | コーパスを Sudachi Mode B で解析し `ひらがな列\tBMES\t6bit_role_code` TSV を生成（OOV 除外・記号 `"キゴウ"` 漏れ防止・自然な漢数詞読み変換対応） |
| [scripts/train_bilstm_seg.py](../scripts/train_bilstm_seg.py) | 2 層 Char-BiLSTM（BMES 4 クラス ＋ `BaseRole` 27 クラス）を学習し INT8 バイナリ `BSEG` v2（約 340 KB）を出力 |
| [src/bilstm_seg.rs](../src/bilstm_seg.rs) | Rust 推論モジュール（`BilstmSegmenter::decode_spans_nbest_scored`、単体テスト付き） |
| [kotlin/BilstmSegmenter.kt](../kotlin/BilstmSegmenter.kt) | Android 用 Pure Kotlin 推論クラス（`BSEG` v1/v2 読み込み・`decodeSpansNbest`・4 要素アンロール内積） |
| [src/span_dict.rs](../src/span_dict.rs) | Stage (2) 辞書（`RoleFlag` 1 byte + `u64 role_mask` + 読み全体ベース `priority`）および 3 段階エンジン `SpanExpandEngine` |
| [src/bin/span-dict-builder.rs](../src/bin/span-dict-builder.rs) | `counts/*_readings.tsv` と `system.dic` から直接 `span_dict.db` を生成（約 7.5 秒） |
| [src/bin/cooc-counter.rs](../src/bin/cooc-counter.rs) | `span_dict.db` 語彙を対象に Mode B ＋ 接辞 ＋ 固有名詞ハイブリッドの共起・格フレーム・バイグラムを集計 |
| [src/bin/reranker-sqlite-builder.rs](../src/bin/reranker-sqlite-builder.rs) | 共起・格フレーム・バイグラム TSV（複数ソース合算可）から PPMI / Kneser-Ney リランカー DB を構築 |
| [src/bin/skk-dict-builder.rs](../src/bin/skk-dict-builder.rs) / [src/skk.rs](../src/skk.rs) | `span_dict.db` から直接 SKK 辞書（テキスト ＋ SQLite DB）を生成 |
| [src/bin/ajimee-bench.rs](../src/bin/ajimee-bench.rs) | `--bilstm-seg <BIN> --span-dict <DB> --reranker-db <DB>` で 3 段階変換を評価 |
| [scripts/rebuild_lstm.ps1](../scripts/rebuild_lstm.ps1) / [scripts/requirements.txt](../scripts/requirements.txt) | `git clone` 後から v15 構成を一括再現するスクリプトと Python 依存定義 |

### B. 現役の中間・生成ファイル（`work/`・`output/`、git 管理外）
- `work/bilstm_seg_train_3src.tsv`: Mode B・27 クラスロール付き 43.7 万文（`zenz` + `jawiki` + `fineweb`、OOV 除外・`きごう` 除去・自然漢数詞変換済み）
- `output/bilstm_seg_v2_2l_3src.bin`: **339.8 KB**（2 層 `hidden=96`, 27 クラス, `dropout=0.15`, `mid-sentence-aug=0.25`, 4 epoch, Val **loss=0.3048 / BMES=95.53% / BaseRole=88.34%**）
- `output/span_dict.db`: **77.7 MB**（`SPAN_SCHEMA_VERSION = 5`、629,669 読み / 1,164,852 候補、`base_form` 68,853 件、6-bit `RoleFlag` + `u64 role_mask` + `span_readings`）
- `output/reranker_dict_modeb_3src.db`: **58.1 MB**（Mode B + 接辞 + 固有名詞ハイブリッド + `span_dict.db` 語彙 456,663 語、`zenz` + `jawiki` + `fineweb` 20 ファイル合算、3,971,748 ペア：無向共起 2,043,559 + KN バイグラム 1,223,952 + 格フレーム 704,237 + トライグラム 0）
- `output/reranker_dict_modeb.db`: **35.5 MB**（`zenz` + `jawiki` のみ、231.2 万ペア）

---

## 5. 実測結果と重要な発見

### `ajimee-bench`（200 文 / `--use-context` / `-j 8`）
| 方式 | Overall Acc@1 | Acc@5 | Acc@10 | CandOracle@10 | Avg MinCER | Avg Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v1（`span_dict.db` 9 値列挙） | 34.00% (68/200) | 41.00% | 43.00% | 87.50% (175) | 0.1200 | 92.4 ms |
| 新方式 v2（`RoleFlag` 4bit+4bit + 動的数詞 + `max_len=16`） | 35.00% (70/200) | 42.50% | 44.50% | 88.00% (176) | 0.1256 | 78.1 ms |
| 新方式 v3（候補単位ロール昇格 + 助数詞 `+300` ボーナス） | 34.50% (69/200) | 42.00% | 44.00% | 88.00% (176) | 0.1264 | 72.0 ms |
| 新方式 v4（BiLSTM + 読みユニグラム `span_readings` + スパン数ペナルティ） | 41.50% (83/200) | 47.00% | 47.00% | 93.00% (186) ※NoCtx 96.00% | 0.0944 | 71.3 ms |
| 新方式 v5（+ `base_form` 9万件 + 未出現辞書語 + Rewriter + 数詞正規化） | 43.50% (87/200) | 60.50% | 64.00% | 95.50% (191) ※NoCtx 98.00% | 0.0943 | 77.2 ms |
| 新方式 v7（Mode B 統一 `BSEG` v2 112KB + 13-bit `role_mask`, `role_w=100`） | 42.50% (85/200) ※NoCtx 49.00% | 58.00% | 61.00% | 96.00% (192) | 0.0978 | 87.9 ms |
| 新方式 v8（6-bit 25 クラス + `u64 role_mask` + `hidden=128` 183KB + 文途中拡張, `role_w=150`） | 46.00% (92/200) ※NoCtx 51.00% / WithCtx 41.00% | 60.50% | 61.50% | 95.00% (190) | 0.0878 | 13.0 ms (`-j 1`) |
| 新方式 v9（P0: 候補単位 `RoleFlag` PPMI 評価 + `ATTR_PREFER_KANA` + 文脈動詞スタイル） | 48.00% (96/200) ※NoCtx 51.00% / WithCtx 45.00% | 62.50% | 64.50% | 95.00% (190) ※NoCtx 97.00% | 0.0844 | 18.5 ms (`-j 1`) |
| 新方式 v10（P1: 30万文 + 2層 BiLSTM `hidden=96` 339.3KB, `role_w=150`） | 48.50% (97/200) ※NoCtx 50.00% / WithCtx 47.00% | 62.00% | 65.50% | 96.00% (192) ※NoCtx 98.00% | 0.0825 | 19.2 ms (`-j 1`) |
| 新方式 v11（Mode B + 接辞 + 固有名詞ハイブリッド版リランカー DB 35.5MB, `role_w=100`） | 52.50% (105/200) ※NoCtx 56.00% / WithCtx 49.00% | 64.50% | 67.00% | 96.00% (192) ※NoCtx 98.00% | 0.0765 | 19.6 ms (`-j 1`) |
| 新方式 v12a（+ スパン候補上限 24 + `ATTR_PREFER_KANA` 保護 `+250`, `beam=0`） | 54.00% (108/200) ※NoCtx 59.00% / WithCtx 49.00% | 69.00% | 71.00% | 96.00% (192) ※NoCtx 98.00% | 0.0720 | 34.8 ms (`-j 1`) |
| 新方式 v12b（+ スパン対応前方ビーム探索 `beam=8`, `role_w=100`） | 54.50% (109/200) ※NoCtx 57.00% / WithCtx 52.00% | 68.00% | 70.00% | 96.00% (192) ※NoCtx 98.00% | 0.0730 | 52.3 ms (`-j 1`) |
| 新方式 v13a（+ Step2 改善 + 数詞ガード + 常駐キャッシュ + ギャップ枝刈り `1600`, `beam=0`） | 54.00% (108/200) ※NoCtx 59.00% / WithCtx 49.00% | 70.00% | 71.50% | 96.00% (192) ※NoCtx 98.00% | 0.0669 | 21.0 ms (`-j 1`) |
| 新方式 v13b（同上、`beam=8`） | 54.00% (108/200) ※NoCtx 56.00% / WithCtx 52.00% | 68.00% | 70.00% | 96.00% (192) ※NoCtx 98.00% | 0.0695 | 30.3 ms (`-j 1`) |
| **新方式 v14a（3 ソース `zenz+jawiki+fineweb` クリーン 43.7万文 + 3 ソース DB 50.7MB, `beam=0`）** | **52.00% (104/200)** ※NoCtx 55.00% / WithCtx 49.00% | **71.00%** ※NoCtx **73.00%** | **72.50%** ※NoCtx **75.00%** | **97.00% (194)** ※NoCtx **98.00%** / WithCtx **96.00%** | 0.0746 | **20.7 ms** (`-j 1`) |
| 新方式 v14b（同上、`beam=8`） | 53.50% (107/200) ※NoCtx 54.00% / WithCtx 53.00% | 69.50% ※WithCtx 73.00% | 71.50% | 97.00% (194) ※NoCtx 98.00% / WithCtx 96.00% | 0.0720 | 30.7 ms (`-j 1`) |
| **新方式 v15a（+ アラビア数字の自然な漢数詞読み変換, 3 ソース DB 50.7MB, `beam=0`）** | **53.00% (106/200)** ※NoCtx **58.00%** / WithCtx 48.00% | **69.50%** | **72.50%** | **97.00% (194)** ※NoCtx **98.00%** / WithCtx **96.00%** | **0.0716** | **20.7 ms** (`-j 1`) |
| **新方式 v15b（同上、`beam=8`）** | **54.00% (108/200)** ※NoCtx **57.00%** / WithCtx **51.00%** | **68.50%** | **71.00%** | **97.00% (194)** ※NoCtx **98.00%** / WithCtx **96.00%** | **0.0726** | **30.9 ms** (`-j 1`) |

---

## 6. 改善履歴と残タスク

### P0（完了: v9）: Stage (3) PPMI リランカーのスパン展開向け専用最適化
- 候補自身の `role_flag` を直接参照した PPMI / 格フレーム / バイグラム評価と `ATTR_PREFER_KANA` を導入（`Acc@1`: 46.0% → 48.0%, `WithCtx`: 41.0% → 45.0%）。

### P1（完了: v10）: Stage (1) `BSEG` v2 のスケールアップ（30 万文・2 層化）
- 292,732 文（Mode B）・2 層 `hidden=96`（339.3 KB）で `BMES = 95.34%` (+1.07pt) / `BaseRole = 86.81%` (+3.73pt) を達成。
- `CandOracle@10 = 96.00%`（NoCtx **98.00%**）、`Acc@1 = 48.50%`（WithCtx **47.00%**, +2.0pt）、`MinCER = 0.0825`、シングルスレッド推論 **19.22 ms**（1 層比 +0.7 ms のみ）。
- 主な残課題は **Stage (3) の同音異義語・複合語選択**（例: `青年誌` vs `青年詩`、`性意識` vs `誠意式`、`デジタル化` vs `デジタル科`、`不逮捕` vs `付帯ほ`）であり、v11〜v15 で Mode B ハイブリッド DB・前方ビーム探索・3 ソース拡充により **Acc@1 54.00% / CandOracle@10 97.00%** まで改善済み。

### P2: ユーザー選択表記の即時学習レイヤー実装（Rust / Pure Kotlin）
- 確定履歴（`ATTR_USER_LEARNED` + `priority > 10_000` の時間減衰ボーナス＋直前語→選択表記キャッシュ）とユーザー辞書を Stage (3) に統合。

### P3: Pure Kotlin 数値一致テスト・Android 組み込み
- [kotlin/BilstmSegmenter.kt](../kotlin/BilstmSegmenter.kt)（`BSEG` v2 動的 `num_roles` 対応済み）と Rust [src/bilstm_seg.rs](../src/bilstm_seg.rs) の数値一致を確認し、Android 側へ組み込む。

---

## 7. `git clone` 直後からの再開手順（Windows PowerShell）

### 7.1 環境セットアップ
1. **リポジトリ取得**:
   ```powershell
   git clone <REPO_URL>
   cd japanese-ime-dict-builder
   ```
2. **Rust / Python 依存関係の導入**:
   - Rust ツールチェーン（`cargo` / `rustc`、Edition 2024 対応版）
   - Python 3.12+ & 依存パッケージ（`sudachidict-full` を含む）:
     ```powershell
     pip install -r scripts/requirements.txt
     ```
3. **コーパス・カウント・ベンチマークデータの配置（git 管理外）**:
   - `corpus_zenz/`, `corpus_jawiki/`, `corpus_fineweb/`（テキストコーパス）
   - `counts/*_readings.tsv`（`corpus-counter` の集計結果。`span-dict-builder` が参照）
   - `downloads/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json`（`ajimee-bench` 用）

### 7.2 ワンコマンド一括再構築（v15 構成）
```powershell
.\scripts\rebuild_lstm.ps1
```
※ 特定のステージだけ再実行したい場合は `-SkipBuild`, `-SkipSpanDict`, `-SkipBseg`, `-SkipReranker`, `-SkipBench` を組み合わせて指定できます。

### 7.3 個別コマンドリファレンス（最新 v15）
```powershell
# ビルド・テスト
cargo test
cargo build --release --bin seg-data-builder --bin span-dict-builder --bin cooc-counter --bin reranker-sqlite-builder --bin ajimee-bench

# Stage (2) 表記ゆれグループ辞書
.\target\release\span-dict-builder.exe --output output\span_dict.db

# Stage (1) クリーン 3 コーパス教師データ生成（きごう除去＋自然な漢数詞読み変換）＆ 2 層 BSEG v2 学習
.\target\release\seg-data-builder.exe corpus_zenz corpus_jawiki --max-sentences 300000 --output work\bilstm_seg_train_300k.tsv
$fw = (Get-ChildItem corpus_fineweb\train-*.txt | Sort-Object Name | Select-Object -First 20 -ExpandProperty FullName)
.\target\release\seg-data-builder.exe $fw --max-sentences 150000 --output work\bilstm_seg_train_fineweb_150k.tsv
cmd /c copy /b work\bilstm_seg_train_300k.tsv+work\bilstm_seg_train_fineweb_150k.tsv work\bilstm_seg_train_3src.tsv

python scripts/train_bilstm_seg.py `
  --input work/bilstm_seg_train_3src.tsv `
  --embed-dim 32 --hidden-dim 96 --num-layers 2 --num-roles 25 `
  --dropout 0.15 --mid-sentence-aug 0.25 --batch-size 256 --epochs 4 `
  --output output/bilstm_seg_v2_2l_3src.bin

# Stage (3) Mode B + 接辞 + 固有名詞ハイブリッド版 3 ソースリランカー DB
.\target\release\cooc-counter.exe corpus_zenz corpus_jawiki `
  --span-dict output\span_dict.db --mode b --include-affixes --hybrid-proper `
  --config config\sudachi_no_yomigana.json --window 2 --min-count 5 --max-entries 2000000 -j 8 `
  -o work\modeb_cooc.tsv --case-output work\modeb_case.tsv --bigram-output work\modeb_bigram.tsv --no-progress

.\target\release\cooc-counter.exe $fw `
  --span-dict output\span_dict.db --mode b --include-affixes --hybrid-proper `
  --config config\sudachi_no_yomigana.json --window 2 --min-count 5 --max-entries 2000000 -j 8 `
  -o work\modeb_fineweb_cooc.tsv --case-output work\modeb_fineweb_case.tsv --bigram-output work\modeb_fineweb_bigram.tsv --no-progress

.\target\release\reranker-sqlite-builder.exe `
  -i work\modeb_cooc.tsv -i work\modeb_fineweb_cooc.tsv `
  --case-frames work\modeb_case.tsv --case-frames work\modeb_fineweb_case.tsv `
  --case-scoring kn --case-per-word-top-ratio 0.5 `
  --bigrams work\modeb_bigram.tsv --bigrams work\modeb_fineweb_bigram.tsv `
  --bigram-scoring kn --bigram-per-word-top-k 80 --per-word-top-k 200 `
  --no-gzip --no-sha256 -o output\reranker_dict_modeb_3src.db

# 評価（-j 1 実測レイテンシ）
.\target\release\ajimee-bench.exe `
  --bilstm-seg output\bilstm_seg_v2_2l_3src.bin `
  --span-dict output\span_dict.db `
  --reranker-db output\reranker_dict_modeb_3src.db `
  --use-context --span-role-weight 100 --surface-beam-width 8 --bigram-weight 1 -j 1

# （任意）span_dict.db から SKK 辞書（テキスト + SQLite DB）を直接生成
.\target\release\skk-dict-builder.exe --db output\span_dict.db --out SKK-JISYO.sudachi.utf8 --out-db output\skk_dict.db
```

---

## 8. 継続的なエンジン改善・デグレード検証サイクル

`downloads/zenz/*.jsonl` から毎回未使用シードで 1,000 文をランダム抽出し、過学習とデグレードを防ぎながら辞書・推論ロジックを反復改善する運用手順です。

### 8.1 1 サイクルの標準手順
1. **新規ランダム dev セットの生成・評価**（文脈あり 500 / なし 500）:
   ```powershell
   python scripts/bench_zenz_random.py `
     --count 1000 --seed <DEV_SEED> `
     --save-json work/zenz_dev_1000_s<DEV_SEED>.json `
     --beam 4 -j 8 --show-errors 80
   ```
2. **誤変換分析と方針判断**:
   - データセット側の読みノイズ（記号や英略語の不自然な読み等）は除外し、数詞＋助数詞、連濁・UniDic 別読み、孤立数字暴発、平仮名優先ポリシー違反など汎用的に直せる不具合のみを対象にします。
   - **DB 側への焼き込み優先**: 文脈に依存しない補正（`PREFER_KANA_ADVERB_READINGS`, `UNIDIC_READING_ALIASES`, `MISREADING_BLOCKLIST`, `RoleFlag::from_sudachi_pos` の助数詞分類、カタカナのみ機能語除外）は `src/bin/span-dict-builder.rs` 側へ取り込み、ランタイムのハードコードを最小限に保ちます。
   - **Rust / Pure Kotlin 1:1 同期**: 推論側（`src/span_dict.rs`, `src/numeral.rs` 等）を修正した場合は、必ず `kotlin/SpanExpandEngine.kt`, `kotlin/NumeralConverter.kt` 等へ 1:1 で同期します。
3. **テスト・ビルド・DB 再生成**:
   ```powershell
   cargo test --quiet
   cargo build --release --bin span-dict-builder --bin ajimee-bench --quiet
   # span-dict-builder.rs または RoleFlag::from_sudachi_pos を変更した場合
   .\target\release\span-dict-builder.exe --output output\span_dict.db
   ```
4. **多面的なデグレードチェック & 新規 held-out 評価**:
   - 以下 5〜6 種のベンチマークを `--surface-beam-width 4 -j 8 --use-context` で評価し、**全ベンチマークでデグレードなし**を確認します：
     1. `downloads/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json`（200 文）
     2. `eval/benchmark.tsv`（100 文）
     3. `work/numeral_counter_probe.tsv`（数詞＋助数詞プローブ 174 文）
     4. 今回サイクルの dev セット（`work/zenz_dev_1000_s<DEV_SEED>.json`、1,000 文）
     5. 基準 dev セット（`work/zenz_dev_1000_s42.json`、1,000 文）
     6. **新規未使用シードの held-out セット**（`scripts/bench_zenz_random.py --count 1000 --seed <HELDOUT_SEED> --beam 4 -j 8`）

### 8.2 到達精度の推移（27 クラス化＋遷移テーブル＋長距離トピック共起、`beam=4`, `--role-trans-weight 40`, `--left-topic-weight 75`, `--use-context`, Cycle 32 完了時点）
| ベンチマーク | 件数 | 初期ベースライン | 最新到達値（Cycle 32） | Acc@5 / Acc@10 / Oracle@10 |
| :--- | :---: | :---: | :---: | :---: |
| `AJIMEE-Bench`（PC Rust 最新） | 200 | 54.00% (MinCER 0.0734) | **58.50% (117/200, MinCER 0.0548)** ※Titan 2 v15 実測: 58.00% / **18.57 ms** | 73.00% / 74.50% / 98.00% |
| `eval/benchmark.tsv` | 100 | 85.00% (MinCER 0.0348) | **88.00% (88/100, MinCER 0.0200)** | 95.00% / 95.00% / 100.00% |
| `zenz_dev_1000_s42.json` | 1,000 | 48.00% (MinCER 0.1163) | **54.00% (540/1000, MinCER 0.1043)** *(WithCtx 60.80%)* | 65.00% / 67.10% / 90.70% |
| 新規 held-out 累計 (`s2014`〜`s2033`) | 20,000 | — | **平均 51.51%**（Cycle 13〜22: 51.47% / Cycle 23〜32: 51.55% / 最大 54.30%） | — |

### 8.3 Cycle 1〜32 の主な改善サマリーと今後の引き継ぎ事項
- **辞書構築側（[span-dict-builder.rs](../src/bin/span-dict-builder.rs) / [variants.rs](../src/variants.rs)）**:
  - **原辞書にない新規エントリーは追加しない方針**で、既存 Sudachi エントリーのみを補正：`PREFER_KANA_ADVERB_READINGS` に `まさに`/`だいぶ`/`まさか`/`いかに`/`おかげ` を追加、和語日付（`ついたち`→`1日/一日`, `はつか`→`20日`, `ぷんかん`→`分間`）の既存カウント優先度補正、`MISREADING_BLOCKLIST` へ `("れつど", "レツド")` 追加。
  - `katakana_to_hiragana` の変換範囲を `ァ`..`ヴ` (`U+30A1..=U+30F4`) に限定し、`ヶ`/`ヵ` の文字化け変換を根本解消。
- **数詞・助数詞正規化（[numeral.rs](../src/numeral.rs) / [NumeralConverter.kt](../kotlin/NumeralConverter.kt) 1:1 同期）**:
  - 万/億/兆のキリの良い数（`2万`, `30億` 等）の混合表記 1 位化と、助数詞直前昇格時の上書きバグ修正（`3000000000円`→`30億円`、`18.410000円`→`18.4万円`）。
  - 和語日数＋`め`/`かかん`/`後`/`前`/`間`（`2日目`〜`20日目`, `2日間`〜`20日間`, `8日後` 等）、スラッシュ・日付範囲・ハイフン/スラッシュ/コロン直後の数字連結、小数点直後の 1 桁数字昇格、ゼロ埋め時刻維持（`10：00`）、括弧内 1 文字昇格（`(月)`〜`(日)`, `(き)`→`(木)`, `(笑)`, `(例)`）、`じっさい`/`じゅっさい` 年齢マージ、助数詞（`試合`/`種類` 等）拡張。
- **文脈展開・平仮名優先保護（[span_dict.rs](../src/span_dict.rs) / [SpanExpandEngine.kt](../kotlin/SpanExpandEngine.kt) 1:1 同期）**:
  - `prefer_kana_ctx_bonus` の拡充（`と+いっ+た/て/ても`, `に+おい/つい+て/ても`, `に+あたり/あたっ+て`, `動詞/助動詞/な+よう+に`, `動詞/助動詞+からだ`, `なく+なる/なり`, `から/と/どこ/...+で+も`, `ず+に+すむ`, `動詞連用+かね+ない`, `て/で+さえ+いた/いる`, `形容詞連用(〜く)+て`, `て/で+くださ`, `お+すすめ`, `このたびの/は`, `すみません`, `れっきとした`, `とはいえ`, `どうしようも`, 終助詞 `わ`/`ね`/`な`, 文頭 `こと`/`しれ`, 文末/開き括弧前 `たち`/`ら`, 数詞直後 `より`, `なし+です/だ/で` 等）。
  - 文脈漢字/記号優先：`文頭/[+ちゅう`→`注`、`数詞直前 だい`→`第`、`時間単位直後 かん`→`間`、`回数直前 とし`→`年`、`この/その+ど`→`度`、`数詞+英字前 ぱーせんと`→`%`、動的数詞＋助数詞での `BaseRole::Person` 衝突ペナルティ強化（`-300→-600`）、`せいき`/`ねんだい`/`～` の数詞文脈対応。
- **使用済みシード**:
  - dev: `s42`, `s1001`〜`s1032`
  - held-out: `s2001`〜`s2033`
- **次の大きな精度向上ポイント（Stage 3 リランカー DB 拡充）**:
  - 現状 `CandOracle@10`（90.7〜98.0%）に対し `Acc@1`（54.0〜58.5%）との間に **36〜40pt の余地**があり、残る誤変換の大半は同音異義語の文脈弁別。
  - 次フェーズは (1) `fineweb` 追加ファイル（現在先頭 20 ファイルのみ）の集計による統計安定化、(2) 未収録（0 件）の厳選トライグラム導入、(3) Android 側サイズ予算に応じた `min_count` 緩和が最優先候補。
