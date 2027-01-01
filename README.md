# Japanese IME Dict Builder & Kana Model Trainer

大規模日本語テキストコーパス（FineWeb-Japanese / Wikipedia / Zenz）から、Pure Kotlin Android かな漢字変換エンジン（`JapaneseIME`）用の辞書アセットおよび超高速・高精度な **1D-CNN かな分割モデル（`KanaSegmenter`）** を一元生成するビルドツール群です。

---

## 🏗️ 3 ステージ変換アーキテクチャ (Seg-Expand-Rerank)

伝統的な HMM / Viterbi 連接コスト依存を排し、ニューラルモデルと疎行列共起 DB を組み合わせた 3 ステージ構成を採用しています。

```text
[ひらがな入力]
     │
     ▼
【Stage 1: KanaSegmenter (1D-CNN INT8)】 ── 前後 12 文字の文脈から BMES 境界 & BaseRole 全32品詞ラベルを予測 (574.6 KB)
     │
     ▼
【Stage 2: SpanExpandEngine (span_dict.db)】 ── Schema v5 辞書から上位 N-best スパン表記を展開 (116万候補, 77.7 MB)
     │
     ▼
【Stage 3: PpmiReranker (reranker_dict.db & context_dict.db)】 ── 431万共起ペア ＋ ユーザー学習 DB でリランキング
     │
     ▼
[確定変換候補 Top 5]
```

### 💡 「スパン (Span)」と「セグメント (Segment)」の概念と使い分け

当エンジンでは、パイプラインの段階（レイヤー）に応じて明確に使い分けを行っています：

| 用語 | 概念・役割 | 対象段階 | 例 (`くるまをみる`) | 代表的な型 |
| :--- | :--- | :--- | :--- | :--- |
| **スパン (Span)** | **入力文字の範囲・読みの区間** $[start, end)$ | **Stage 1 (かな分割)** | インデックス `(0, 3)` ➔ 読み `くるま` | `SpanPath`, `Pair<Int, Int>` |
| **セグメント (Segment)** | **表記候補・品詞を持つ文節構造データ** | **Stage 2〜3 & UI (候補表示)** | 読み `くるま` ＋ 表記 `["車", "くるま"]` ＋ ロール | `ConversionSegment` |

- **スパン (Span)**: 入力文字列を「どこからどこまで切るか」という純粋なインデックス位置・読みの切り出し固まり。
- **セグメント (Segment)**: 切られたスパンに具体的な漢字・表記候補や品詞 (`BaseRole`) が紐付いた、画面表示および確定結果を構成する文節構造。

---

## 📊 到達精度（`--use-context` 実測）

### 1. Android 実機 `AJIMEE-Bench` 評価 (`JWTD_v2/v1`, 200 問)

#### 📱 Unihertz Titan 2 実機 (`arm64-v8a`, Android API 37, `n-best = 4`)

| 構成 | 件数 | Acc@1 | Acc@5 | Acc@10 | CandOracle@10 | CER (Micro) | CER (Macro) | 平均時間 (P50 / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Titan 2 実機<br>（`Pure Kotlin, beam=4`）** | 200 | **59.00%<br>(118)** | **76.50%** | **82.00%** | **82.00% (164)** | **24.10%** | **15.38%** | **59.40 ms**<br>*(16.97 / 178.07 ms)* |
| ├ No Context | 100 | **53.00%<br>(53)** | 73.00% | 78.00% | 78.00% (78) | **26.31%** | 13.64% | 59.36 ms<br>*(16.97 / 164.91 ms)* |
| └ With Context | 100 | **65.00%<br>(65)** | **80.00%** | **86.00%** | **86.00% (86)** | **21.89%** | **15.38%** | 59.40 ms<br>*(17.68 / 268.50 ms)* |

- **実機環境**: Unihertz Titan 2（`arm64-v8a`, Android API 37）、1 スレッド、起動ロード **849 ms**（`kana_seg_v3_conv1d.bin` 575.9 KB ＋ `span_dict.db` 77.7 MB ＋ `reranker_dict.db` 89.05 MB）。
- **かな分割精度**: **95.95%** *(過去最高更新)*。

#### 📱 Unihertz Titan 2 実機再計測 (2026-12-31, `release`, `arm64-v8a`, SDK 37, `readings=627,114`, `candidates=1,163,433`)

| 構成 | 件数 | Acc@1 | Acc@3 | Acc@5 | Acc@10 | MRR@10 | CandOracle@10 | MinCER (avg / med) | レイテンシ P50 (min / avg / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SegExpand+PPMI (+ctx)` Overall** | 200 | **68.00% (136)** | **77.00% (154)** | **81.00% (162)** | **83.50% (167)** | **0.7213** | **83.50% (167)** | 0.2238 / 0.1538 | **34.33 ms** *(10.14 / 50.13 / 107.14 ms)* |
| ├ With Context (`[ctx]`) | 100 | **71.00% (71)** | **79.00% (79)** | **82.00% (82)** | **85.00% (85)** | **0.7468** | **85.00% (85)** | 0.2359 / 0.1667 | 33.84 ms *(10.52 / 56.69 / 142.12 ms)* |
| └ No Context (`[noctx]`) | 100 | **65.00% (65)** | 75.00% (75) | 80.00% (80) | 82.00% (82) | 0.6958 | 82.00% (82) | 0.2118 / 0.1481 | 35.36 ms *(10.14 / 43.56 / 95.21 ms)* |
| **`SegExpand+PPMI (no ctx)` Overall** | 200 | 66.50% (133) | 76.50% (153) | 81.00% (162) | 83.50% (167) | 0.7115 | 83.50% (167) | 0.2336 / 0.1667 | 33.53 ms *(8.03 / 48.56 / 106.54 ms)* |

- **起動ロード**: **652 ms**（`readings=627,114`, `candidates=1,163,433`）
- **処理時間内訳（`+ctx` 平均）**: `readings=1.37ms`, `seg(CNN)=25.26ms`, `spanDec=1.44ms`, `candsQuery=0.72ms`, `expand=7.14ms`, `ppmi=12.79ms`, `rewriter=0.19ms`
- **処理時間内訳（`no ctx` 平均）**: `readings=1.47ms`, `seg(CNN)=25.28ms`, `spanDec=1.51ms`, `candsQuery=0.76ms`, `expand=7.35ms`, `ppmi=11.90ms`, `rewriter=0.22ms`

---

## 🛠️ ビルド & 学習コマンド

### 1. かな分割モデルの GPU 学習 (PyTorch DirectML)
```powershell
python scripts/train_kana_seg.py `
  --input work/bilstm_seg_train_1200k.tsv `
  --embed-dim 32 --hidden-dim 160 --num-layers 4 --num-roles 32 `
  --dropout 0.10 --batch-size 512 --epochs 5 `
  --output output/kana_seg_v3_conv1d.bin
```

### 2. 表記拡張辞書のビルド
```powershell
cargo run --release --bin span-dict-builder
```

### 3. 共起リランカー DB のビルド
```powershell
cargo run --release --bin reranker-sqlite-builder
```

### 4. Rust ベンチマーク CLI (`ajimee-bench`)
```powershell
cargo run --release --bin ajimee-bench -- --use-context --reranker-db output/reranker_dict.db -n 4 -j 4
```

---

## 🌐 関連リポジトリ

- **ChromeOS 拡張機能**: `japanese-ime-for-chromeos`（独立リポジトリで管理。本リポジトリの `wasm/` から `wasm-pack build --target web --out-dir ../japanese-ime-for-chromeos/pkg` で WASM をビルドして連携します）

---

## 📄 ライセンス

- **ソースコード**: [Apache License 2.0](LICENSE)
- **配布辞書 DB・モデル（GitHub Releases）**: **CC BY-SA 4.0**（SudachiDict の Apache License 2.0 および FineWeb-2-Edu-Japanese の ODC-BY v1.0 の表示を含む）

各元データ・依存クレートの著作権表示およびライセンス詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。

