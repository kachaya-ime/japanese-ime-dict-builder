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

#### 📱 Unihertz Titan 2 実機 (`arm64-v8a`, Android API 37)

| 構成 | 件数 | Acc@1 | Acc@5 | Acc@10 | CandOracle@10 | CER (Micro) | CER (Macro) | 平均時間 (P50 / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Titan 2 実機<br>（`Pure Kotlin, beam=4`）** | 200 | **55.00%<br>(110)** | **74.50%** | **80.00%** | **80.00% (160)** | **25.14%** | **16.00%** | **58.64 ms**<br>*(17.67 / 182.97 ms)* |
| ├ No Context | 100 | **48.00%<br>(48)** | 71.00% | 76.00% | 76.00% (76) | **27.31%** | 16.00% | 57.42 ms<br>*(18.34 / 161.51 ms)* |
| └ With Context | 100 | **62.00%<br>(62)** | **78.00%** | **84.00%** | **84.00% (84)** | **22.97%** | **15.79%** | 59.20 ms<br>*(17.67 / 243.95 ms)* |

- **実機環境**: Unihertz Titan 2（`arm64-v8a`, Android API 37）、1 スレッド、起動ロード **854 ms**（`kana_seg_v3_conv1d.bin` 575.9 KB ＋ `span_dict.db` 77.7 MB ＋ `reranker_dict.db` 89.05 MB）。

> 詳細な新旧評価比較・デコードパス数別プロファイル・デバイス間比較は [BENCHMARK.md](./BENCHMARK.md) をご覧ください。

---

## 🛠️ ビルド & 学習コマンド

### 1. かな分割モデルの GPU 学習 (PyTorch DirectML)
```powershell
python scripts/train_kana_seg.py `
  --input work/bilstm_seg_train_1200k.tsv `
  --embed-dim 32 --hidden-dim 160 --num-layers 4 --num-roles 32 `
  --dropout 0.15 --batch-size 512 --epochs 4 `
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
