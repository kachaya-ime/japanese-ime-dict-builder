# japanese-ime-dict-builder プロジェクト 引き継ぎサマリー（次回チャット用）

本ドキュメントは、新しいチャットセッションで次世代AIアシスタントまたは開発者が、本辞書・モデル構築ツール群の現状・最新ベンチマーク数値・今後の開発方針を即座に把握できるようにまとめた引き継ぎ文書です。

---

## 🏗️ 1. 現状のツールチェーン & アーキテクチャ

標準のオープンソースツールチェーン（PyTorch, DirectML GPU, SudachiPy, Rust CLI）のみで完全に完結・動作するポータブルな設計です。旧 `bilstm_*` モジュールなどの不要ファイルはクリーンアップ済みです。

- **かな分割モデル学習**: `scripts/train_kana_seg.py` (4層 1D-CNN + LayerNorm, DirectML GPU 加速対応) ➔ `artifacts/kana_seg_v3_conv1d.bin` (574.6 KB INT8)
- **スパン表記拡張辞書ビルド**: `src/bin/span-dict-builder.rs` ➔ `artifacts/span_dict.db` (Schema v5)
- **共起リランカー DB ビルド**: `src/bin/reranker-sqlite-builder.rs` ➔ `artifacts/reranker_dict.db` (Mode B 3ソース)
- **高速ベンチマーク CLI**: `src/bin/ajimee-bench.rs` (`--grid-search` 対応)
- **配布アセット & ライセンス**: GitHub Releases 用に `artifacts/` に集約（`span_dict.db`, `reranker_dict.db`, `kana_seg_v3_conv1d.bin`, `LICENSE`, `THIRD_PARTY_NOTICES.md`, `release_notes_template.md`）。コードは **Apache License 2.0**、配布辞書 DB・モデルは **CC BY-SA 4.0** ベース（元データクレジット同梱）。
- **ChromeOS 連携**: 拡張機能本体は独立リポジトリ `japanese-ime-for-chromeos` で管理（`chromeos-ext/` は削除済み）。開発・運用フローは [docs/chromeos_workflow.md](docs/chromeos_workflow.md) を参照。

---

## 📊 2. 最新実機ベンチマーク評価 (`motorola razr 50`, `n-best = 4`)

- **BMES かな分割精度**: **95.47% (過去最高)**
- **一発変換率 (Acc@1, With Context 100件)**: **65.00% (65/100)** *(Overall 200件: **56.00%**)*
- **Top-3 表示率 (Acc@3, With Context)**: **72.00% (72/100)**
- **Top-5 表示率 (Acc@5, With Context)**: **79.00% (79/100)**
- **正解存在率 (Oracle@10, With Context)**: **84.00% (84/100)**
- **平均逆順位 (MRR@10, With Context)**: **0.6924 (過去最高)**
- **推論レイテンシ P50 (中央値)**: **62.16 ms**
- **最小推論時間 (Min)**: **16.07 ms (★ 16.6ms / 60fps 完全追従達成)**

---

## 🎯 3. 今後の開発・精度改善 3 大軸方針

1. **共起辞書 (`reranker_dict.db`) のコーパス拡張 & 高品質化**:
   - Web テキストコーパスから共起ペア（2-gram, 3-gram, 複合名詞キー `compound_surfaces`）を 600万〜800万ペア規模へ拡張。
2. **全体統計に基づくリランカーパラメータの構造的自動最適化**:
   - 個別単語へのアドホックな手動書き換え（対症療法）は**厳禁**。`ajimee-bench` 全体スコア (Acc@1/Acc@5) を最大化するハイパーパラメータ自動探索・調整。
3. **かな分割モデル (`KanaSegmenter` 1D-CNN) の教師データ拡張 & 再学習**:
   - 教師 TSV を 200万文規模へ拡張し、入力コンテキスト長を 16 文字へと広げて PyTorch DirectML GPU で再学習。

---

## 📚 4. 調整ノウハウ・最新デフォルト設定（引継ぎ必須）

実践で確立した過学習対策・1 パス統合・L3 キャッシュ最適化・検証方針の詳細は [docs/tuning_knowhow.md](docs/tuning_knowhow.md) を参照してください。

- **確定したデフォルト最適パラメータ (`src/bin/ajimee-bench.rs`)**:
  - `--span-unigram-weight 0.85` / `--span-role-weight 100.0` / `--ppmi-window 2` / `--path-ppmi-weight 3`
  - `--case-frame-weight 3` / `--bigram-weight 1` / `--left-topic-weight 100` / `--role-trans-weight 40`
  - `--use-context true` / `--n-best 4`（`Acc@1` 維持のまま 2.2〜2.6 倍高速化）
- **最新ベースライン（トライグラムなし `reranker_dict.db` `7.20M` ペア ＋ `span_dict.db` `77.43 MB`）**:
  - **実機 `Unihertz Titan 2` (release)**: **Overall Acc@1 = `67.00%` (134/200)** / **`With Context: 69.00%`** / **`No Context: 65.00%`** / **`MRR@10: 0.7139`** / **`P50: 34.05ms`** / **`Min: 8.10ms`**
  - `zenz` ランダム未知 3,000 件 (`seed=2026`, `beam=4`): **Overall Acc@1 = `52.83%`** (`With Context: 61.47%`, `No Context: 44.20%`, `Avg MinCER: 0.1033`)
- **運用原則**:
  - `BaseRole` は 32 クラス（`u32` ビットマスク 1 個で高速処理可能）を維持。
  - Stage 1 は過学習させず、`n-best=4` に適度な確率的揺らぎ（滑らかな分布）を残す。
  - `cooc-counter` は 1 行 1 文クリーンコーパス（`corpus/`）に対し、物理コア数（`-j 0` → `8`）＋ 整数 ID `u32` キー化（`12.2〜13.4 MiB/s`）で実行する。

---

## 🚫 5. 検証済み・もう試す必要がない項目（再検討不要）

実測により効果が限定的・悪化・飽和と確認済みの項目です。次回以降のセッションで同じ検証を繰り返さないでください。

- **トライグラム共起（`>>prev2:prev1`）の導入**: `+166万ペア / +26MB` 増やしても `Acc@1` は誤差範囲（200件: `60.50%` で同一、`zenz` 1,000件: `53.00% → 52.80%`）。実機向け標準 DB はトライグラムなしで維持。
- **`n-best` を `4` より増やす（`10` 等）**: `Acc@1` は完全同一（`60.50%`）のまま、レイテンシだけ 2.2〜2.6 倍悪化する。
- **`BaseRole` を 32 クラス以上に増やす**: 精度改善が薄く、32bit 整数（`u32` / `Int`）のビットマスク 1 個で高速処理できる実機メリットを失う。
- **`reranker_dict.db` のペア数を `7.2M` 超へ単純拡張する**: `6.5M → 6.85M → 6.92M → 7.20M` で `Acc@1` は `60.5〜61.0%` で飽和済み。
- **`--bigram-weight` を `2` 以上にする**: `1` が圧勝（`2` で `-1.5pt`、`3` で `-6.0pt` 悪化）。
- **`--ppmi-window` を `4` に広げる**: `2` の方が全項目で高精度かつ高速。
- **`--rank-penalty`（`100 / 150 / 200`）の探索**: `priority_gap_weight=1` 下では全条件で同一スコアとなり影響なし。
- **`cooc-counter` に `-j 16` や過大な `--max-entries`（`4M` 等）を指定する**: 8 コア 16 スレッド / L3 16MB 環境では SMT 競合で速度が大幅低下する（`-j 8` / `2M` が最速）。
- **旧 `eval/benchmark.tsv` での検証**: Git から削除済み。今後は `ajimee-bench`（200 件）＋ `scripts/bench_zenz_random.py --count 3000 --beam 4` を使用。
- **ひらがな優先ロジックへの大規模手動ルール追加**: 現在の主な誤りは固有名詞・同音異義語・数字表記差であり、個別ルール追加は副作用リスクが高いため不要。

---

## 📝 6. 直近の更新履歴 (2027-01-02)

- **GitHub Releases 準備 & `artifacts/` 統一**:
  - 各ビルドツール・スクリプト（`span-dict-builder`, `reranker-sqlite-builder`, `ajimee-bench`, `skk-dict-builder`, `span-dict-dump`, `scripts/*.py`）のデフォルト入出力先を `output/` → `artifacts/` に変更し、`.gitignore` に `/artifacts/*` を追加。
  - [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) に配布ライセンス方針（CC BY-SA 4.0）と `zenz` コーパス（`train_llm-jp-corpus-v3.jsonl` / `train_wikipedia.jsonl`）のライセンス内訳を追記し、[docs/release_notes_template.md](docs/release_notes_template.md) を作成。
- **`きごう` 候補の修正 (`src/bin/span-dict-builder.rs`)**:
  - 読み `きごう` に対して `BaseRole::Symbol` のエントリ（1 文字記号・`(笑)` 等）のみを除外し、`記号`（priority 10000）・`揮毫`（priority 9487）などの一般名詞が上位に入るよう修正、`artifacts/span_dict.db` を再生成済み。
- **ChromeOS リポジトリ整理 & WASM 更新**:
  - 二重管理解消のため `chromeos-ext/` を削除し、独立リポジトリ `japanese-ime-for-chromeos` での運用に一本化（[docs/chromeos_workflow.md](docs/chromeos_workflow.md)）。
  - `wasm/src/lib.rs` に `config/engine_config.json` 準拠パラメーター（`CONTEXT_WINDOW=4`, `PATH_PPMI_WEIGHT=3.0`, `RANK_PENALTY=350.0`, `PRIORITY_GAP_WEIGHT=1.0`, `MAX_RERANK_CANDIDATES=8`）を反映済み。
