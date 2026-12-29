# japanese-ime-dict-builder プロジェクト 引き継ぎサマリー（次回チャット用）

本ドキュメントは、新しいチャットセッションで次世代AIアシスタントまたは開発者が、本辞書・モデル構築ツール群の現状・最新ベンチマーク数値・今後の開発方針を即座に把握できるようにまとめた引き継ぎ文書です。

---

## 🏗️ 1. 現状のツールチェーン & アーキテクチャ

標準のオープンソースツールチェーン（PyTorch, DirectML GPU, SudachiPy, Rust CLI）のみで完全に完結・動作するポータブルな設計です。旧 `bilstm_*` モジュールなどの不要ファイルはクリーンアップ済みです。

- **かな分割モデル学習**: `scripts/train_kana_seg.py` (4層 1D-CNN + LayerNorm, DirectML GPU 加速対応) ➔ `output/kana_seg_v3_conv1d.bin` (574.6 KB INT8)
- **スパン表記拡張辞書ビルド**: `src/bin/span-dict-builder.rs` ➔ `output/span_dict.db` (Schema v5)
- **共起リランカー DB ビルド**: `src/bin/reranker-sqlite-builder.rs` ➔ `output/reranker_dict.db` (Mode B 3ソース)
- **高速ベンチマーク CLI**: `src/bin/ajimee-bench.rs` (`--grid-search` 対応)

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
