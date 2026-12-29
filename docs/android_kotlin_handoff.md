# Android (Kotlin) 3 段階 IME エンジン引き継ぎドキュメント（v17）

このドキュメントは、**3 段階「スパン展開 ＋ PPMI リランキング方式（Seg-Expand-Rerank）」** を、Android（Pure Kotlin・`minSdk 25+`・JNI / 外部ライブラリ不使用）へ組み込むためのガイドです。

---

## 1. ファイル構成（`kotlin/`）

コアエンジンは `android.*` に直接依存しない Pure Kotlin で実装されており、SQLite 接続のみ薄いインターフェース（`SqliteConnection` / `SqliteCursor`）で抽象化しています。旧 `bilstm` 命名や旧パッケージ `ime/` などの不要コードは整理・削除済みです。

| ファイル | パッケージ | 役割 |
| :--- | :--- | :--- |
| [KanaSegmenter.kt](../kotlin/KanaSegmenter.kt) | `ime.segmenter` | Stage (1): `BCNV` v2 INT8 読み込み・1 パス BMES ＋ `BaseRole`（全 32 クラス）推論・`decodeSpansFromLogProbs` |
| [SqliteAdapter.kt](../kotlin/SqliteAdapter.kt) | `ime.engine` | プラットフォーム非依存の SQLite 読み取りインターフェース（Android `SQLiteDatabase` / JVM JDBC 共用） |
| [ImeModels.kt](../kotlin/ImeModels.kt) | `ime.engine` | `BaseRole`（全 32 クラス）・`RoleFlag`（6bit + 2bit）・`ConversionSegment`・`ConversionResult`・`EngineConfig` |
| [PpmiUtils.kt](../kotlin/PpmiUtils.kt) | `ime.engine` | 共起品詞分類・日本語表記判定・格フレーム／バイグラム／トライグラムキー生成（Rust `src/ppmi.rs` と一致） |
| [NumeralConverter.kt](../kotlin/NumeralConverter.kt) | `ime.engine` | 動的複合数詞解析（`さんびゃく`→`300`）・漢数字変換・連続数詞正規化（Rust `src/numeral.rs` と一致） |
| [Rewriter.kt](../kotlin/Rewriter.kt) | `ime.engine` | Top-1 同音インターリーブ・数値/日付時刻短縮・中黒カタカナ人名救済・記号／カタカナ変換（Rust `src/rewriter.rs` と一致） |
| [PpmiReranker.kt](../kotlin/PpmiReranker.kt) | `ime.engine` | Stage (3): Mode B ハイブリッド DB リランカー・動的 `BaseRole` 遷移 PMI・左文脈抽出・前方ビーム探索 |
| [SpanExpandEngine.kt](../kotlin/SpanExpandEngine.kt) | `ime.engine` | Stage (1)〜(3) 統合エンジン（`span_dict.db` Schema v5 展開 ＋ `priority` 降順タイブレーク ＋ PPMI ＋ Rewriter） |
| [AndroidImeSupport.kt](../kotlin/AndroidImeSupport.kt) | `ime.engine.android` | `AndroidSqliteConnection`・`ImeAssetInstaller`（gzip アトミック展開）・`AndroidSpanExpandIme` ファサード |

---

## 2. 配布アセット配置（`app/src/main/assets/`）

以下の 3 ファイルを配置します（SQLite DB は `.gz` 圧縮推奨。任意で `.sha256.txt` を置くと更新時のみ自動再展開されます）。

| アセット名 | 生成元（`output/`） | 目安サイズ（展開前 / 展開後） |
| :--- | :--- | :--- |
| `kana_seg_v3_conv1d.bin` | `scripts/train_kana_seg.py` | 約 574.6 KB（そのまま `InputStream` で読み込み） |
| `span_dict.db.gz` | `span-dict-builder` (`SCHEMA_VERSION = 5`) | 展開後 約 77.7 MB（629,669 読み / 1,164,852 候補） |
| `reranker_dict.db.gz` | `reranker-sqlite-builder`（Mode B 3 ソース） | 展開後 約 89.05 MB（544,979 語 / 4,310,860 ペア） |

---

## 3. 今後の精度改善における 3 大軸方針

1. **共起辞書 (`reranker_dict.db`) のコーパス拡張 & 高品質化**:
   - Web テキストコーパスからの 2-gram, 3-gram, 複合名詞キー (`compound_surfaces`) 集計ペア数の拡張（600万〜800万ペア化）。
2. **全体統計に基づくリランカーパラメータ構造的最適化**:
   - アドホックな手動個別の修正は厳禁。`ajimee-bench` 全体スコア最大化パラメータの自動最適化を徹底。
3. **かな分割モデル (`KanaSegmenter` 1D-CNN) のデータ拡張 & 再学習**:
   - 200万文規模 TSV ＋ 16文字コンテキスト長での DirectML GPU 再学習。
