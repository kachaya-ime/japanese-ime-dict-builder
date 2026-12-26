# Android (Kotlin) 3 段階 IME エンジン引き継ぎドキュメント（v15）

このドキュメントは、**3 段階「スパン展開 ＋ PPMI リランキング方式（Seg-Expand-Rerank）」** を、Android（Pure Kotlin・`minSdk 25+`・JNI / 外部ライブラリ不使用）へ組み込むためのガイドです。

---

## 1. ファイル構成（`kotlin/`）

コアエンジンは `android.*` に直接依存しない Pure Kotlin で実装されており、SQLite 接続のみ薄いインターフェース（`SqliteConnection` / `SqliteCursor`）で抽象化しています。

| ファイル | パッケージ | 役割 |
| :--- | :--- | :--- |
| [BilstmSegmenter.kt](../kotlin/BilstmSegmenter.kt) | `ime.segmenter` | Stage (1): `BSEG` v1/v2 INT8 読み込み・1 パス BMES ＋ `BaseRole`（27 クラス）推論・`decodeSpansFromLogProbs` |
| [SqliteAdapter.kt](../kotlin/SqliteAdapter.kt) | `ime.engine` | プラットフォーム非依存の SQLite 読み取りインターフェース（Android `SQLiteDatabase` / JVM JDBC 共用） |
| [ImeModels.kt](../kotlin/ImeModels.kt) | `ime.engine` | `BaseRole`（27 クラス）・`RoleFlag`（6bit + 2bit）・`ConversionSegment`・`ConversionResult`・`EngineConfig`・`DecoderStyleRules` |
| [PpmiUtils.kt](../kotlin/PpmiUtils.kt) | `ime.engine` | 共起品詞分類・日本語表記判定・格フレーム／バイグラム／トライグラムキー生成（Rust `src/ppmi.rs` と一致） |
| [NumeralConverter.kt](../kotlin/NumeralConverter.kt) | `ime.engine` | 動的複合数詞解析（`さんびゃく`→`300`）・漢数字変換・連続数詞正規化（Rust `src/numeral.rs` と一致） |
| [Rewriter.kt](../kotlin/Rewriter.kt) | `ime.engine` | Top-1 同音インターリーブ・数値/日付時刻短縮・中黒カタカナ人名救済・記号／カタカナ変換（Rust `src/rewriter.rs` と一致） |
| [PpmiReranker.kt](../kotlin/PpmiReranker.kt) | `ime.engine` | Stage (3): Mode B ハイブリッド DB リランカー・動的 `BaseRole` 遷移 PMI（`meta.role_trans_pmi`, 既定重み `40`）・左文脈抽出・前方ビーム探索・常駐キャッシュ |
| [SpanExpandEngine.kt](../kotlin/SpanExpandEngine.kt) | `ime.engine` | Stage (1)〜(3) 統合エンジン（`span_dict.db` Schema v5 展開 ＋ `BaseRole` 加算 ＋ 数詞正規化 ＋ PPMI ＋ Rewriter） |
| [AndroidImeSupport.kt](../kotlin/AndroidImeSupport.kt) | `ime.engine.android` | `AndroidSqliteConnection`・`ImeAssetInstaller`（gzip アトミック展開）・`AndroidSpanExpandIme` ファサード |

---

## 2. 配布アセット配置（`app/src/main/assets/`）

以下の 3 ファイルを配置します（SQLite DB は `.gz` 圧縮推奨。任意で `.sha256.txt` を置くと更新時のみ自動再展開されます）。

| アセット名 | 生成元（`output/`） | 目安サイズ（展開前 / 展開後） |
| :--- | :--- | :--- |
| `bilstm_seg_v2_2l_3src.bin` | `scripts/train_bilstm_seg.py` | 約 339.8 KB（そのまま `InputStream` で読み込み） |
| `span_dict.db.gz` | `span-dict-builder` (`SCHEMA_VERSION = 5`) | 展開後 約 77.7 MB（629,669 読み / 1,164,852 候補） |
| `reranker_dict_modeb_3src.db.gz` | `reranker-sqlite-builder`（Mode B 3 ソース） | 展開後 約 58.1 MB（456,663 語 / 3,971,748 ペア） |

---

## 3. Android での利用例

```kotlin
import ime.engine.EngineConfig
import ime.engine.android.AndroidSpanExpandIme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

// 1. 初期化（必ずバックグラウンドスレッドで実行）
val ime = withContext(Dispatchers.IO) {
    AndroidSpanExpandIme.openFromAssets(
        context = applicationContext,
        // 標準推奨: surfaceBeamWidth = 4（高速モードは 0）
        engineConfig = EngineConfig(surfaceBeamWidth = 4),
        roleWeight = 100.0,
    )
}

// 2. 変換実行（カーソル直前のテキストを渡すと左文脈を自動抽出）
val results = withContext(Dispatchers.IO) {
    val beforeCursor = currentInputConnection?.getTextBeforeCursor(64, 0)?.toString().orEmpty()
    ime.convert(
        hiraganaInput = "くるまをみる",
        textBeforeCursor = beforeCursor,
        nBest = 10,
    )
}
val topSurface = results.firstOrNull()?.topConversion()

// 3. サービス終了時にクローズ
ime.close()
```

---

## 4. SQLite スキーマ仕様

### Stage (2) `span_dict.db`（`PRAGMA user_version = 5`）

```sql
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE span_readings (
    reading    TEXT PRIMARY KEY,
    unigram_lp REAL NOT NULL
) WITHOUT ROWID;

CREATE TABLE span_candidates (
    reading   TEXT    NOT NULL,
    rank      INTEGER NOT NULL,
    surface   TEXT    NOT NULL,
    priority  INTEGER NOT NULL,
    role_flag INTEGER NOT NULL, -- 下位 6 bit: BaseRole (0..26), bit 6: ATTR_PREFER_KANA, bit 7: ATTR_USER_LEARNED
    role_mask INTEGER NOT NULL DEFAULT 0, -- 64-bit ビットマスク
    base_form TEXT    NOT NULL DEFAULT '',
    PRIMARY KEY (reading, rank)
) WITHOUT ROWID;
```

### Stage (3) `reranker_dict_modeb_3src.db`（v2 スキーマ）

```sql
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE vocab (
    id INTEGER PRIMARY KEY,
    w  TEXT NOT NULL UNIQUE
);

CREATE TABLE rerank_scores (
    id1   INTEGER NOT NULL,
    id2   INTEGER NOT NULL,
    score INTEGER NOT NULL,
    PRIMARY KEY (id1, id2)
) WITHOUT ROWID;
```

---

## 5. ユーザー学習の即時反映方針

- システム辞書の初期 `priority` は上限 **`Candidate.MAX_DICT_PRIORITY = 10_000L`**（対数頻度比）。
- ユーザー確定履歴・ユーザー辞書には `priority >= Candidate.MIN_LEARNED_PRIORITY`（`10_001L` 以上、例: UNIX タイムスタンプ）と `RoleFlag.ATTR_USER_LEARNED`（`0x80`）を付与します。
- `PpmiReranker` は先頭候補が `priority > 10_000L` のセグメントを自動保護し、システム辞書側の統計スコアで上書きしません。

---

## 6. Android 実機ベンチマーク結果（`AJIMEE-Bench / JWTD_v2 v1`, 200 問）

- **測定端末**: Unihertz Titan 2（`arm64-v8a`, Android API 37）
- **構成**: Pure Kotlin 全 9 ファイル（JNI 不使用）・27 クラス `BSEG` v2（339.8 KB）＋ `span_dict.db`（82.5 MB）＋ `reranker_dict_modeb_3src.db`（50.7 MB, 27×27 `role_trans_pmi` 格納済み）・1 スレッド・`--use-context`（末尾 128 文字 / 最大 16 内容語、`role_trans_w=40`, `left_topic_w=75`）
- **起動ロード時間**: **40.1 ms**（モデル＋DB 2 本の初期化合計）

| 構成 | 件数 | Acc@1 | Acc@5 | Acc@10 | CandOracle@10 | CER (Micro) | CER (Macro) | 平均時間 (P50 / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`beam=4`（推奨・標準）** | 200 | **58.00% (116)** | **73.50% (147)** | **75.00% (150)** | **98.00% (196)** | **4.92%** *(209/4249)* | **5.92%** | **18.57 ms** (15.04 / 45.03 ms) |
| ├ No Context | 100 | **59.00% (59)** | 74.00% (74) | 77.00% (77) | 98.00% (98) | **4.03%** *(89/2210)* | 4.71% | 17.37 ms (15.21 / 40.46 ms) |
| └ With Context | 100 | **57.00% (57)** | 73.00% (73) | 73.00% (73) | 98.00% (98) | **5.89%** *(120/2039)* | 7.14% | 19.78 ms (14.66 / 50.54 ms) |
| **`beam=0`（高速モード）** | 200 | 55.00% (110) | 73.00% (146) | 76.50% (153) | 98.00% (196) | 5.03% *(214/4251)* | 6.15% | **17.25 ms** (13.85 / 41.15 ms) |

※ `beam=0` と `beam=4` の速度差は **+1.32 ms** に留まる一方、`beam=4` では 27×27 遷移テーブルと長距離トピック共起が効き **Acc@1 が +3.00pt 向上**するため、実機でも `surfaceBeamWidth = 4` を標準推奨としています。

### Cycle 1〜32 同期状況（2026-12-27 時点）
- [NumeralConverter.kt](../kotlin/NumeralConverter.kt) および [SpanExpandEngine.kt](../kotlin/SpanExpandEngine.kt) は Rust 版（[src/numeral.rs](../src/numeral.rs) / [src/span_dict.rs](../src/span_dict.rs)）の Cycle 32 までの全修正と **1:1 同期済み**です。
- `japaneseIME` 実機組み込みからのフィードバックも反映済みです：
  - [AndroidImeSupport.kt](../kotlin/AndroidImeSupport.kt): AAPT2 による `.gz` アセット自動展開・拡張子除去に対応した `openAssetStream()` フォールバックを追加。
  - [SpanExpandEngine.kt](../kotlin/SpanExpandEngine.kt): 単一読み辞書参照用の `lookupSurfacesForReading()` および `(reading, surface)` のロール取得用 `lookupRoleCode()` を追加。
- 最新 PC Rust 版ベンチマーク（`beam=4`, `--use-context`）: `AJIMEE-Bench` **58.50%** (117/200) / `eval/benchmark.tsv` **88.00%** (MinCER 0.0200) / `zenz_dev_1000_s42` **54.00%** (WithCtx 60.80%)。
- 最新の `output/span_dict.db`（77.7 MB）と `kotlin/*.kt` を差し替えるだけで Android 側へそのまま反映できます（スキーマ変更なし）。
