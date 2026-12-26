# SKK 辞書（`SKK-JISYO.sudachi.utf8` / `skk_dict.db`）利用ガイド

このドキュメントは、`skk-dict-builder` で `output/span_dict.db` から生成される **SKK テキスト辞書** および **SKK SQLite DB** の生成方法・ファイル仕様・スキーマ・検索・変換実装のガイドです。

---

## 1. 出力ファイル一覧と動作要件

`skk-dict-builder` を既定設定で実行すると、以下の 4 ファイルが 1 パスで生成されます。

| ファイル | 役割 |
| --- | --- |
| `SKK-JISYO.sudachi.utf8` | UTF-8 / LF 形式の標準 SKK テキスト辞書 |
| `output/skk_dict.db` | 展開済みの SQLite 3 SKK 辞書 DB 本体（読み取り専用で利用） |
| `output/skk_dict.db.gz` | アプリ同梱・配信用の gzip 圧縮版 |
| `output/skk_dict.sha256.txt` | **展開後 `skk_dict.db`** の SHA-256 ハッシュ（64 桁 16 進数＋改行） |

### フォーマット特性・動作要件
- **テキスト辞書**: UTF-8（BOM なし）、改行コード LF（`\n`）
  - `;; okuri-ari entries.` は見出し語の **降順**
  - `;; okuri-nasi entries.` は見出し語の **昇順**
- **SQLite DB**:
  - **SQLite 3.8.2 以降**（`WITHOUT ROWID` テーブルを使用。独自拡張なし）
  - **ページサイズ**: 4096 バイト（`VACUUM` + `ANALYZE` 済み）
  - **スキーマバージョン**: `PRAGMA user_version = 1`（および `meta` テーブルの `schema_version = "1"`）

### SQLite DB の推奨インストール・更新フロー
1. アプリ側に保存済みのハッシュと `skk_dict.sha256.txt` を比較し、一致していれば既存の `skk_dict.db` をそのまま開く。
2. 未展開またはハッシュが異なる場合、`skk_dict.db.gz` を一時ファイル（例: `skk_dict.db.tmp`）へ展開しながら SHA-256 を検証する。
3. 展開完了後に一時ファイルを `skk_dict.db` へアトミックリネームし、読み取り専用で開く。

---

## 2. 辞書の生成方法（`skk-dict-builder`）

### 基本コマンド

```powershell
# 既定設定（テキスト辞書 + SQLite DB + .gz + .sha256.txt をすべて生成）
.\target\release\skk-dict-builder.exe --db output\span_dict.db

# 1 見出し最大 20 候補のコンパクト版を生成
.\target\release\skk-dict-builder.exe --db output\span_dict.db --max-candidates 20

# SQLite DB のみ生成（-o に .db / .sqlite / .sqlite3 を指定すると DB のみ出力）
.\target\release\skk-dict-builder.exe --db output\span_dict.db -o output/skk_dict.db

# テキスト辞書のみ生成
.\target\release\skk-dict-builder.exe --db output\span_dict.db --no-db -o SKK-JISYO.sudachi.utf8
```

### 主なオプション

| オプション | 既定値 | 説明 |
| --- | --- | --- |
| `--db <PATH>` | `output/span_dict.db` 指定推奨 | 入力 SQLite IME 辞書 DB（`span_dict.db` Schema v5 対応） |
| `-o, --out <PATH>` | `SKK-JISYO.sudachi.utf8` | テキスト辞書出力先（拡張子が `.db`/`.sqlite`/`.sqlite3` の場合は DB のみ出力） |
| `--out-db <PATH>` | `output/skk_dict.db` | SQLite DB 出力先 |
| `--no-text` | `false` | テキスト辞書を出力しない |
| `--no-db` | `false` | SQLite DB を出力しない |
| `--no-gzip` | `false` | `.db.gz` の生成を無効化 |
| `--no-sha256` | `false` | `.sha256.txt` の生成を無効化 |
| `--no-vacuum` | `false` | SQLite DB 生成時の `VACUUM` をスキップ |
| `--max-cost <COST>` | 無制限 | 指定生起コストを超えるノードを除外（未出現語除外は `14999`） |
| `--max-candidates <N>` | 無制限 | 1 見出し語あたりの最大候補数 |
| `--rank-penalty <N>` | `300` | 候補スコア算出時の順位ペナルティ（`score = cost + rank * rank_penalty`） |
| `--exclude-symbols` | `false` | 記号・補助記号（絵文字等）を除外 |
| `--exclude-proper-nouns` | `false` | 固有名詞を除外 |
| `--include-aux` | `false` | 助詞・助動詞・文語助動詞も含める |
| `--no-affix-markers` | `false` | 接頭辞 `読み>`・接尾辞 `>読み` の `>` マーカーを付けない |
| `--no-num-entries` | `false` | 数詞・助数詞・数値接頭辞からの `#` 数値変換エントリを生成しない |
| `--include-same-kana` | `false` | 読みと同一のかな（ひらがな・カタカナ）のみの候補も残す |
| `--annotate-pos` | `false` | 各候補に `;品詞` アノテーションを付与 |
| `--pos-filter <STR>` | なし | 指定部分文字列を含む品詞のみ対象 |

---

## 3. 既存の SKK IME でテキスト辞書を使う

生成された `SKK-JISYO.sudachi.utf8` は標準の SKK 辞書形式（UTF-8）なので、UTF-8 辞書に対応した各種 SKK 実装にそのまま登録できます。

- **CorvusSKK（Windows）**: 設定 →「辞書」から `SKK-JISYO.sudachi.utf8` を追加（UTF-8 自動判定）。
- **macSKK / AquaSKK（macOS）**: 辞書設定に `SKK-JISYO.sudachi.utf8` を追加し、文字コードを UTF-8 に指定。
- **fcitx5-skk / ibus-skk（Linux）**: 辞書リストへ UTF-8 辞書として登録（例: `encoding=UTF-8`）。
- **DDSKK（Emacs）**: `skk-extra-jisyo-file-list` に `(cons "/path/to/SKK-JISYO.sudachi.utf8" 'utf-8)` として追加。

> [!NOTE]
> 読みをそのままカタカナにするだけの候補（例: `あめ /アメ/`, `にほん /ニホン/`）は、SKK の `q` キーで直接カタカナ変換できるため既定で除外しています。必要に応じて `--include-same-kana` で含めることができます。

---

## 4. SQLite DB（`skk_dict.db`）のスキーマと検索方法

### DDL

```sql
-- PRAGMA user_version = 1

CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE skk_entries (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
) WITHOUT ROWID;
```

### `meta` テーブルのキー

| `key` | 内容 |
| --- | --- |
| `schema_version` | スキーマバージョン（現在 `"1"`） |
| `okuri_ari_entries` | 送りあり見出し語数 |
| `okuri_ari_candidates` | 送りあり総候補数 |
| `okuri_nasi_entries` | 送りなし見出し語数 |
| `okuri_nasi_candidates` | 送りなし総候補数 |
| `total_entries` | `skk_entries` の総行数 |

### クエリ例

送りあり（末尾が ASCII 小文字 `a`〜`z`）と送りなし（ひらがな・`#`・`>`）はキー空間が重複しないため、すべて単一テーブル `skk_entries` から直接検索できます。

```sql
-- 1. 完全一致検索（通常変換・送りあり変換・数値変換すべて同じクエリ）
SELECT value FROM skk_entries WHERE key = ?1;

-- 例:
--   key = 'かんじ'  -> '/感じ/漢字/幹事/.../'
--   key = 'かk'     -> '/掛/賭/懸/架/書/欠/.../'
--   key = 'かi'     -> '/書/欠/嗅/掻/.../'
--   key = '#こ'     -> '/#0個/#3個/#1個/#0戸/#3戸/#1戸/'
--   key = 'だい>'   -> '/第/大/代/'
--   key = '>しゃ'   -> '/社/者/車/.../'

-- 2. 前方一致補完（SKK 動的補完・Tab 補完向け）
-- WITHOUT ROWID の PRIMARY KEY (key) によるレンジスキャンが効きます
SELECT key, value
FROM skk_entries
WHERE key >= ?1 AND key < ?2
LIMIT 20;
-- 例: 'にほん' で始まる見出しを探す場合
--   ?1 = 'にほん', ?2 = 'にほわ'（末尾文字のコードポイント + 1）
```

---

## 5. 見出し語・候補フォーマットの仕様（IME 実装者向け）

### 5.1 送りありエントリ

- **キー形式**: `<語幹の読み（ひらがな）><送りキー（ASCII 小文字 1 文字）>`
- 動詞・形容詞の全活用形から末尾の連続ひらがなを送り仮名として分離し、先頭 1 文字を SKK 標準ローマ字キーへ変換しています。
  - 例: `書く` → `かk /書/`、`書い` → `かi /書/`、`食べる` → `たb /食/`、`美しい` → `うつくs /美/`
  - 促音便 `っ` → `t`（例: `行っ` → `いt /行/`）
  - 撥音便 `ん` → `n`（例: `読ん` → `よn /読/`）
  - `し` → `s`、`ち`/`つ` → `t`、`ふ` → `h`、`じ` → `z`、`ぢ`/`づ` → `d`

### 5.2 接頭辞・接尾辞エントリ

既定（`affix_markers = true`）では SKK の接辞入力規約に従って `>` マーカーが付与されます。

- **接頭辞**: `<読み>>`（例: `だい> /第/大/代/`）
- **接尾辞（名詞的・形状詞的）**: `><読み>`（例: `>しゃ /社/者/.../`）

### 5.3 数値変換（`#`）エントリ

入力文字列中の連続するアラビア数字（`0-9`）を `#` に置換したキーで `skk_entries` を検索し、得られた候補中の `#0`〜`#8` を元の数字へ展開します。

| 変換コード | 変換結果の例（入力 `1234`） | 用途 |
| --- | --- | --- |
| `#0` | `1234` | 半角アラビア数字そのまま |
| `#1` | `１２３４` | 全角アラビア数字 |
| `#2` | `一二三四` | 漢数字（位取りなし） |
| `#3` | `千二百三十四` | 漢数字（位取りあり） |
| `#5` | `壱阡弐陌参拾四` | 大字（法的・領収書表記） |
| `#8` | `1,234` | 3 桁カンマ区切り |

生成される代表例:
- 数値単体: `#` → `/#1/#3/#2/#8/#5/`
- 助数詞・位取り数詞:
  - 漢字・和語系: `#こ` → `/#0個/#3個/#1個/.../`、`#まん` → `/#0万/#0萬/#3万/.../`
  - カタカナ単位: `#いんち` → `/#0インチ/#1インチ/`
  - ASCII 単位: `#えふぴーえす` → `/#0fps/`
- 数値接頭辞: `だい#` → `/第#0/第#3/第#1/`、`やく#` → `/約#0/約#3/約#1/`

### 5.4 `value` 文字列のパース手順

`value` は常に `/` で始まり `/` で終わる文字列（例: `"/感じ/漢字/幹事/"`）です。

1. 先頭と末尾の `/` を取り除き、`/` で分割する。
2. 各要素に `;` が含まれる場合、最初の `;` より前を候補本体、後ろをアノテーション（`--annotate-pos` 有効時等）として分離する。
3. 候補本体が `(concat "...")` で囲まれている場合、内側の文字列リテラルをアンエスケープする:
   - `\057` → `/`
   - `\073` → `;`
   - `\"` → `"`
   - `\\` → `\`

候補はコーパス頻度に基づくスコア（`cost + rank * rank_penalty`）の昇順に並んでいるため、配列の先頭からそのままユーザーへ提示できます。
