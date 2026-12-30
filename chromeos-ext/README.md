# ChromeOS IME Extension Skeleton

`SpanExpandEngineWasm`（Stage 1〜3）と `sql.js` を `chrome.input.ime` (Manifest V3) に接続するための拡張機能テンプレートです。

## 配置が必要なアセット

以下のファイルを `chromeos-ext/` 配下に配置してください。

1. `chromeos-ext/pkg/` (**同期済み**):
   - 最新の `wasm/pkg/`（`japanese_ime_wasm_bg.wasm` 約 258 KB）をコピー済み
2. `chromeos-ext/assets/`:
   - `kana_seg_v3_conv1d.bin`
   - `span_dict.db`（Schema v5）
   - `reranker_dict.db`（Mode B 3 ソース）
3. `chromeos-ext/vendor/`:
   - `sql.js` の `sql-wasm.js` および `sql-wasm.wasm`

## ChromeOS での読み込み手順

1. `chrome://extensions` を開く
2. 右上の「デベロッパーモード」を有効化
3. 「パッケージ化されていない拡張機能を読み込む」から `chromeos-ext/` を選択
4. ChromeOS 設定 → デバイス → キーボードと入力 → 入力方法から「Japanese IME (WASM)」を有効化

## 今後の実装項目

- ローマ字 → ひらがな変換テーブルの追加（`service_worker.js`）
- `sql_adapter.js` のテーブル名／カラム名を実際の `span_dict.db` / `reranker_dict.db` スキーマと完全一致させる
- 候補選択・文節伸縮（左・右矢印キー）・ユーザー学習 DB（IndexedDB）の実装
