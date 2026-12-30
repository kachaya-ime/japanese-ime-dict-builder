# japanese-ime-wasm (ChromeOS 移植)

Rust 実装の 3 段階日本語 IME エンジンを WebAssembly (`wasm32-unknown-unknown`) へ移植するクレートです。

## 現在の実装状況

- **Stage (1) `KanaSegmenter` (1D-CNN INT8, `BCNV` v2)**: `src/kana_seg.rs` をそのまま再利用し、`wasm-bindgen` 経由で `KanaSegmenterWasm` を公開済み。
- **Stage (2) / Stage (3)**:
  - ルートクレートの `rusqlite (bundled)` / `parquet` / `sudachi` 等は WASM 非対応のため、本クレートは独立させています。
  - 次のステップとして、`kotlin/SqliteAdapter.kt` と同じ方針で JS 側 SQLite (`sql.js` / SQLite WASM / IndexedDB) をバックエンドにするトレイトを定義し、`numeral.rs` / `rewriter.rs` / `ppmi.rs` / `SpanExpandEngine` を順次接続します。

## ビルド手順

1. `wasm32-unknown-unknown` ターゲットを追加します:
   ```powershell
   rustup target add wasm32-unknown-unknown
   ```
2. `wasm-pack` をインストールします（未導入の場合）:
   ```powershell
   cargo install wasm-pack
   ```
3. `wasm/` ディレクトリでビルドします:
   ```powershell
   cd wasm
   wasm-pack build --target web --release
   ```

## JS 側からの利用例

```js
import init, { KanaSegmenterWasm } from './pkg/japanese_ime_wasm.js';

await init();
const bin = await fetch('/assets/kana_seg_v3_conv1d.bin').then(r => r.arrayBuffer());
const segmenter = new KanaSegmenterWasm(new Uint8Array(bin));
const resultJson = segmenter.score_chars_with_roles_json('きょうはいいてんきですね');
console.log(JSON.parse(resultJson));
```
