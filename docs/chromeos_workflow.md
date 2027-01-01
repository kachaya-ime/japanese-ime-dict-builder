# ChromeOS 向け開発・運用ワークフロー

## 1. リポジトリの役割分担

| リポジトリ | 役割 | 主な管理対象 |
| :--- | :--- | :--- |
| **`japanese-ime-dict-builder`** | 辞書・モデル・WASM コア（生成元） | `src/`, `scripts/`, `config/engine_config.json`, `wasm/`, `artifacts/` |
| **`japanese-ime-for-chromeos`** | ChromeOS 拡張機能（UI・配布側） | `manifest.json`, `service_worker.js`, `options.*`, `dict.*`, `romaji.js`, `user_dict.js`, `pkg/`, `assets/`, `vendor/` |

## 2. 作業環境の使い分け

- **Windows（メインビルド機）**: 辞書 DB（`span_dict.db`, `reranker_dict.db`）の再生成、1D-CNN モデルの学習、WASM リビルド
- **ChromeOS / ChromeOS Flex（実機検証機）**: 拡張機能の読み込み・動作確認。Linux 開発環境（Crostini）が有効であれば WASM の改善・リビルドもそのまま可能

## 3. WASM を更新して反映する手順

### Windows (PowerShell)
```powershell
cd d:\japanese-ime-dict-builder\wasm
wasm-pack build --target web --out-dir D:\japanese-ime-for-chromeos\pkg
cd d:\japanese-ime-for-chromeos
git add pkg; git commit -m "chore: rebuild wasm"; git push
```

> ※ Windows PowerShell 5.1 では `&&` が使えないため、`;` で区切って実行します。

### ChromeOS / ChromeOS Flex (Linux 環境)
```bash
cd ~/japanese-ime-for-chromeos
git pull origin main
```

（Linux 環境上で直接 WASM をリビルドする場合）
```bash
cd ~/japanese-ime-dict-builder/wasm
wasm-pack build --target web --out-dir ~/japanese-ime-for-chromeos/pkg
```

## 4. 辞書 DB・モデルアセットを反映する手順

`japanese-ime-dict-builder/artifacts/`（または GitHub Releases）から以下 3 ファイルを `japanese-ime-for-chromeos/assets/` へコピーします。

- `kana_seg_v3_conv1d.bin`
- `span_dict.db`
- `reranker_dict.db`

`japanese-ime-for-chromeos/vendor/` には `sql.js` の `sql-wasm.mjs` および `sql-wasm.wasm` を配置します。

## 5. ChromeOS 実機で拡張機能を更新・確認する

1. `chrome://extensions` を開く
2. 右上の「デベロッパーモード」を有効化
3. 初回は「パッケージ化されていない拡張機能を読み込む」から `japanese-ime-for-chromeos/` を選択（2 回目以降はカードの **更新（↻）ボタン** を押す）
4. ChromeOS **設定 → デバイス → キーボードと入力 → 入力方法** で「Japanese IME (WASM)」が有効であることを確認する
