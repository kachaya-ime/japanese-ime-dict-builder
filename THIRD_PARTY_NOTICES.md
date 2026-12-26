# Third-Party Notices and Licenses

このリポジトリおよび生成される IME 辞書 DB・モデル（`span_dict.db`, `reranker_dict_modeb_3src.db`, `bilstm_seg_v2_2l_3src.bin`, `skk_dict.db`）は、以下のサードパーティ製辞書・コーパス・オープンソースソフトウェアを使用しています。

---

## 1. 辞書・コーパス素材

| 名称 | 用途・対象ファイル | 権利者 / 提供元 | ライセンス |
| --- | --- | --- | --- |
| **Sudachi / SudachiDict** | 形態素解析および見出し・読み・表記の取り込み（`system.dic`） | Works Applications Co., Ltd. | **Apache License 2.0** |
| **Wikipedia 日本語版 (`jawiki`)** | 出現頻度・共起頻度・分割学習用コーパス | Wikimedia Foundation / Wikipedia contributors | **CC BY-SA 4.0** / GFDL |
| **FineWeb-2-Edu-Japanese (`hotchpotch/fineweb-2-edu-japanese`)** | 出現頻度・共起頻度・分割学習用コーパス（[Hugging Face](https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese)） | hotchpotch（元データ: HuggingFaceFW/FineWeb-2 / Common Crawl） | **ODC-BY v1.0**（および Common Crawl Terms of Use） |

### Sudachi / SudachiDict（Apache License 2.0）
- Sudachi（`sudachi.rs`）および SudachiDict は Works Applications Co., Ltd. により [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) の下で配布されています。
- `span-dict-builder` で SudachiDict の登録語（見出し・読み・表記）を取り込んで生成した `span_dict.db`（および `.db.gz`）を再配布する場合は、SudachiDict の著作権表示・ライセンス表示をアプリまたは配布物のドキュメントに含めてください。

---

## 2. アプリ側でのクレジット表記例（`span_dict.db` / `reranker_dict_modeb_3src.db` 配布時）

Android 等のアプリに `span_dict.db` / `reranker_dict_modeb_3src.db`（`.db.gz`）を同梱・配布する場合、アプリ内のライセンス表示画面等に以下を記載することを推奨します。

```text
This application uses a Japanese IME dictionary built from:
- Sudachi / SudachiDict (Apache License 2.0, Copyright Works Applications Co., Ltd.)
- Word frequency and co-occurrence statistics derived from:
  - Japanese Wikipedia (CC BY-SA 4.0)
  - FineWeb-2-Edu-Japanese (hotchpotch/fineweb-2-edu-japanese, ODC-BY v1.0, https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese)
```

---

## 3. Rust 依存クレート（直接依存）

| クレート | バージョン | ライセンス | リポジトリ |
| --- | --- | --- | --- |
| `anyhow` | 1.0.105 | MIT OR Apache-2.0 | https://github.com/dtolnay/anyhow |
| `bzip2` | 0.6.1 | MIT OR Apache-2.0 | https://github.com/trifectatechfoundation/bzip2-rs |
| `clap` | 4.6.10 | MIT OR Apache-2.0 | https://github.com/clap-rs/clap |
| `ctrlc` | 3.5.4 | MIT OR Apache-2.0 | https://github.com/Detegr/rust-ctrlc |
| `flate2` | 1.1.11 | MIT OR Apache-2.0 | https://github.com/rust-lang/flate2-rs |
| `glob` | 0.3.4 | MIT OR Apache-2.0 | https://github.com/rust-lang/glob |
| `indicatif` | 0.18.6 | MIT | https://github.com/console-rs/indicatif |
| `parquet` | 53.x | Apache-2.0 | https://github.com/apache/arrow-rs |
| `rusqlite` | 0.32.1 | MIT | https://github.com/rusqlite/rusqlite |
| `serde` | 1.0.229 | MIT OR Apache-2.0 | https://github.com/serde-rs/serde |
| `serde_json` | 1.0.154 | MIT OR Apache-2.0 | https://github.com/serde-rs/json |
| `sha2` | 0.10.9 | MIT OR Apache-2.0 | https://github.com/RustCrypto/hashes |
| `sudachi` | 0.7.1-a1 | Apache-2.0 | https://github.com/WorksApplications/sudachi.rs |
| `tempfile` (dev) | 3.27.0 | MIT OR Apache-2.0 | https://github.com/Stebalien/tempfile |

### バンドルされるネイティブライブラリ
- **SQLite**（`rusqlite` の `bundled` feature により同梱）: Public Domain（https://www.sqlite.org/copyright.html）
- **bzip2**（`bzip2` 経由）: bzip2-1.0.6 License（BSD-style）
