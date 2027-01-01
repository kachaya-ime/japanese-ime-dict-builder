# Release Notes Template (GitHub Releases)

## 概要

Japanese IME Dict Builder から生成された辞書 DB および 1D-CNN かな分割モデルのリリースです。

### 配布アセット

| ファイル | 説明 |
| --- | --- |
| `span_dict.db` | Stage 2 表記ゆれグループ展開用辞書 (Schema v5) |
| `reranker_dict.db` | Stage 3 共起リランキング用 DB |
| `kana_seg_v3_conv1d.bin` | Stage 1 かな分割モデル (1D-CNN) |
| `LICENSE` | リポジトリのソースコード用ライセンス (Apache License 2.0) |
| `THIRD_PARTY_NOTICES.md` | 辞書・コーパス素材および依存クレートのライセンス表示 |

---

## ライセンス

- **ソースコード**: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)（`LICENSE` を参照）
- **辞書 DB・モデルアセット**: **CC BY-SA 4.0**（[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/)）

### 元データ・クレジット表記

本リリースに含まれる辞書 DB・モデルは、以下の公開データ・辞書を利用して生成されています。再配布・アプリへの同梱を行う際は、`THIRD_PARTY_NOTICES.md` の内容もあわせて記載してください。

```text
This application uses a Japanese IME dictionary built from:
- Sudachi / SudachiDict (Apache License 2.0, Copyright Works Applications Co., Ltd.)
- Word frequency and co-occurrence statistics derived from:
  - Japanese Wikipedia (CC BY-SA 4.0)
  - FineWeb-2-Edu-Japanese (hotchpotch/fineweb-2-edu-japanese, ODC-BY v1.0, https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese)
  - zenz dataset / LLM-jp Corpus v3 (CC BY-SA 4.0 / CC BY 4.0 / ODC-BY; includes Wikipedia and Common Crawl derived data)
```
