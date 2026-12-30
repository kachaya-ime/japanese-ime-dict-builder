//! zenz 学習用 JSONL コーパス（`{"input", "output", "left_context"}`）から、
//! 途中切れ断片や誤読みノイズを除外した完結日本語文をストリーミング抽出する CLI ツール。
//!
//! - `input`（自動付与読み）は誤読みを含むため使用せず、`left_context` + `output` の表記テキストのみを使用。
//! - 途中切れチャンクによる偽の文頭・不完全語を防ぐため、文末記号（`。` / `！` / `？`）と
//!   次の文末記号に完全に挟まれた文のみを抽出する（`--include-first-sentence` で先頭文も許可可）。

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use serde_json::Value;

#[derive(Parser, Debug)]
#[command(name = "zenz-text-extractor", version, about)]
struct Cli {
    /// 入力 JSONL ファイル（複数指定可）
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// 出力テキストファイルパス
    #[arg(short = 'o', long)]
    output: PathBuf,

    /// 出力バイト数の上限（0 で無制限、既定: 3 GiB）
    #[arg(long, default_value_t = 3 * 1024 * 1024 * 1024)]
    max_bytes: u64,

    /// サンプリング間隔（N 行に 1 行だけ処理、既定: 1 = 全行）
    #[arg(long, default_value_t = 1)]
    stride: usize,

    /// 抽出する 1 文の最小文字数（既定: 8）
    #[arg(long, default_value_t = 8)]
    min_chars: usize,

    /// 抽出する 1 文の最大文字数（既定: 300）
    #[arg(long, default_value_t = 300)]
    max_chars: usize,

    /// 先頭の文末記号より前の断片も含める（既定: false = 完全に挟まれた文のみ）
    #[arg(long)]
    include_first_sentence: bool,

    /// 指定文数ごとにシャード分割して 1 パス出力する（0 = 単一ファイル出力）
    #[arg(long, default_value_t = 0)]
    shard_sentences: usize,
}

fn shard_path(base: &PathBuf, idx: usize) -> PathBuf {
    let parent = base.parent().unwrap_or_else(|| std::path::Path::new(""));
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = base.extension().and_then(|s| s.to_str()).unwrap_or("txt");
    parent.join(format!("{stem}_{idx:03}.{ext}"))
}

fn is_sentence_end(c: char) -> bool {
    matches!(c, '。' | '！' | '？')
}

fn has_japanese_char(s: &str) -> bool {
    s.chars().any(|c| {
        ('\u{3040}'..='\u{309F}').contains(&c)
            || ('\u{30A0}'..='\u{30FF}').contains(&c)
            || ('\u{4E00}'..='\u{9FFF}').contains(&c)
    })
}

/// 連結済みテキストから完結した文を抽出する。
fn extract_complete_sentences<'a>(
    text: &'a str,
    include_first: bool,
    min_chars: usize,
    max_chars: usize,
) -> Vec<&'a str> {
    let mut results = Vec::new();
    let mut seg_start = 0usize;
    let mut seen_first_end = false;

    for (idx, ch) in text.char_indices() {
        if is_sentence_end(ch) {
            let seg_end = idx + ch.len_utf8();
            if seen_first_end || include_first {
                let raw = text[seg_start..seg_end].trim();
                let char_count = raw.chars().count();
                if char_count >= min_chars
                    && char_count <= max_chars
                    && !raw.contains('\n')
                    && !raw.contains('\r')
                    && has_japanese_char(raw)
                {
                    results.push(raw);
                }
            }
            seen_first_end = true;
            seg_start = seg_end;
        }
    }

    results
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let stride = cli.stride.max(1);
    let started = Instant::now();

    if let Some(parent) = cli.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("出力ディレクトリの作成に失敗しました: {}", parent.display()))?;
    }

    let mut shard_idx: usize = 1;
    let mut shard_written: usize = 0;
    let first_path = if cli.shard_sentences > 0 {
        shard_path(&cli.output, shard_idx)
    } else {
        cli.output.clone()
    };
    let out_file = File::create(&first_path)
        .with_context(|| format!("出力ファイルを作成できませんでした: {}", first_path.display()))?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);

    let mut total_lines: u64 = 0;
    let mut parsed_rows: u64 = 0;
    let mut parse_errors: u64 = 0;
    let mut extracted_sentences: u64 = 0;
    let mut written_bytes: u64 = 0;
    let mut reached_limit = false;

    let mut combined = String::with_capacity(1024);

    for input_path in &cli.inputs {
        if reached_limit {
            break;
        }
        eprintln!("読み込み開始: {}", input_path.display());
        let file = File::open(input_path)
            .with_context(|| format!("入力ファイルを開けませんでした: {}", input_path.display()))?;
        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
        let mut line = String::new();

        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            total_lines += 1;
            if stride > 1 && (total_lines as usize - 1) % stride != 0 {
                continue;
            }

            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            let val: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(_) => {
                    parse_errors += 1;
                    continue;
                }
            };
            parsed_rows += 1;

            let Some(output_str) = val.get("output").and_then(|v| v.as_str()) else {
                continue;
            };

            combined.clear();
            if let Some(left_str) = val.get("left_context").and_then(|v| v.as_str()) {
                combined.push_str(left_str);
            }
            combined.push_str(output_str);

            for sent in extract_complete_sentences(
                &combined,
                cli.include_first_sentence,
                cli.min_chars,
                cli.max_chars,
            ) {
                if cli.shard_sentences > 0 && shard_written >= cli.shard_sentences {
                    writer.flush()?;
                    shard_idx += 1;
                    shard_written = 0;
                    let next_path = shard_path(&cli.output, shard_idx);
                    let next_file = File::create(&next_path).with_context(|| {
                        format!("シャード出力ファイルを作成できませんでした: {}", next_path.display())
                    })?;
                    writer = BufWriter::with_capacity(4 * 1024 * 1024, next_file);
                }
                writer.write_all(sent.as_bytes())?;
                writer.write_all(b"\n")?;
                extracted_sentences += 1;
                shard_written += 1;
                written_bytes += (sent.len() + 1) as u64;

                if cli.max_bytes > 0 && written_bytes >= cli.max_bytes {
                    reached_limit = true;
                    break;
                }
            }

            if reached_limit {
                break;
            }

            if parsed_rows % 500_000 == 0 {
                let mb = written_bytes as f64 / (1024.0 * 1024.0);
                eprintln!(
                    "  進捗: 読込 {} 行 / 抽出 {} 文 / {:.1} MB ({:.1}s)",
                    total_lines,
                    extracted_sentences,
                    mb,
                    started.elapsed().as_secs_f64()
                );
            }
        }
    }

    writer.flush()?;
    let elapsed = started.elapsed().as_secs_f64();
    let mb = written_bytes as f64 / (1024.0 * 1024.0);
    if cli.shard_sentences > 0 {
        eprintln!(
            "完了 ({elapsed:.2}s): 読込 {total_lines} 行 (JSONパース {parsed_rows} / エラー {parse_errors}) -> 抽出 {extracted_sentences} 文 ({mb:.2} MB, {shard_idx} シャード) -> {}",
            cli.output.display()
        );
    } else {
        eprintln!(
            "完了 ({elapsed:.2}s): 読込 {total_lines} 行 (JSONパース {parsed_rows} / エラー {parse_errors}) -> 抽出 {extracted_sentences} 文 ({mb:.2} MB) -> {}",
            cli.output.display()
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_only_middle_complete_sentences_by_default() {
        let text = "でコントラストがよい染色である。神経細胞を視覚化することにより、ニューロン説が受け入れられるようになった。最後は途中";
        let sents = extract_complete_sentences(text, false, 8, 300);
        assert_eq!(
            sents,
            vec!["神経細胞を視覚化することにより、ニューロン説が受け入れられるようになった。"]
        );
    }

    #[test]
    fn includes_first_sentence_when_enabled() {
        let text = "体づくりができます。長期的には小尻に効果があります！お尻痩せしたい";
        let sents = extract_complete_sentences(text, true, 8, 300);
        assert_eq!(
            sents,
            vec!["体づくりができます。", "長期的には小尻に効果があります！"]
        );
    }
}
