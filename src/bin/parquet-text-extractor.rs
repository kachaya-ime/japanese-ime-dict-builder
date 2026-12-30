//! Hugging Face 等からダウンロードした `.parquet` ファイルから
//! 指定テキストカラムを抽出し、入力ファイル単位で並列に `corpus/<stem>.txt` へ出力する CLI ツール。

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use anyhow::{Context, Result, bail};
use clap::Parser;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;

const DEFAULT_INPUT_DIR: &str = "downloads";
const DEFAULT_OUTPUT_DIR: &str = "corpus";

#[derive(Parser, Debug)]
#[command(name = "parquet-text-extractor", version, about)]
struct Cli {
    /// 入力 .parquet ファイル、ワイルドカード、またはディレクトリ（省略時は downloads）
    inputs: Vec<PathBuf>,

    /// 抽出するテキストカラム名
    #[arg(short = 'f', long, default_value = "text")]
    field: String,

    /// 出力先ディレクトリ（既定: corpus）
    #[arg(short = 'd', long, default_value = DEFAULT_OUTPUT_DIR)]
    output_dir: PathBuf,

    /// 並列ワーカー数（0 で自動）
    #[arg(short = 'j', long, default_value_t = 0)]
    jobs: usize,
}

fn collect_parquet_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for input in inputs {
        let s = input.to_string_lossy();
        if s.contains('*') || s.contains('?') {
            for entry in glob::glob(&s)? {
                let p = entry?;
                if p.is_file() {
                    files.push(p);
                }
            }
        } else if input.is_dir() {
            for entry in fs::read_dir(input)? {
                let p = entry?.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("parquet"))
                {
                    files.push(p);
                }
            }
        } else if input.is_file() {
            files.push(input.clone());
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn output_path_for(input: &Path, output_dir: &Path) -> PathBuf {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("parquet_corpus");
    output_dir.join(format!("{stem}.txt"))
}

fn extract_parquet_file(input: &Path, output: &Path, field_name: &str) -> Result<u64> {
    let file =
        File::open(input).with_context(|| format!("Parquetを開けませんでした: {}", input.display()))?;
    let reader = SerializedFileReader::new(file)
        .with_context(|| format!("Parquetの解析に失敗しました: {}", input.display()))?;

    let out_file = File::create(output)
        .with_context(|| format!("出力ファイルを作成できませんでした: {}", output.display()))?;
    let mut writer = BufWriter::new(out_file);

    let mut rows_written = 0u64;
    let iter = reader.get_row_iter(None)?;
fn write_split_sentences(writer: &mut BufWriter<File>, text: &str) -> Result<u64> {
    let mut count = 0u64;
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '\n' | '\r') {
            let end = if matches!(ch, '\n' | '\r') {
                idx
            } else {
                idx + ch.len_utf8()
            };
            let s = text[start..end].trim();
            let clen = s.chars().count();
            if (4..=128).contains(&clen) && s.chars().any(|c| ('\u{3040}'..='\u{9FFF}').contains(&c)) {
                writer.write_all(s.as_bytes())?;
                writer.write_all(b"\n")?;
                count += 1;
            }
            start = idx + ch.len_utf8();
        }
    }
    let tail = text[start..].trim();
    let clen = tail.chars().count();
    if (4..=128).contains(&clen) && tail.chars().any(|c| ('\u{3040}'..='\u{9FFF}').contains(&c)) {
        writer.write_all(tail.as_bytes())?;
        writer.write_all(b"\n")?;
        count += 1;
    }
    Ok(count)
}

    for row_res in iter {
        let row = row_res?;
        for (name, field) in row.get_column_iter() {
            if name == field_name
                && let Field::Str(text) = field
            {
                rows_written += write_split_sentences(&mut writer, text)?;
            }
        }
    }
    writer.flush()?;
    Ok(rows_written)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let inputs = if cli.inputs.is_empty() {
        vec![PathBuf::from(DEFAULT_INPUT_DIR)]
    } else {
        cli.inputs
    };
    let files = collect_parquet_files(&inputs)?;
    if files.is_empty() {
        bail!("処理対象の .parquet ファイルが見つかりませんでした。");
    }

    fs::create_dir_all(&cli.output_dir)?;

    let jobs = if cli.jobs == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    } else {
        cli.jobs
    }
    .min(files.len())
    .max(1);

    let files = Arc::new(files);
    let output_dir = Arc::new(cli.output_dir);
    let field = Arc::new(cli.field);
    let next_idx = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(jobs);
    for _ in 0..jobs {
        let files = Arc::clone(&files);
        let output_dir = Arc::clone(&output_dir);
        let field = Arc::clone(&field);
        let next_idx = Arc::clone(&next_idx);
        handles.push(std::thread::spawn(move || -> Result<u64> {
            let mut sum = 0u64;
            loop {
                let idx = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                if idx >= files.len() {
                    break;
                }
                let input = &files[idx];
                let output = output_path_for(input, &output_dir);
                let rows = extract_parquet_file(input, &output, &field)?;
                eprintln!("[OK] {} -> {} ({rows} rows)", input.display(), output.display());
                sum += rows;
            }
            Ok(sum)
        }));
    }

    let mut total_rows = 0u64;
    for h in handles {
        total_rows += h.join().map_err(|_| anyhow::anyhow!("worker panicked"))??;
    }

    eprintln!(
        "[DONE] {} files -> {} (total_rows: {})",
        files.len(),
        output_dir.display(),
        total_rows
    );
    Ok(())
}
