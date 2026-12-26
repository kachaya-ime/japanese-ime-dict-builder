//! 入力コーパステキストを Sudachi で形態素解析し、
//! 未知語（OOV / 特殊語）が 1 つも含まれなかったテキスト（行 / 文 / ファイル）のみを
//! 別ディレクトリ（既定: `corpus_no_oov/`）に出力・集約する CLI ツール。

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use sudachi::analysis::Mode;
use sudachi::analysis::stateful_tokenizer::StatefulTokenizer;
use sudachi::dic::subset::InfoSubset;
use sudachi::prelude::MorphemeList;
use sudachi::sentence_splitter::{SentenceSplitter, SplitSentences};

use japanese_ime_dict_builder::reading_counter::line_has_oov;
use japanese_ime_dict_builder::variants::{
    collect_text_files, indices_sorted_by_size_desc, load_dictionary, resolve_config_path,
};

const DEFAULT_INPUT_DIR: &str = "corpus_jawiki";
const DEFAULT_OUT_DIR: &str = "corpus_no_oov";

/// OOV 判定・フィルタの単位
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
enum FilterUnit {
    /// 行単位（1行の中で未知語が0件の行のみ出力）
    #[default]
    Line,
    /// 文単位（Sudachi 文分割器で分割した1文の中で未知語が0件の文のみ出力）
    Sentence,
    /// ファイル単位（ファイル全体で未知語が0件のファイルのみ出力）
    File,
}

/// コーパステキストを Sudachi で解析し、未知語（OOV）のないテキストのみを別ディレクトリに出力します。
#[derive(Parser, Debug)]
#[command(name = "corpus-oov-filter", version, about)]
struct Cli {
    /// 入力テキストファイル、ワイルドカード、またはディレクトリ（省略時は corpus）
    inputs: Vec<PathBuf>,

    /// 未知語が含まれなかったテキストの出力先ディレクトリ（省略時は corpus_no_oov）
    #[arg(short = 'o', long, default_value = DEFAULT_OUT_DIR)]
    out_dir: PathBuf,

    /// フィルタ判定の最小単位（line: 行単位 [既定], sentence: 文単位, file: ファイル単位）
    #[arg(short = 'u', long, value_enum, default_value_t = FilterUnit::Line)]
    unit: FilterUnit,

    /// Sudachi システム辞書 (system.dic) のパス（省略時は自動検出）
    #[arg(short = 'l', long)]
    dict: Option<PathBuf>,

    /// Sudachi 設定 JSON ファイルのパス（省略時は組み込み設定を使用）
    #[arg(short = 'r', long)]
    config_file: Option<PathBuf>,

    /// Sudachi リソースディレクトリのパス
    #[arg(short = 'p', long)]
    resource_dir: Option<PathBuf>,

    /// 複数ファイルを並列処理するスレッド数（0 = CPU コア数に応じて自動設定）
    #[arg(short = 'j', long, default_value_t = 0)]
    jobs: usize,

    /// 進捗バーを表示しない
    #[arg(long)]
    no_progress: bool,
}

impl Cli {
    fn effective_inputs(&self) -> Vec<PathBuf> {
        if self.inputs.is_empty() {
            vec![PathBuf::from(DEFAULT_INPUT_DIR)]
        } else {
            self.inputs.clone()
        }
    }

    fn effective_jobs(&self, total_files: usize) -> usize {
        if total_files <= 1 {
            return 1;
        }
        let requested = if self.jobs == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            self.jobs
        };
        requested.max(1).min(total_files)
    }
}

#[derive(Debug, Default)]
struct FilterStats {
    total_files: u64,
    kept_files: u64,
    total_units: u64,
    kept_units: u64,
    oov_units: u64,
    bytes_read: u64,
    bytes_written: u64,
}

fn derive_out_path(input_file: &Path, input_root: &Path, out_dir: &Path) -> PathBuf {
    if let Ok(rel) = input_file.strip_prefix(input_root) {
        out_dir.join(rel)
    } else {
        out_dir.join(input_file.file_name().unwrap_or_default())
    }
}

fn process_file(
    input_file: &Path,
    input_root: &Path,
    out_dir: &Path,
    unit: FilterUnit,
    dict: &sudachi::dic::dictionary::JapaneseDictionary,
) -> Result<FilterStats> {
    let mut stats = FilterStats {
        total_files: 1,
        ..Default::default()
    };

    let file = File::open(input_file)
        .with_context(|| format!("入力ファイルを開けませんでした: {}", input_file.display()))?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);

    let out_path = derive_out_path(input_file, input_root, out_dir);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("出力フォルダを作成できませんでした: {}", parent.display()))?;
    }

    let mode = Mode::C;
    let mut tokenizer = StatefulTokenizer::create(dict, false, mode);
    tokenizer.set_subset(InfoSubset::empty());
    let mut morphemes = MorphemeList::empty(dict);

    match unit {
        FilterUnit::Line => {
            let out_file = File::create(&out_path)
                .with_context(|| format!("出力ファイルを作成できませんでした: {}", out_path.display()))?;
            let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
            let mut line_buf = String::with_capacity(8 * 1024);
            let mut is_first = true;

            loop {
                line_buf.clear();
                let n = reader.read_line(&mut line_buf)?;
                if n == 0 {
                    break;
                }
                stats.bytes_read += n as u64;
                stats.total_units += 1;

                let mut slice = line_buf.as_str();
                if is_first {
                    is_first = false;
                    slice = slice.strip_prefix('\u{FEFF}').unwrap_or(slice);
                }
                let trimmed = slice.trim_end_matches(['\r', '\n']);
                if trimmed.trim().is_empty() {
                    continue;
                }

                if !line_has_oov(&mut tokenizer, &mut morphemes, trimmed)? {
                    stats.kept_units += 1;
                    writer.write_all(slice.as_bytes())?;
                    stats.bytes_written += slice.as_bytes().len() as u64;
                } else {
                    stats.oov_units += 1;
                }
            }
            writer.flush()?;
            if stats.kept_units > 0 {
                stats.kept_files = 1;
            } else {
                let _ = fs::remove_file(&out_path);
            }
        }
        FilterUnit::Sentence => {
            let out_file = File::create(&out_path)
                .with_context(|| format!("出力ファイルを作成できませんでした: {}", out_path.display()))?;
            let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
            let splitter = SentenceSplitter::new().with_checker(dict.lexicon());
            let mut line_buf = String::with_capacity(8 * 1024);
            let mut is_first = true;

            loop {
                line_buf.clear();
                let n = reader.read_line(&mut line_buf)?;
                if n == 0 {
                    break;
                }
                stats.bytes_read += n as u64;

                let mut slice = line_buf.as_str();
                if is_first {
                    is_first = false;
                    slice = slice.strip_prefix('\u{FEFF}').unwrap_or(slice);
                }
                let trimmed = slice.trim_end_matches(['\r', '\n']);
                if trimmed.trim().is_empty() {
                    continue;
                }

                for (_, sent) in splitter.split(trimmed) {
                    if sent.trim().is_empty() {
                        continue;
                    }
                    stats.total_units += 1;
                    if !line_has_oov(&mut tokenizer, &mut morphemes, sent)? {
                        stats.kept_units += 1;
                        writeln!(writer, "{sent}")?;
                        stats.bytes_written += sent.as_bytes().len() as u64 + 1;
                    } else {
                        stats.oov_units += 1;
                    }
                }
            }
            writer.flush()?;
            if stats.kept_units > 0 {
                stats.kept_files = 1;
            } else {
                let _ = fs::remove_file(&out_path);
            }
        }
        FilterUnit::File => {
            let mut content = String::new();
            reader.read_to_string(&mut content)?;
            stats.bytes_read = content.len() as u64;
            stats.total_units = 1;

            let mut has_oov = false;
            let splitter = SentenceSplitter::new().with_checker(dict.lexicon());
            for line in content.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                for (_, sent) in splitter.split(trimmed) {
                    if sent.trim().is_empty() {
                        continue;
                    }
                    if line_has_oov(&mut tokenizer, &mut morphemes, sent)? {
                        has_oov = true;
                        break;
                    }
                }
                if has_oov {
                    break;
                }
            }

            if !has_oov {
                stats.kept_units = 1;
                stats.kept_files = 1;
                fs::write(&out_path, &content)?;
                stats.bytes_written = content.len() as u64;
            } else {
                stats.oov_units = 1;
            }
        }
    }

    Ok(stats)
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    let effective_inputs = cli.effective_inputs();
    let input_files = collect_text_files(&effective_inputs)?;
    if input_files.is_empty() {
        bail!("対象のテキストファイルが見つかりませんでした。");
    }

    let input_root = if effective_inputs.len() == 1 && effective_inputs[0].is_dir() {
        effective_inputs[0].clone()
    } else {
        PathBuf::from(DEFAULT_INPUT_DIR)
    };

    let resolved_config = resolve_config_path(cli.config_file.as_deref())?;
    let (dict, resolved_dict_path) = load_dictionary(
        cli.dict.as_deref(),
        cli.config_file.as_deref(),
        cli.resource_dir.as_deref(),
    )?;
    eprintln!("Sudachi辞書: {}", resolved_dict_path.display());
    if let Some(cfg) = &resolved_config {
        eprintln!("Sudachi設定: {}", cfg.display());
    } else {
        eprintln!("Sudachi設定: (組み込み設定)");
    }
    eprintln!("出力先フォルダ: {}", cli.out_dir.display());
    eprintln!("抽出単位: {:?}", cli.unit);

    let jobs = cli.effective_jobs(input_files.len());
    eprintln!("入力ファイル数: {} / 並列スレッド数: {}", input_files.len(), jobs);

    let mp = MultiProgress::new();
    if cli.no_progress {
        mp.set_draw_target(indicatif::ProgressDrawTarget::hidden());
    }

    let file_sizes: Vec<u64> = input_files
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .collect();
    let sorted_indices = indices_sorted_by_size_desc(&file_sizes);

    let pb_main = mp.add(ProgressBar::new(input_files.len() as u64));
    pb_main.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ファイル ({eta})")
            .unwrap()
            .progress_chars("#>-"),
    );

    let total_stats = Arc::new(Mutex::new(FilterStats::default()));
    let next_index = Arc::new(AtomicU64::new(0));

    let started_at = Instant::now();

    let dict_arc = Arc::new(dict);
    let out_dir = Arc::new(cli.out_dir);

    std::thread::scope(|scope| {
        for _worker_id in 0..jobs {
            let input_files = &input_files;
            let sorted_indices = &sorted_indices;
            let input_root = &input_root;
            let out_dir = Arc::clone(&out_dir);
            let dict = Arc::clone(&dict_arc);
            let next_index = Arc::clone(&next_index);
            let total_stats = Arc::clone(&total_stats);
            let pb_main = pb_main.clone();
            let unit = cli.unit;

            scope.spawn(move || -> Result<()> {
                loop {
                    let idx_to_run = next_index.fetch_add(1, AtomicOrdering::SeqCst) as usize;
                    if idx_to_run >= sorted_indices.len() {
                        break;
                    }
                    let file_idx = sorted_indices[idx_to_run];
                    let input_file = &input_files[file_idx];

                    let res = process_file(input_file, input_root, &out_dir, unit, &dict);
                    match res {
                        Ok(st) => {
                            let mut lock = total_stats.lock().unwrap();
                            lock.total_files += st.total_files;
                            lock.kept_files += st.kept_files;
                            lock.total_units += st.total_units;
                            lock.kept_units += st.kept_units;
                            lock.oov_units += st.oov_units;
                            lock.bytes_read += st.bytes_read;
                            lock.bytes_written += st.bytes_written;
                        }
                        Err(e) => {
                            eprintln!("エラー ({}): {e:#}", input_file.display());
                        }
                    }
                    pb_main.inc(1);
                }
                Ok(())
            });
        }
    });

    pb_main.finish_with_message("処理完了");

    let elapsed = started_at.elapsed();
    let final_stats = total_stats.lock().unwrap();

    let mb_read = final_stats.bytes_read as f64 / (1024.0 * 1024.0);
    let mb_written = final_stats.bytes_written as f64 / (1024.0 * 1024.0);
    eprintln!("\n=== 処理完了サマリ ({:.2}秒) ===", elapsed.as_secs_f64());
    eprintln!(
        "ファイル: {} / {} 保存 ({:.1}%)",
        final_stats.kept_files,
        final_stats.total_files,
        if final_stats.total_files > 0 {
            (final_stats.kept_files as f64 / final_stats.total_files as f64) * 100.0
        } else {
            0.0
        }
    );
    eprintln!(
        "テキスト単位 ({:?}): {} 保存 / {} 全体 (OOV除外 {} 件, 保存率 {:.1}%)",
        cli.unit,
        final_stats.kept_units,
        final_stats.total_units,
        final_stats.oov_units,
        if final_stats.total_units > 0 {
            (final_stats.kept_units as f64 / final_stats.total_units as f64) * 100.0
        } else {
            0.0
        }
    );
    eprintln!("データ量: Read {:.2} MB -> Saved {:.2} MB", mb_read, mb_written);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_match_expected() {
        let cli = Cli::try_parse_from(["prog"]).unwrap();
        assert_eq!(cli.out_dir, PathBuf::from("corpus_no_oov"));
        assert_eq!(cli.unit, FilterUnit::Line);
        assert!(!cli.no_progress);
    }
}
