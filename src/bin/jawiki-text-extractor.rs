//! パイプライン Step 2a: Wikipedia / Wiktionary の CirrusSearch 圧縮 JSON ダンプから
//! 初出年（`create_timestamp`）ごとに本文テキストを抽出する CLI ツール。
//!
//! - 既定入力: `downloads/` 配下の `.json` / `.jsonl` / `.json.bz2` / `.json.gz`
//! - 既定出力: `corpus_jawiki/jawiki_<年>.text.txt`（脚注 `^` 行は既定で除去）
//! - コア実装: `src/lib.rs`（`extract_file_to_sink`, `BatchingSink`）
//! - 改造ポイント: 既定の抽出フィールドや並列度・出力ファイル命名規則は本ファイルの `Cli` 定義および定数、
//!   テキスト整形ルールは `src/lib.rs` を編集してください。

use std::cmp::Ordering;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use clap::Parser;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};

use japanese_ime_dict_builder::{
    BatchingSink, DEFAULT_BATCH_FLUSH_BYTES, DEFAULT_YEAR_FIELD, ExtractOptions, ExtractStats,
    FieldFileSink, FieldSelection, FieldSink, UNKNOWN_YEAR, collect_input_files,
    extract_file_to_sink, field_output_path_for_merged_by_year, field_output_path_for_year,
    unescape_separator,
};

const MSG_UPDATE_INTERVAL: Duration = Duration::from_millis(100);
const DEFAULT_INPUT_DIR: &str = "downloads";
const DEFAULT_OUTPUT_DIR: &str = "corpus_jawiki";

/// JSON / JSONL (.json, .jsonl, .json.bz2, .json.gz) からフィールドを抽出し、
/// 既定では初出の年（create_timestamp）ごとにまとめて保存します。
#[derive(Parser, Debug)]
#[command(name = "jawiki-text-extractor", version, about)]
struct Cli {
    /// 入力ファイル、ワイルドカード（例: jawiki_content-*.json.bz2）、またはディレクトリ（省略時は downloads）
    inputs: Vec<PathBuf>,

    /// 出力ベースパス（例: jawiki.txt -> jawiki.2026.text.txt）
    #[arg(short, long, conflicts_with = "output_dir")]
    output: Option<PathBuf>,

    /// 出力ディレクトリ（省略時は corpus_jawiki -> corpus_jawiki/jawiki_2026.text.txt）
    #[arg(short = 'd', long, conflicts_with = "output")]
    output_dir: Option<PathBuf>,

    /// 抽出するJSONフィールド名（カンマ区切りまたは複数回指定可。省略時は text）
    #[arg(short, long, value_delimiter = ',', conflicts_with = "all_fields")]
    field: Vec<String>,

    /// JSON内のすべてのトップレベルフィールドをそれぞれ別ファイルに出力する
    #[arg(long, conflicts_with = "field")]
    all_fields: bool,

    /// 各値の末尾に挿入する区切り文字（\n, \r, \t, \\ を解釈）
    #[arg(short, long, default_value = r"\n")]
    separator: String,

    /// 空文字や空白のみの値もスキップせず出力する
    #[arg(long)]
    keep_empty: bool,

    /// 抽出した各値の前後の空白・改行を取り除く
    #[arg(long)]
    trim: bool,

    /// text フィールドから `^` 以降の脚注部分を自動除去する（既定: 有効。無効にするには --strip-references=false または --no-strip-references）
    #[arg(
        long,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1,
        require_equals = true,
        action = clap::ArgAction::Set,
        overrides_with = "no_strip_references"
    )]
    strip_references: bool,

    /// text フィールドの `^` 以降の脚注部分を除去せず残す
    #[arg(long, overrides_with = "strip_references")]
    no_strip_references: bool,

    /// 初出の年を抽出するJSONフィールド名（既定: create_timestamp）
    #[arg(long, default_value = DEFAULT_YEAR_FIELD)]
    year_field: String,

    /// 複数ファイルを並列処理するスレッド数（0 = CPUコア数に応じて自動設定）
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

    fn effective_output_dir(&self) -> Option<PathBuf> {
        if self.output.is_some() {
            None
        } else {
            Some(
                self.output_dir
                    .clone()
                    .unwrap_or_else(|| PathBuf::from(DEFAULT_OUTPUT_DIR)),
            )
        }
    }

    fn effective_strip_references(&self) -> bool {
        self.strip_references && !self.no_strip_references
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

fn main() -> Result<()> {
    let cli = Cli::parse();

    let effective_inputs = cli.effective_inputs();
    let input_files = collect_input_files(&effective_inputs)?;
    if input_files.is_empty() {
        bail!("対象のJSONファイルが見つかりませんでした。");
    }

    let total_files = input_files.len();
    let strip_references = cli.effective_strip_references();
    let jobs = cli.effective_jobs(total_files);
    let output_dir = cli.effective_output_dir();
    let fields = if cli.all_fields {
        FieldSelection::All
    } else {
        FieldSelection::from_fields(cli.field)
    };

    let options = ExtractOptions {
        fields,
        separator: unescape_separator(&cli.separator),
        skip_empty: !cli.keep_empty,
        trim: cli.trim,
        strip_references,
        group_by_year: true,
        year_field: cli.year_field,
    };

    let file_sizes: Vec<u64> = input_files
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .collect();
    let total_input_bytes: u64 = file_sizes.iter().sum();

    let mp = MultiProgress::new();
    if cli.no_progress {
        mp.set_draw_target(indicatif::ProgressDrawTarget::hidden());
    }

    let overall_pb = if total_files > 1 {
        let pb = mp.add(ProgressBar::new(total_input_bytes));
        pb.set_style(overall_bar_style());
        pb.set_message(format!("0/{total_files} files (jobs: {jobs})"));
        pb.enable_steady_tick(Duration::from_millis(120));
        Some(pb)
    } else {
        None
    };

    let mut total = ExtractStats::default();

    let mut sink = if let Some(base_output) = &cli.output {
        let base_clone = base_output.clone();
        FieldFileSink::new(move |year, field| {
            field_output_path_for_merged_by_year(&base_clone, year.unwrap_or(UNKNOWN_YEAR), field)
        })
    } else {
        let output_dir_clone = output_dir.clone();
        let fallback_dir = input_files[0]
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        FieldFileSink::new(move |year, field| {
            field_output_path_for_year(
                output_dir_clone.as_deref(),
                &fallback_dir,
                year.unwrap_or(UNKNOWN_YEAR),
                field,
            )
        })
    };

    run_shared_sink(
        &input_files,
        &file_sizes,
        &mut sink,
        &options,
        jobs,
        &mp,
        overall_pb.as_ref(),
        &mut total,
    )?;
    sink.flush_all()?;

    if let Some(pb) = &overall_pb {
        pb.finish_and_clear();
    }

    print_grouped_outputs(&sink, &total);

    eprintln!(
        "完了: {} ファイル処理 / {} レコード確認 / {} 件出力 ({} bytes){}",
        total_files,
        total.records_seen,
        total.values_written,
        total.bytes_written,
        format_field_counts(&total)
    );

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_shared_sink(
    input_files: &[PathBuf],
    file_sizes: &[u64],
    sink: &mut FieldFileSink,
    options: &ExtractOptions,
    jobs: usize,
    mp: &MultiProgress,
    overall_pb: Option<&ProgressBar>,
    total: &mut ExtractStats,
) -> Result<()> {
    let total_files = input_files.len();
    if jobs <= 1 {
        for (idx, (input, &file_size)) in input_files.iter().zip(file_sizes).enumerate() {
            if let Some(pb) = overall_pb {
                let name = display_file_name(input);
                pb.set_message(format!("{}/{total_files} files ({name})", idx + 1));
            }
            let stats = run_single_file(input, file_size, sink, options, mp, overall_pb)?;
            let summary = format_field_counts(&stats);
            let _ = mp.println(format!(
                "[OK] {} (records: {}, written: {}{})",
                input.display(),
                stats.records_seen,
                stats.values_written,
                summary
            ));
            total.add(&stats);
        }
        return Ok(());
    }

    let next_idx = AtomicUsize::new(0);
    let done_count = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let shared_sink = Mutex::new(sink);
    let total_mutex = Mutex::new(ExtractStats::default());
    let first_error: Mutex<Option<anyhow::Error>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                loop {
                    if failed.load(AtomicOrdering::Relaxed) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                    if idx >= total_files {
                        break;
                    }
                    let input = &input_files[idx];
                    let file_size = file_sizes[idx];
                    let mut batch_sink = BatchingSink::new(&shared_sink, DEFAULT_BATCH_FLUSH_BYTES);
                    let res = run_single_file(
                        input,
                        file_size,
                        &mut batch_sink,
                        options,
                        mp,
                        overall_pb,
                    )
                    .and_then(|stats| {
                        batch_sink.flush()?;
                        Ok(stats)
                    });

                    match res {
                        Ok(stats) => {
                            let done = done_count.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                            if let Some(pb) = overall_pb {
                                pb.set_message(format!("{done}/{total_files} files (jobs: {jobs})"));
                            }
                            let summary = format_field_counts(&stats);
                            let _ = mp.println(format!(
                                "[OK] {} (records: {}, written: {}{})",
                                input.display(),
                                stats.records_seen,
                                stats.values_written,
                                summary
                            ));
                            if let Ok(mut guard) = total_mutex.lock() {
                                guard.add(&stats);
                            }
                        }
                        Err(err) => {
                            failed.store(true, AtomicOrdering::Relaxed);
                            if let Ok(mut guard) = first_error.lock()
                                && guard.is_none()
                            {
                                *guard = Some(err);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_error.into_inner().expect("error mutex poisoned") {
        return Err(err);
    }

    total.add(&total_mutex.into_inner().expect("stats mutex poisoned"));
    Ok(())
}

fn print_grouped_outputs(sink: &FieldFileSink, total: &ExtractStats) {
    let mut files = sink.output_files();
    files.sort_by(|(y1, f1, _), (y2, f2, _)| {
        compare_year_desc(y1.unwrap_or(UNKNOWN_YEAR), y2.unwrap_or(UNKNOWN_YEAR))
            .then_with(|| f1.cmp(f2))
    });

    eprintln!("出力ファイル一覧（初出年ごと）:");
    for (year_opt, field, path) in files {
        let year = year_opt.unwrap_or(UNKNOWN_YEAR);
        let count = total
            .per_year_field_counts
            .get(year)
            .and_then(|m| m.get(field))
            .copied()
            .unwrap_or(0);
        eprintln!("  [{year} / {field}] {} ({count} 件)", path.display());
    }
}

/// Orders numeric years in descending order (2026, 2025, 2024, ...), placing non-numeric
/// labels such as `unknown` at the end.
fn compare_year_desc(a: &str, b: &str) -> Ordering {
    let a_num = a.parse::<u32>().ok();
    let b_num = b.parse::<u32>().ok();
    match (a_num, b_num) {
        (Some(an), Some(bn)) => bn.cmp(&an),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => a.cmp(b),
    }
}

fn display_file_name(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("input")
        .to_string()
}

fn run_single_file<S: FieldSink>(
    input: &Path,
    file_size: u64,
    sink: &mut S,
    options: &ExtractOptions,
    mp: &MultiProgress,
    overall_pb: Option<&ProgressBar>,
) -> Result<ExtractStats> {
    let display_name = display_file_name(input);

    let file_pb = mp.add(ProgressBar::new(file_size));
    file_pb.set_style(file_bar_style());
    file_pb.set_message(format!("{display_name} | records: 0 | written: 0"));
    file_pb.enable_steady_tick(Duration::from_millis(120));

    let file_pb_bytes = file_pb.clone();
    let overall_pb_bytes = overall_pb.cloned();
    let mut last_msg_update = Instant::now();
    let file_pb_rec = file_pb.clone();
    let name_for_rec = display_name;

    let result = extract_file_to_sink(
        input,
        sink,
        options,
        move |delta| {
            file_pb_bytes.inc(delta);
            if let Some(pb) = &overall_pb_bytes {
                pb.inc(delta);
            }
        },
        move |stats| {
            if last_msg_update.elapsed() >= MSG_UPDATE_INTERVAL {
                file_pb_rec.set_message(format!(
                    "{name_for_rec} | records: {} | written: {}",
                    stats.records_seen, stats.values_written
                ));
                last_msg_update = Instant::now();
            }
        },
    );

    file_pb.finish_and_clear();
    mp.remove(&file_pb);
    result
}

fn format_field_counts(stats: &ExtractStats) -> String {
    if stats.per_field_counts.is_empty() {
        return String::new();
    }
    let parts: Vec<String> = stats
        .per_field_counts
        .iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect();
    format!(" [{}]", parts.join(", "))
}

fn file_bar_style() -> ProgressStyle {
    ProgressStyle::with_template(
        "{spinner:.green} [{elapsed_precise}] [{bar:28.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta}) {msg}",
    )
    .expect("valid template")
    .progress_chars("#>-")
}

fn overall_bar_style() -> ProgressStyle {
    ProgressStyle::with_template(
        "全体 [{elapsed_precise}] [{bar:28.green/white}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta}) {msg}",
    )
    .expect("valid template")
    .progress_chars("=>-")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_strip_references_defaults_to_true_and_can_be_disabled() {
        let default_cli = Cli::try_parse_from(["prog", "in.json.bz2"]).unwrap();
        assert!(default_cli.effective_strip_references());

        let explicit_true =
            Cli::try_parse_from(["prog", "--strip-references", "in.json.bz2"]).unwrap();
        assert!(explicit_true.effective_strip_references());

        let explicit_false =
            Cli::try_parse_from(["prog", "--strip-references=false", "in.json.bz2"]).unwrap();
        assert!(!explicit_false.effective_strip_references());

        let no_strip =
            Cli::try_parse_from(["prog", "--no-strip-references", "in.json.bz2"]).unwrap();
        assert!(!no_strip.effective_strip_references());

        let overridden = Cli::try_parse_from([
            "prog",
            "--no-strip-references",
            "--strip-references",
            "in.json.bz2",
        ])
        .unwrap();
        assert!(overridden.effective_strip_references());
    }

    #[test]
    fn cli_year_field_and_jobs_options() {
        let default_cli = Cli::try_parse_from(["prog", "in.json.bz2"]).unwrap();
        assert_eq!(default_cli.year_field, DEFAULT_YEAR_FIELD);

        let custom_field = Cli::try_parse_from([
            "prog",
            "--year-field",
            "timestamp",
            "-j",
            "4",
            "in.json.bz2",
        ])
        .unwrap();
        assert_eq!(custom_field.year_field, "timestamp");
        assert_eq!(custom_field.effective_jobs(10), 4);
        assert_eq!(custom_field.effective_jobs(2), 2);
    }

    #[test]
    fn cli_defaults_use_downloads_input_and_corpus_output_dir() {
        let bare = Cli::try_parse_from(["prog"]).unwrap();
        assert_eq!(bare.effective_inputs(), vec![PathBuf::from("downloads")]);
        assert_eq!(bare.effective_output_dir(), Some(PathBuf::from("corpus_jawiki")));

        let custom_out = Cli::try_parse_from(["prog", "-o", "custom/jawiki.txt"]).unwrap();
        assert_eq!(custom_out.effective_output_dir(), None);

        let custom_dir = Cli::try_parse_from(["prog", "other", "-d", "custom_out"]).unwrap();
        assert_eq!(custom_dir.effective_inputs(), vec![PathBuf::from("other")]);
        assert_eq!(
            custom_dir.effective_output_dir(),
            Some(PathBuf::from("custom_out"))
        );
    }

    #[test]
    fn compares_years_descending_with_unknown_last() {
        let mut years = vec!["2003", "unknown", "2026", "2024", "2025", "2006"];
        years.sort_by(|a, b| compare_year_desc(a, b));
        assert_eq!(years, vec!["2026", "2025", "2024", "2006", "2003", "unknown"]);
    }
}
