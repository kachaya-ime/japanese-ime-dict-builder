//! パイプライン Step 3: 展開済みコーパステキストを Sudachi でマルチスレッド解析し、
//! 辞書登録語の読み・表記・文脈 ID・分割数の出現回数を集計する CLI ツール。
//!
//! - 既定入力: `corpus_jawiki/*.txt`, `system.dic`（自動検出、Sudachi 設定は組み込み）
//! - 既定出力: `counts/readings.tsv`（9 列）
//! - 辞書にない未知語（OOV）および特殊語は無条件で除外されます。
//! - コア実装: `src/reading_counter.rs`

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Parser;
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use sudachi::analysis::Mode;
use sudachi::dic::dictionary::JapaneseDictionary;

use japanese_ime_dict_builder::reading_counter::{
    AnalyzeStats, PosIdFilter, ReadingOptions, ReadingSortOrder, WordIdCounter,
    analyze_corpus_file_cancellable,
};
use japanese_ime_dict_builder::variants::{
    collect_text_files, indices_sorted_by_size_desc, load_dictionary, resolve_config_path,
};

const MSG_UPDATE_INTERVAL: Duration = Duration::from_millis(120);
const DEFAULT_INPUT_DIR: &str = "corpus_jawiki";
const DEFAULT_READINGS_OUTPUT_FILE: &str = "counts/readings.tsv";
const DEFAULT_READING_POS_OUTPUT_FILE: &str = "counts/reading_pos_counts.tsv";

/// コーパステキストファイルを Sudachi で形態素解析し、
/// 辞書登録語の読みと文脈ID・品詞ごとの表記出現回数（reading, surface, left_id, right_id, pos, split_a, split_b, split_c, count）
/// および Viterbi ノード生起コストの基礎となる読み×品詞×出現回数（reading, pos, count）を集計します。
/// 辞書にない語（OOV）は無条件に除外されます。
#[derive(Parser, Debug)]
#[command(name = "corpus-counter", version, about)]
struct Cli {
    /// 入力テキストファイル、ワイルドカード、またはディレクトリ（省略時は corpus）
    inputs: Vec<PathBuf>,

    /// 全入力ファイルを合算した読み×表記×品詞ID TSV 出力先（省略時は counts/readings.tsv）
    #[arg(long)]
    readings_output: Option<PathBuf>,

    /// 全入力ファイルを合算した Viterbi 用の読み×品詞×合算出現回数 TSV 出力先（省略時は counts/reading_pos_counts.tsv）
    #[arg(long)]
    reading_pos_output: Option<PathBuf>,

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

    fn effective_readings_output(&self) -> PathBuf {
        self.readings_output
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_READINGS_OUTPUT_FILE))
    }

    fn effective_reading_pos_output(&self) -> PathBuf {
        self.reading_pos_output
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_READING_POS_OUTPUT_FILE))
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
    let input_files = collect_text_files(&effective_inputs)?;
    if input_files.is_empty() {
        bail!("対象のテキストファイルが見つかりませんでした。");
    }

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

    let mode = Mode::C;
    let reading_options = ReadingOptions {
        mode,
        katakana_reading_only: false,
        convert_to_hiragana: false,
        exclude_pos: Vec::new(),
        min_count: 1,
        min_variants: 1,
        sort: ReadingSortOrder::Reading,
        write_header: true,
    };
    let pos_filter = PosIdFilter::from_dictionary(&dict, &reading_options.exclude_pos);

    let file_sizes: Vec<u64> = input_files
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .collect();
    let total_input_bytes: u64 = file_sizes.iter().sum();

    let mp = MultiProgress::new();
    if cli.no_progress {
        mp.set_draw_target(indicatif::ProgressDrawTarget::hidden());
    }

    let cancelled = Arc::new(AtomicBool::new(false));
    let cancelled_handler = Arc::clone(&cancelled);
    let mp_handler = mp.clone();
    ctrlc::set_handler(move || {
        if !cancelled_handler.swap(true, AtomicOrdering::SeqCst) {
            let _ = mp_handler.println(
                "[中断] Ctrl+C を受信しました。ここまでの集計結果を保存して終了します...",
            );
        }
    })
    .context("Ctrl+C ハンドラの登録に失敗しました")?;

    let total_files = input_files.len();
    let jobs = cli.effective_jobs(total_files);
    let merged_readings_output = cli.effective_readings_output();

    let overall_pb = if total_files > 1 {
        let pb = mp.add(ProgressBar::new(total_input_bytes));
        pb.set_style(overall_bar_style());
        pb.set_message(format!("0/{total_files} files (jobs: {jobs})"));
        pb.enable_steady_tick(Duration::from_millis(120));
        Some(pb)
    } else {
        None
    };

    let order = indices_sorted_by_size_desc(&file_sizes);
    let mut total_stats = AnalyzeStats::default();
    let mut merged_word_ids = WordIdCounter::new();

    if jobs <= 1 {
        for (done_idx, &idx) in order.iter().enumerate() {
            if cancelled.load(AtomicOrdering::Relaxed) {
                break;
            }
            let input = &input_files[idx];
            let file_size = file_sizes[idx];
            if let Some(pb) = &overall_pb {
                pb.set_message(format!(
                    "{}/{total_files} files ({})",
                    done_idx + 1,
                    display_file_name(input)
                ));
            }
            let (stats, word_ids) = run_single_file(
                input,
                file_size,
                &dict,
                mode,
                &cancelled,
                &mp,
                overall_pb.as_ref(),
            )?;

            let _ = mp.println(format!(
                "[OK] {} (lines: {})",
                input.display(),
                stats.lines_processed
            ));
            merged_word_ids.merge_from(word_ids);
            total_stats.add(&stats);
        }
    } else {
        let next_pos = AtomicUsize::new(0);
        let done_count = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let total_mutex = Mutex::new(AnalyzeStats::default());
        let merged_mutex = Mutex::new(WordIdCounter::new());
        let first_error: Mutex<Option<anyhow::Error>> = Mutex::new(None);

        std::thread::scope(|scope| {
            for _ in 0..jobs {
                scope.spawn(|| {
                    let mut thread_local_ids = WordIdCounter::new();
                    let mut thread_stats = AnalyzeStats::default();
                    loop {
                        if failed.load(AtomicOrdering::Relaxed)
                            || cancelled.load(AtomicOrdering::Relaxed)
                        {
                            break;
                        }
                        let pos = next_pos.fetch_add(1, AtomicOrdering::Relaxed);
                        if pos >= order.len() {
                            break;
                        }
                        let idx = order[pos];
                        let input = &input_files[idx];
                        let file_size = file_sizes[idx];

                        let res = run_single_file(
                            input,
                            file_size,
                            &dict,
                            mode,
                            &cancelled,
                            &mp,
                            overall_pb.as_ref(),
                        );

                        match res {
                            Ok((stats, word_ids)) => {
                                thread_local_ids.merge_from(word_ids);
                                let done = done_count.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                                if let Some(pb) = &overall_pb {
                                    pb.set_message(format!(
                                        "{done}/{total_files} files (jobs: {jobs})"
                                    ));
                                }
                                let _ = mp.println(format!(
                                    "[OK] {} (lines: {})",
                                    input.display(),
                                    stats.lines_processed
                                ));
                                thread_stats.add(&stats);
                            }
                            Err(err) => {
                                failed.store(true, AtomicOrdering::Relaxed);
                                if let Ok(mut guard) = first_error.lock()
                                    && guard.is_none()
                                {
                                    *guard = Some(err);
                                }
                                return;
                            }
                        }
                    }
                    if !failed.load(AtomicOrdering::Relaxed) {
                        if let Ok(mut guard) = merged_mutex.lock() {
                            guard.merge_from(thread_local_ids);
                        }
                        if let Ok(mut guard) = total_mutex.lock() {
                            guard.add(&thread_stats);
                        }
                    }
                });
            }
        });

        if let Some(err) = first_error.into_inner().expect("error mutex poisoned") {
            return Err(err);
        }
        total_stats.add(&total_mutex.into_inner().expect("stats mutex poisoned"));
        merged_word_ids = merged_mutex.into_inner().expect("merged mutex poisoned");
    }

    if let Some(pb) = &overall_pb {
        pb.finish_and_clear();
    }

    let (merged_r, _tokens_counted) =
        merged_word_ids.into_reading_counter(&dict, &pos_filter, &reading_options)?;
    let r_wstats = merged_r.write_tsv_to_path(&merged_readings_output, &reading_options)?;
    eprintln!(
        "[MERGED readings] {} (groups: {}, rows: {}, total_count: {})",
        merged_readings_output.display(),
        r_wstats.groups_written,
        r_wstats.rows_written,
        r_wstats.total_count_written
    );

    let merged_reading_pos_output = cli.effective_reading_pos_output();
    let pos_wstats = merged_r.write_reading_pos_tsv_to_path(&merged_reading_pos_output, &reading_options)?;
    eprintln!(
        "[MERGED reading_pos] {} (rows: {}, total_count: {})",
        merged_reading_pos_output.display(),
        pos_wstats.rows_written,
        pos_wstats.total_count_written
    );

    let was_cancelled = cancelled.load(AtomicOrdering::Relaxed);
    let status_label = if was_cancelled { "中断保存" } else { "完了" };
    eprintln!(
        "{status_label}: {} ファイル処理 / {} 行 / {} 文 / 形態素 {} 件 (OOV形態素スキップ {} 件)",
        total_files,
        total_stats.lines_processed,
        total_stats.sentences_processed,
        total_stats.tokens_seen,
        total_stats.tokens_oov_skipped,
    );

    Ok(())
}

fn run_single_file(
    input: &Path,
    file_size: u64,
    dict: &JapaneseDictionary,
    mode: Mode,
    cancelled: &AtomicBool,
    mp: &MultiProgress,
    overall_pb: Option<&ProgressBar>,
) -> Result<(AnalyzeStats, WordIdCounter)> {
    let display_name = display_file_name(input);
    let file_pb = mp.add(ProgressBar::new(file_size));
    file_pb.set_style(file_bar_style());
    file_pb.set_message(format!("{display_name} | lines: 0"));
    file_pb.enable_steady_tick(Duration::from_millis(120));

    let file_pb_bytes = file_pb.clone();
    let overall_pb_bytes = overall_pb.cloned();
    let file_pb_line = file_pb.clone();
    let name_for_line = display_name;
    let mut last_msg_update = Instant::now();

    let mut word_ids = WordIdCounter::new();

    let res = analyze_corpus_file_cancellable(
        input,
        dict,
        mode,
        &mut word_ids,
        Some(cancelled),
        move |delta| {
            file_pb_bytes.inc(delta);
            if let Some(pb) = &overall_pb_bytes {
                pb.inc(delta);
            }
        },
        move |stats| {
            if last_msg_update.elapsed() >= MSG_UPDATE_INTERVAL {
                file_pb_line.set_message(format!(
                    "{name_for_line} | lines: {}",
                    stats.lines_processed
                ));
                last_msg_update = Instant::now();
            }
        },
    );

    file_pb.finish_and_clear();
    mp.remove(&file_pb);
    res.map(|stats| (stats, word_ids))
}

fn display_file_name(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("input")
        .to_string()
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
        "全体 [{elapsed_precise}] [{bar:28.green/white}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta_precise}) {msg}",
    )
    .expect("valid template")
    .progress_chars("=>-")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_work_as_expected() {
        let bare = Cli::try_parse_from(["prog"]).unwrap();
        assert_eq!(bare.effective_inputs(), vec![PathBuf::from("corpus_jawiki")]);
        assert_eq!(
            bare.effective_readings_output(),
            PathBuf::from("counts/readings.tsv")
        );
        assert_eq!(
            bare.effective_reading_pos_output(),
            PathBuf::from("counts/reading_pos_counts.tsv")
        );
    }
}
