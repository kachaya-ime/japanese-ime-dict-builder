//! 独立したリランカー用 SQLite DB（`output/reranker_dict.db`）を構築する CLI ツール。
//!
//! - 既定入力: `dict/ime_cooccurrences.tsv`（`cooc-counter` の出力）
//! - 既定出力: `output/reranker_dict.db`, `output/reranker_dict.db.gz`, `output/reranker_dict.sha256.txt`
//! - コア実装: `src/sqlite_dict.rs` (`build_ppmi_sqlite_dict`), `src/ppmi.rs`

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, ValueEnum};

use japanese_ime_dict_builder::ppmi::{BigramScoring, DEFAULT_KN_DISCOUNT, PpmiFilterOptions};
use japanese_ime_dict_builder::sqlite_dict::{PpmiSqliteBuildOptions, build_ppmi_sqlite_dict};

const DEFAULT_COOC: &str = "dict/ime_cooccurrences.tsv";
const DEFAULT_OUT: &str = "artifacts/reranker_dict.db";
const PPMI_SCORE_SCALE: f64 = 100.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliBigramScoring {
    /// 従来の PPMI スコア
    Ppmi,
    /// Interpolated Kneser-Ney 2-gram（対数尤度比スコア）
    Kn,
}

impl From<CliBigramScoring> for BigramScoring {
    fn from(value: CliBigramScoring) -> Self {
        match value {
            CliBigramScoring::Ppmi => BigramScoring::Ppmi,
            CliBigramScoring::Kn => BigramScoring::KneserNey,
        }
    }
}

/// 共起頻度・格フレーム・2-gram/3-gram TSV から、スパン拡張辞書本体と独立した
/// リランカー用 SQLite DB (`output/reranker_dict.db`) を構築します。
#[derive(Parser, Debug)]
#[command(name = "reranker-sqlite-builder", version, about)]
struct Cli {
    /// 入力: 共起頻度 TSV（3列: word1, word2, count、複数指定可。省略時は dict/ime_cooccurrences.tsv）
    #[arg(short = 'i', long)]
    cooc: Vec<PathBuf>,

    /// 入力（任意）: 格フレーム共起頻度 TSV（4列: arg, particle, pred, count、複数指定可）。指定時は個別スコア算出後に rerank_scores へ統合
    #[arg(long = "case-frames", value_name = "TSV")]
    case_frames: Vec<PathBuf>,

    /// 格フレーム共起の各共起元ごとの上位割合（省略時は --per-word-top-ratio を使用）
    #[arg(long = "case-per-word-top-ratio", value_name = "RATIO")]
    case_per_word_top_ratio: Option<f64>,

    /// 格フレームのスコアリング方式（kn: Interpolated Kneser-Ney [既定], ppmi: 従来の PPMI）
    #[arg(long = "case-scoring", value_enum, default_value_t = CliBigramScoring::Kn)]
    case_scoring: CliBigramScoring,

    /// 入力（任意）: 有向・隣接単語バイグラム TSV（3列: >prev, next, count、複数指定可）。指定時は個別スコア算出後に rerank_scores へ統合
    #[arg(long = "bigrams", value_name = "TSV")]
    bigrams: Vec<PathBuf>,

    /// バイグラム共起の各先行語ごとの上位割合（省略時は --per-word-top-ratio を使用）
    #[arg(long = "bigram-per-word-top-ratio", value_name = "RATIO")]
    bigram_per_word_top_ratio: Option<f64>,

    /// バイグラム共起の各先行語ごとの最大ペア数（省略時は --per-word-top-k を使用）
    #[arg(long = "bigram-per-word-top-k", value_name = "K")]
    bigram_per_word_top_k: Option<usize>,

    /// バイグラム共起の最小回数（省略時は --min-count を使用）
    #[arg(long = "bigram-min-count", value_name = "N")]
    bigram_min_count: Option<u64>,

    /// バイグラムのスコアリング方式（kn: Interpolated Kneser-Ney 2-gram [既定], ppmi: 従来の PPMI）
    #[arg(long = "bigram-scoring", value_enum, default_value_t = CliBigramScoring::Kn)]
    bigram_scoring: CliBigramScoring,

    /// Kneser-Ney スムージングの割引値 D（--bigram-scoring kn / --trigrams 時に使用、既定: 0.75）
    #[arg(long = "kn-discount", default_value_t = DEFAULT_KN_DISCOUNT)]
    kn_discount: f64,

    /// 入力（任意）: 有向・隣接単語トライグラム TSV（3列: >>prev2:prev1, next, count）。指定時は KN 3-gram 算出後に rerank_scores へ統合
    #[arg(long = "trigrams", value_name = "TSV")]
    trigrams: Vec<PathBuf>,

    /// トライグラム共起の最小回数（省略時は --bigram-min-count または --min-count を使用）
    #[arg(long = "trigram-min-count", value_name = "N")]
    trigram_min_count: Option<u64>,

    /// トライグラム共起の各コンテキストごとの最大ペア数
    #[arg(long = "trigram-per-word-top-k", value_name = "K")]
    trigram_per_word_top_k: Option<usize>,

    /// トライグラム共起の各コンテキストごとの上位割合
    #[arg(long = "trigram-per-word-top-ratio", value_name = "RATIO")]
    trigram_per_word_top_ratio: Option<f64>,

    /// 入力（任意）: `seg-data-builder` 形式 TSV（25x25 BaseRole 遷移 PMI テーブルを `meta` へ格納）
    #[arg(long = "role-trans-tsv", value_name = "TSV")]
    role_trans_tsv: Option<PathBuf>,

    /// 出力するリランカー SQLite DB ファイルパス
    #[arg(short = 'o', long, default_value = DEFAULT_OUT)]
    out: PathBuf,

    /// 読み込む最小共起回数
    #[arg(long, default_value_t = 5)]
    min_count: u64,

    /// 各共起元ごとに残す上位割合（0.0〜1.0、共起回数上位から絞り込み）
    #[arg(long = "per-word-top-ratio", value_name = "RATIO")]
    per_word_top_ratio: Option<f64>,

    /// 各共起元ごとに残す最大ペア数（共起回数上位から絞り込み）
    #[arg(long = "per-word-top-k", value_name = "K")]
    per_word_top_k: Option<usize>,

    /// 全体で残す最大ペア数（共起回数上位から絞り込み）
    #[arg(long = "top-n", value_name = "N")]
    top_n: Option<usize>,

    /// 全体で残す上位割合（0.0〜1.0、共起回数上位から絞り込み）
    #[arg(long = "top-ratio", value_name = "RATIO")]
    top_ratio: Option<f64>,

    /// 配布用 gzip 圧縮ファイル（<out>.gz）の自動生成を無効化する
    #[arg(long)]
    no_gzip: bool,

    /// SHA-256 ハッシュファイル（<stem>.sha256.txt）の出力を無効化する
    #[arg(long)]
    no_sha256: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let started = Instant::now();

    let cooc_paths = if cli.cooc.is_empty() {
        vec![PathBuf::from(DEFAULT_COOC)]
    } else {
        cli.cooc
    };

    eprintln!("リランカー SQLite DB をビルド中...");
    for p in &cooc_paths {
        eprintln!("  cooc : {}", p.display());
    }
    if !cli.case_frames.is_empty() {
        let mode_str = match cli.case_scoring {
            CliBigramScoring::Ppmi => "ppmi".to_string(),
            CliBigramScoring::Kn => format!("kn (D={})", cli.kn_discount),
        };
        for cf in &cli.case_frames {
            eprintln!("  case : {} [scoring: {}]", cf.display(), mode_str);
        }
    }
    if !cli.bigrams.is_empty() {
        let mode_str = match cli.bigram_scoring {
            CliBigramScoring::Ppmi => "ppmi".to_string(),
            CliBigramScoring::Kn => format!("kn (D={})", cli.kn_discount),
        };
        for bg in &cli.bigrams {
            eprintln!("  bigrm: {} [scoring: {}]", bg.display(), mode_str);
        }
    }
    if !cli.trigrams.is_empty() {
        for tg in &cli.trigrams {
            eprintln!("  trgrm: {} [scoring: kn (D={})]", tg.display(), cli.kn_discount);
        }
    }
    if let Some(ref rt) = cli.role_trans_tsv {
        eprintln!("  rtran: {}", rt.display());
    }
    eprintln!("  out  : {}", cli.out.display());

    let stats = build_ppmi_sqlite_dict(&PpmiSqliteBuildOptions {
        cooc_paths,
        case_frames_paths: cli.case_frames,
        bigrams_paths: cli.bigrams,
        trigrams_paths: cli.trigrams,
        role_trans_tsv: cli.role_trans_tsv,
        min_count: cli.min_count,
        bigram_min_count: cli.bigram_min_count,
        trigram_min_count: cli.trigram_min_count,
        scale: PPMI_SCORE_SCALE,
        filter: PpmiFilterOptions {
            top_n: cli.top_n,
            top_ratio: cli.top_ratio,
            per_word_top_k: cli.per_word_top_k,
            per_word_top_ratio: cli.per_word_top_ratio,
        },
        case_filter: PpmiFilterOptions {
            top_n: cli.top_n,
            top_ratio: cli.top_ratio,
            per_word_top_k: cli.per_word_top_k,
            per_word_top_ratio: cli.case_per_word_top_ratio.or(cli.per_word_top_ratio),
        },
        bigram_filter: PpmiFilterOptions {
            top_n: cli.top_n,
            top_ratio: cli.top_ratio,
            per_word_top_k: cli.bigram_per_word_top_k.or(cli.per_word_top_k),
            per_word_top_ratio: if cli.bigram_per_word_top_k.is_some() {
                cli.bigram_per_word_top_ratio
            } else {
                cli.bigram_per_word_top_ratio.or(cli.per_word_top_ratio)
            },
        },
        trigram_filter: PpmiFilterOptions {
            top_n: cli.top_n,
            top_ratio: cli.top_ratio,
            per_word_top_k: cli.trigram_per_word_top_k,
            per_word_top_ratio: cli.trigram_per_word_top_ratio,
        },
        case_scoring: cli.case_scoring.into(),
        bigram_scoring: cli.bigram_scoring.into(),
        kn_discount: cli.kn_discount,
        out_path: cli.out.clone(),
        vacuum: true,
        write_sha256: !cli.no_sha256,
        write_gzip: !cli.no_gzip,
    })?;

    let elapsed = started.elapsed().as_secs_f64();
    let db_bytes = std::fs::metadata(&cli.out).map(|m| m.len()).unwrap_or(0);
    let db_mb = (db_bytes as f64) / (1024.0 * 1024.0);

    eprintln!("完了 ({elapsed:.2}s)");
    eprintln!(
        "  リランカーペア数   : {} (通常: {}, 格フレーム: {}, バイグラム: {}, トライグラム: {})",
        stats.num_ppmi_pairs,
        stats.num_cooc_pairs,
        stats.num_case_pairs,
        stats.num_bigram_pairs,
        stats.num_trigram_pairs
    );
    eprintln!("  出力DBサイズ       : {db_mb:.2} MB ({db_bytes} bytes)");
    if let (Some(sha), Some(sha_path)) = (&stats.db_sha256, &stats.sha256_path) {
        eprintln!("  SHA-256            : {sha} ({})", sha_path.display());
    }
    if let (Some(gz_path), Some(gz_bytes)) = (&stats.gz_path, stats.gz_bytes) {
        let gz_mb = (gz_bytes as f64) / (1024.0 * 1024.0);
        let ratio = if db_bytes > 0 {
            (gz_bytes as f64) * 100.0 / (db_bytes as f64)
        } else {
            0.0
        };
        eprintln!(
            "  gzip出力           : {gz_mb:.2} MB ({gz_bytes} bytes, {ratio:.1}%) ({})",
            gz_path.display()
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_match_pipeline() {
        let cli = Cli::try_parse_from(["prog"]).unwrap();
        assert!(cli.cooc.is_empty());
        assert_eq!(cli.out, PathBuf::from("artifacts/reranker_dict.db"));
        assert_eq!(cli.min_count, 5);
        assert!(cli.per_word_top_ratio.is_none());
        assert!(cli.per_word_top_k.is_none());
    }
}
