//! SQLite IME 辞書 DB（既定: `output/span_dict.db`）から
//! SKK 形式の辞書ファイル（UTF-8 テキストおよび SQLite DB）を生成する CLI ツール。

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::Parser;

use japanese_ime_dict_builder::skk::{DEFAULT_RANK_PENALTY, SkkBuildOptions, build_skk_dict};

const DEFAULT_DB: &str = "artifacts/span_dict.db";
const DEFAULT_OUT: &str = "SKK-JISYO.sudachi.utf8";
const DEFAULT_OUT_DB: &str = "artifacts/skk_dict.db";

/// SQLite IME 辞書 DB から SKK 用辞書（テキスト / SQLite DB）を生成します。
#[derive(Parser, Debug)]
#[command(name = "skk-dict-builder", version, about)]
struct Cli {
    /// 入力 SQLite IME 辞書 DB
    #[arg(long, default_value = DEFAULT_DB)]
    db: PathBuf,

    /// 出力テキスト辞書パス（既定: SKK-JISYO.sudachi.utf8。拡張子 .db/.sqlite/.sqlite3 指定時は DB のみ出力）
    #[arg(short = 'o', long = "out")]
    out: Option<PathBuf>,

    /// 出力 SKK SQLite DB パス（既定: output/skk_dict.db。key=見出し語, value="/候補1/候補2/..."）
    #[arg(long = "out-db")]
    out_db: Option<PathBuf>,

    /// テキスト辞書を出力しない（SQLite DB のみ出力）
    #[arg(long = "no-text")]
    no_text: bool,

    /// SQLite DB を出力しない（テキスト辞書のみ出力）
    #[arg(long = "no-db")]
    no_db: bool,

    /// SQLite DB 生成時の VACUUM をスキップする
    #[arg(long = "no-vacuum")]
    no_vacuum: bool,

    /// gzip 圧縮ファイル（<out-db>.gz）の自動生成を無効化する
    #[arg(long = "no-gzip")]
    no_gzip: bool,

    /// SHA-256 ハッシュファイル（<stem>.sha256.txt）の出力を無効化する
    #[arg(long = "no-sha256")]
    no_sha256: bool,

    /// この生起コストを超えるノードを除外（例: コーパス未出現語を除外する場合は 14999）
    #[arg(long = "max-cost")]
    max_cost: Option<i64>,

    /// 1 見出し語あたりの最大候補数（省略時は無制限）
    #[arg(long = "max-candidates")]
    max_candidates: Option<usize>,

    /// 候補並び順スコア算出時の順位ペナルティ（score = cost + rank * rank_penalty）
    #[arg(long = "rank-penalty", default_value_t = DEFAULT_RANK_PENALTY)]
    rank_penalty: i64,

    /// 記号・補助記号（絵文字等）を除外する
    #[arg(long = "exclude-symbols")]
    exclude_symbols: bool,

    /// 固有名詞を除外する
    #[arg(long = "exclude-proper-nouns")]
    exclude_proper_nouns: bool,

    /// 助詞・助動詞・文語助動詞も含める
    #[arg(long = "include-aux")]
    include_aux: bool,

    /// 接頭辞 `読み>`・接尾辞 `>読み` の `>` マーカーを付与しない
    #[arg(long = "no-affix-markers")]
    no_affix_markers: bool,

    /// 数詞・助数詞・数値接頭辞からの `#` 数値変換エントリを生成しない
    #[arg(long = "no-num-entries")]
    no_num_entries: bool,

    /// 読みと同一のかな（ひらがな・カタカナ）のみの候補も残す
    #[arg(long = "include-same-kana")]
    include_same_kana: bool,

    /// 各候補に `;品詞` アノテーションを付与する
    #[arg(long = "annotate-pos")]
    annotate_pos: bool,

    /// 品詞文字列にこの部分文字列を含む品詞のみ対象（省略時は全対象品詞）
    #[arg(long = "pos-filter")]
    pos_filter: Option<String>,
}

fn is_sqlite_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("db")
                || ext.eq_ignore_ascii_case("sqlite")
                || ext.eq_ignore_ascii_case("sqlite3")
        })
}

fn resolve_outputs(cli: &Cli) -> (Option<PathBuf>, Option<PathBuf>) {
    if let (Some(p), None) = (&cli.out, &cli.out_db)
        && is_sqlite_ext(p)
    {
        return (None, (!cli.no_db).then(|| p.clone()));
    }

    let out_path = if cli.no_text {
        None
    } else {
        Some(cli.out.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_OUT)))
    };

    let out_db_path = if cli.no_db {
        None
    } else {
        Some(
            cli.out_db
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_OUT_DB)),
        )
    };

    (out_path, out_db_path)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (out_path, out_db_path) = resolve_outputs(&cli);

    let options = SkkBuildOptions {
        db_path: cli.db,
        out_path: out_path.clone(),
        out_db_path: out_db_path.clone(),
        vacuum: !cli.no_vacuum,
        write_sha256: !cli.no_sha256,
        write_gzip: !cli.no_gzip,
        max_cost: cli.max_cost,
        max_candidates: cli.max_candidates,
        rank_penalty: cli.rank_penalty,
        include_symbols: !cli.exclude_symbols,
        include_proper_nouns: !cli.exclude_proper_nouns,
        include_aux: cli.include_aux,
        affix_markers: !cli.no_affix_markers,
        generate_num_entries: !cli.no_num_entries,
        include_same_kana: cli.include_same_kana,
        annotate_pos: cli.annotate_pos,
        pos_filter: cli.pos_filter,
    };

    let stats = build_skk_dict(&options)?;
    println!("SKK 辞書生成完了:");
    if let Some(p) = out_path {
        println!("  テキスト出力: {}", p.display());
    }
    if let Some(p) = &out_db_path {
        let db_bytes = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        let db_mb = (db_bytes as f64) / (1024.0 * 1024.0);
        println!("  SQLite DB出力: {} ({db_mb:.2} MB / {db_bytes} bytes)", p.display());
        if let (Some(sha), Some(sha_path)) = (&stats.db_sha256, &stats.sha256_path) {
            println!("  SHA-256      : {sha} ({})", sha_path.display());
        }
        if let (Some(gz_path), Some(gz_bytes)) = (&stats.gz_path, stats.gz_bytes) {
            let gz_mb = (gz_bytes as f64) / (1024.0 * 1024.0);
            let ratio = if db_bytes > 0 {
                (gz_bytes as f64) * 100.0 / (db_bytes as f64)
            } else {
                0.0
            };
            println!(
                "  gzip出力     : {} ({gz_mb:.2} MB / {gz_bytes} bytes, {ratio:.1}%)",
                gz_path.display()
            );
        }
    }
    println!(
        "  読込行数: {} (スキップ: {})\n  送りあり: {} 見出し / {} 候補\n  送りなし: {} 見出し / {} 候補",
        stats.rows_read,
        stats.rows_skipped,
        stats.okuri_ari_entries,
        stats.okuri_ari_candidates,
        stats.okuri_nasi_entries,
        stats.okuri_nasi_candidates,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_output_both_text_and_db() {
        let cli = Cli::parse_from(["skk-dict-builder"]);
        let (text, db) = resolve_outputs(&cli);
        assert_eq!(text, Some(PathBuf::from(DEFAULT_OUT)));
        assert_eq!(db, Some(PathBuf::from(DEFAULT_OUT_DB)));
        assert!(!cli.no_gzip);
        assert!(!cli.no_sha256);
    }

    #[test]
    fn cli_out_with_db_ext_outputs_db_only() {
        let cli = Cli::parse_from(["skk-dict-builder", "-o", "custom.db"]);
        let (text, db) = resolve_outputs(&cli);
        assert_eq!(text, None);
        assert_eq!(db, Some(PathBuf::from("custom.db")));
    }

    #[test]
    fn cli_no_db_and_no_text_flags_work() {
        let cli_no_db = Cli::parse_from(["skk-dict-builder", "--no-db"]);
        assert_eq!(
            resolve_outputs(&cli_no_db),
            (Some(PathBuf::from(DEFAULT_OUT)), None)
        );

        let cli_no_text = Cli::parse_from(["skk-dict-builder", "--no-text"]);
        assert_eq!(
            resolve_outputs(&cli_no_text),
            (None, Some(PathBuf::from(DEFAULT_OUT_DB)))
        );
    }
}
