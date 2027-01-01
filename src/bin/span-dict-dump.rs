//! Stage (2) 表記ゆれグループ辞書（`output/span_dict.db`）の中身を
//! デバッグ・検査用の TSV ファイルへダンプする CLI ツール。

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use rusqlite::{Connection, OpenFlags};

use japanese_ime_dict_builder::span_dict::{BaseRole, RoleFlag};

const DEFAULT_DB: &str = "artifacts/span_dict.db";
const DEFAULT_OUT: &str = "work/span_dict_dump.tsv";

/// `span_dict.db` の全候補（読み・順位・表記・優先度・ロール・role_mask・基本形・unigram_lp）を TSV へ出力します。
#[derive(Parser, Debug)]
#[command(name = "span-dict-dump", version, about)]
struct Cli {
    /// 入力 span_dict.db パス（既定: output/span_dict.db）
    #[arg(long, default_value = DEFAULT_DB)]
    db: PathBuf,

    /// 出力 TSV パス（既定: work/span_dict_dump.tsv）
    #[arg(short = 'o', long = "out", default_value = DEFAULT_OUT)]
    out: PathBuf,

    /// 指定した読みに完全一致する行のみ出力
    #[arg(long = "reading")]
    reading: Option<String>,

    /// 指定した文字列で始まる読みのみ出力
    #[arg(long = "reading-prefix")]
    reading_prefix: Option<String>,

    /// 表記にこの部分文字列を含む行のみ出力
    #[arg(long = "surface")]
    surface: Option<String>,

    /// `base_role` 名にこの部分文字列を含む行のみ出力（例: Numeral, Verb, Person）
    #[arg(long = "role")]
    role: Option<String>,
}

fn format_attrs(rf: RoleFlag) -> &'static str {
    match (rf.prefer_kana(), rf.is_user_learned()) {
        (true, true) => "KANA|USER",
        (true, false) => "KANA",
        (false, true) => "USER",
        (false, false) => "-",
    }
}

fn format_role_mask(mask: u64) -> String {
    if mask == 0 {
        return "-".to_string();
    }
    let mut names = Vec::new();
    for i in 0..25usize {
        if (mask & (1u64 << i)) != 0 {
            names.push(format!("{:?}", BaseRole::from_u8(i as u8)));
        }
    }
    if names.is_empty() {
        format!("0x{mask:x}")
    } else {
        names.join(",")
    }
}

fn dump_span_dict(
    db_path: &Path,
    out_path: &Path,
    reading_exact: Option<&str>,
    reading_prefix: Option<&str>,
    surface_filter: Option<&str>,
    role_filter: Option<&str>,
) -> Result<(usize, usize)> {
    let conn = Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("span_dict.db を開けません: {}", db_path.display()))?;

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("出力ディレクトリを作成できません: {}", parent.display()))?;
    }

    let has_readings: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='span_readings')",
            [],
            |row| row.get(0),
        )
        .unwrap_or(false);

    let sql = if has_readings {
        "SELECT sc.reading, sc.surface, sc.priority, sc.role_flag, sc.base_form, sc.role_mask, COALESCE(sr.unigram_lp, -18.0) \
         FROM span_candidates sc \
         LEFT JOIN span_readings sr ON sr.reading = sc.reading \
         ORDER BY sc.reading ASC, sc.priority DESC, sc.surface ASC"
    } else {
        "SELECT sc.reading, sc.surface, sc.priority, sc.role_flag, sc.base_form, sc.role_mask, -18.0 \
         FROM span_candidates sc \
         ORDER BY sc.reading ASC, sc.priority DESC, sc.surface ASC"
    };

    let file = File::create(out_path)
        .with_context(|| format!("出力ファイルを作成できません: {}", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    writeln!(
        writer,
        "reading\trank\tsurface\tpriority\tbase_role\tattrs\trole_mask_roles\tbase_form\tunigram_lp"
    )?;

    let mut stmt = conn.prepare(sql)?;
    let mut rows = stmt.query([])?;

    let mut prev_reading = String::new();
    let mut rank: usize = 0;
    let mut readings_written: usize = 0;
    let mut last_written_reading = String::new();
    let mut rows_written: usize = 0;

    while let Some(row) = rows.next()? {
        let reading: String = row.get(0)?;
        let surface: String = row.get(1)?;
        let priority: i64 = row.get(2)?;
        let role_flag_raw: u8 = row.get::<_, i64>(3)?.clamp(0, 255) as u8;
        let base_form: String = row.get::<_, Option<String>>(4)?.unwrap_or_default();
        let role_mask: u64 = row.get::<_, i64>(5)? as u64;
        let unigram_lp: f64 = row.get(6)?;

        if reading != prev_reading {
            prev_reading.clone_from(&reading);
            rank = 0;
        } else {
            rank += 1;
        }

        if let Some(exact) = reading_exact
            && reading != exact
        {
            continue;
        }
        if let Some(prefix) = reading_prefix
            && !reading.starts_with(prefix)
        {
            continue;
        }
        if let Some(sf) = surface_filter
            && !surface.contains(sf)
        {
            continue;
        }

        let rf = RoleFlag::from_u8(role_flag_raw);
        let role_name = format!("{:?}", rf.base());
        if let Some(rf_filter) = role_filter
            && !role_name.contains(rf_filter)
        {
            continue;
        }

        let attrs = format_attrs(rf);
        let mask_str = format_role_mask(role_mask);

        if reading != last_written_reading {
            last_written_reading.clone_from(&reading);
            readings_written += 1;
        }

        writeln!(
            writer,
            "{reading}\t{rank}\t{surface}\t{priority}\t{role_name}\t{attrs}\t{mask_str}\t{base_form}\t{unigram_lp:.4}"
        )?;
        rows_written += 1;
    }

    writer.flush()?;
    Ok((readings_written, rows_written))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (readings, rows) = dump_span_dict(
        &cli.db,
        &cli.out,
        cli.reading.as_deref(),
        cli.reading_prefix.as_deref(),
        cli.surface.as_deref(),
        cli.role.as_deref(),
    )?;
    println!(
        "ダンプ完了: {} 読み / {} 行 -> {}",
        readings,
        rows,
        cli.out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use japanese_ime_dict_builder::span_dict::{SpanCandidateRow, write_span_dict_db};
    use tempfile::tempdir;

    #[test]
    fn dumps_span_dict_to_tsv_with_readable_roles() -> Result<()> {
        let dir = tempdir()?;
        let db_path = dir.path().join("span_dict.db");
        let out_path = dir.path().join("dump.tsv");

        let mut map = HashMap::new();
        map.insert(
            "さんじゅう".to_string(),
            (
                -11.5,
                vec![
                    SpanCandidateRow {
                        surface: "三十".to_string(),
                        priority: 10_000,
                        role_flag: RoleFlag::from_base(BaseRole::Numeral),
                        role_mask: BaseRole::Numeral.bit(),
                        base_form: String::new(),
                    },
                    SpanCandidateRow {
                        surface: "三重".to_string(),
                        priority: 9_200,
                        role_flag: RoleFlag::from_base(BaseRole::Noun),
                        role_mask: BaseRole::Noun.bit() | BaseRole::Place.bit(),
                        base_form: String::new(),
                    },
                ],
            ),
        );
        write_span_dict_db(&db_path, &map)?;

        let (readings, rows) = dump_span_dict(&db_path, &out_path, None, None, None, None)?;
        assert_eq!(readings, 1);
        assert_eq!(rows, 2);

        let text = fs::read_to_string(&out_path)?;
        assert!(text.contains("さんじゅう\t0\t三十\t10000\tNumeral\t-\tNumeral\t\t-11.5000\n"));
        assert!(text.contains("さんじゅう\t1\t三重\t9200\tNoun\t-\tNoun,Place\t\t-11.5000\n"));
        Ok(())
    }
}
