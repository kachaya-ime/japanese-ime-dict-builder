use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Parser;
use sudachi::dic::subset::InfoSubset;
use japanese_ime_dict_builder::variants::load_dictionary;

const DEFAULT_LEFT_ID_DEF: &str = "data/left-id.def";
const DEFAULT_OUT_DIR: &str = "work/sudachi_by_pos";

fn parse_left_id_def_file(path: &Path) -> Result<HashMap<i16, String>> {
    let file = File::open(path)
        .with_context(|| format!("left-id.def を開けませんでした: {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut map = HashMap::new();
    let mut line = String::new();
    let mut line_no = 0usize;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        let trimmed = if line_no == 1 {
            trimmed.strip_prefix('\u{feff}').unwrap_or(trimmed)
        } else {
            trimmed
        };
        if trimmed.trim().is_empty() {
            continue;
        }
        let Some((id_str, features)) = trimmed.split_once(|c: char| c == ' ' || c == '\t') else {
            bail!("left-id.def {line_no}行目の形式が不正です: {trimmed}");
        };
        let id: i16 = id_str
            .trim()
            .parse()
            .with_context(|| format!("left-id.def {line_no}行目のIDが不正です: {id_str}"))?;
        map.insert(id, features.trim_start().to_string());
    }
    Ok(map)
}

/// Sudachi 辞書（system.dic）のエントリを品詞の大分類ごとの TSV ファイルへ出力します。
#[derive(Parser, Debug)]
#[command(name = "sudachi-dict-dump", version, about)]
struct Cli {
    /// Sudachi システム辞書（system.dic）のパス（省略時は既定の辞書を自動解決）
    #[arg(long)]
    dict: Option<PathBuf>,

    /// left-id.def ファイルのパス
    #[arg(long, default_value = DEFAULT_LEFT_ID_DEF)]
    left_id_def: PathBuf,

    /// 品詞大分類別 TSV の出力先ディレクトリ
    #[arg(short = 'o', long = "out-dir", default_value = DEFAULT_OUT_DIR)]
    out_dir: PathBuf,

    /// 品詞文字列にこの部分文字列を含む品詞のみ出力（省略時は全品詞）
    #[arg(long = "pos-filter")]
    pos_filter: Option<String>,
}

/// 品詞大分類文字列を Windows/Unix 双方で安全なファイル名部品へ変換する。
fn sanitize_pos_filename(pos_major: &str) -> String {
    let mut out = String::with_capacity(pos_major.len());
    for ch in pos_major.chars() {
        match ch {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => out.push('_'),
            c if c.is_control() => out.push('_'),
            c => out.push(c),
        }
    }
    let trimmed = out.trim().trim_end_matches('.');
    if trimmed.is_empty() {
        "unknown".to_string()
    } else {
        trimmed.to_string()
    }
}

/// TSV フィールド内のタブ・改行をスペースへ置換して 1 行 1 レコードを保証する。
fn sanitize_tsv_field(s: &str) -> String {
    if s.bytes().any(|b| b == b'\t' || b == b'\n' || b == b'\r') {
        s.replace(['\t', '\n', '\r'], " ")
    } else {
        s.to_string()
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd)]
struct DumpRow {
    left_pos: String,
    right_pos: String,
    reading: String,
    surface: String,
    dictionary_form: String,
    normalized_form: String,
    split_a: usize,
    split_b: usize,
}

fn write_rows_tsv(out_path: &Path, rows: &mut [DumpRow]) -> Result<()> {
    rows.sort_unstable();
    let file = File::create(out_path)
        .with_context(|| format!("出力ファイルを作成できません: {}", out_path.display()))?;
    let mut writer = BufWriter::new(file);
    writeln!(
        writer,
        "left_pos\tright_pos\treading\tsurface\tdictionary_form\tnormalized_form\tsplit_a\tsplit_b"
    )?;
    for r in rows.iter() {
        writeln!(
            writer,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.left_pos,
            r.right_pos,
            r.reading,
            r.surface,
            r.dictionary_form,
            r.normalized_form,
            r.split_a,
            r.split_b
        )?;
    }
    writer.flush()?;
    Ok(())
}

fn dump_sudachi_by_major_pos(
    dict_path: Option<&Path>,
    left_id_def_path: &Path,
    out_dir: &Path,
    pos_filter: Option<&str>,
) -> Result<(PathBuf, usize, usize)> {
    let (dict, resolved_dict) = load_dictionary(dict_path, None, None)?;
    fs::create_dir_all(out_dir)
        .with_context(|| format!("出力ディレクトリを作成できません: {}", out_dir.display()))?;

    let left_id_map: HashMap<i16, String> = parse_left_id_def_file(left_id_def_path)
        .with_context(|| {
            format!(
                "left-id.def の読み込みに失敗しました: {}",
                left_id_def_path.display()
            )
        })?;

    let lexicon = dict.lexicon();
    let grammar = dict.grammar();

    let subset = InfoSubset::POS_ID
        | InfoSubset::HEADWORD
        | InfoSubset::READING_FORM
        | InfoSubset::DICTIONARY_FORM
        | InfoSubset::NORMALIZED_FORM
        | InfoSubset::SPLIT_A
        | InfoSubset::SPLIT_B;

    let mut buckets: HashMap<String, Vec<DumpRow>> = HashMap::new();

    for word_id_res in lexicon.word_ids() {
        let word_id = word_id_res.context("Sudachi辞書のWordId取得に失敗しました")?;
        let info = lexicon
            .get_word_info_subset(word_id, subset)
            .context("Sudachi辞書のWordInfo取得に失敗しました")?;

        let (left_id, right_id, _cost) = lexicon.get_word_param(word_id);
        let pos_id = info.pos_id() as usize;
        let pos_comps = grammar.pos_list.get(pos_id);

        let fallback_pos = pos_comps
            .map(|comps| comps.join(","))
            .unwrap_or_else(|| "unknown".to_string());

        let left_pos = if left_id >= 0 {
            left_id_map
                .get(&left_id)
                .cloned()
                .unwrap_or_else(|| fallback_pos.clone())
        } else {
            fallback_pos.clone()
        };

        let right_pos = if right_id >= 0 {
            left_id_map
                .get(&right_id)
                .cloned()
                .unwrap_or_else(|| fallback_pos.clone())
        } else {
            fallback_pos.clone()
        };

        if pos_filter.is_some_and(|f| !left_pos.contains(f) && !right_pos.contains(f)) {
            continue;
        }

        let file_stem_raw = if left_id >= 0 && right_id >= 0 && left_id != right_id {
            let left_major = left_pos.split(',').next().unwrap_or("unknown");
            let right_major = right_pos.split(',').next().unwrap_or("unknown");

            let left_is_pronoun = left_major == "代名詞";
            let right_is_pronoun = right_major == "代名詞";

            if left_is_pronoun && !right_is_pronoun {
                format!("複合代名詞_{right_major}")
            } else if !left_is_pronoun && right_is_pronoun {
                format!("複合代名詞_{left_major}")
            } else if left_is_pronoun && right_is_pronoun {
                "複合_代名詞".to_string()
            } else {
                let major = pos_comps
                    .and_then(|comps| comps.first())
                    .map(String::as_str)
                    .unwrap_or("unknown");
                format!("複合_{major}")
            }
        } else {
            // 左右IDが同一または-1の場合は上位4階層の * 除外アンダースコア連結
            let comps: Vec<&str> = left_pos.split(',').collect();
            let stem = comps
                .iter()
                .take(4)
                .filter(|c| **c != "*")
                .cloned()
                .collect::<Vec<_>>()
                .join("_");
            if stem.is_empty() {
                "unknown".to_string()
            } else {
                stem
            }
        };

        let row = DumpRow {
            left_pos,
            right_pos,
            reading: sanitize_tsv_field(info.reading_form(lexicon)),
            surface: sanitize_tsv_field(info.headword(lexicon)),
            dictionary_form: sanitize_tsv_field(info.dictionary_form(lexicon)),
            normalized_form: sanitize_tsv_field(info.normalized_form(lexicon)),
            split_a: info.a_unit_split().len().max(1),
            split_b: info.b_unit_split().len().max(1),
        };

        let file_stem = sanitize_pos_filename(&file_stem_raw);
        buckets.entry(file_stem).or_default().push(row);
    }

    let files_written = buckets.len();
    let mut rows_written: usize = 0;

    for (file_stem, mut rows) in buckets {
        let out_path = out_dir.join(format!("{file_stem}.tsv"));
        write_rows_tsv(&out_path, &mut rows)?;
        rows_written += rows.len();
    }

    Ok((resolved_dict, files_written, rows_written))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (resolved_dict, files_written, rows_written) = dump_sudachi_by_major_pos(
        cli.dict.as_deref(),
        &cli.left_id_def,
        &cli.out_dir,
        cli.pos_filter.as_deref(),
    )?;
    println!(
        "Sudachi辞書出力完了 ({}): {} ファイル / {} 行 -> {}",
        resolved_dict.display(),
        files_written,
        rows_written,
        cli.out_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_helpers_work() {
        assert_eq!(sanitize_pos_filename("名詞"), "名詞");
        assert_eq!(sanitize_pos_filename("BOS/EOS"), "BOS_EOS");
        assert_eq!(sanitize_tsv_field("a\tb\nc"), "a b c");
    }
}
