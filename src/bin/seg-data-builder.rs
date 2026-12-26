//! Sudachi 形態素解析を使って、Char-BiLSTM 境界スコアラー用の教師データ
//! （`ひらがな読み列\tBMESラベル列` TSV）を生成する CLI ツール。
//!
//! 例:
//! ```bash
//! cargo run --release --bin seg-data-builder -- \
//!   corpus_zenz corpus_jawiki \
//!   --max-sentences 200000 \
//!   --output work/bilstm_seg_train.tsv
//! ```

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use sudachi::analysis::Mode;
use sudachi::analysis::stateful_tokenizer::StatefulTokenizer;
use sudachi::prelude::MorphemeList;

use japanese_ime_dict_builder::span_dict::{BaseRole, RoleFlag};
use japanese_ime_dict_builder::variants::{
    collect_text_files, is_katakana_reading, katakana_to_hiragana, load_dictionary,
    resolve_config_path,
};

#[derive(Parser, Debug)]
#[command(name = "seg-data-builder", version, about)]
struct Cli {
    /// 入力コーパスファイルまたはディレクトリ（既定: corpus_zenz corpus_jawiki）
    inputs: Vec<PathBuf>,

    /// 出力 TSV パス（`読み列\tBMESラベル列`）
    #[arg(short = 'o', long, default_value = "work/bilstm_seg_train.tsv")]
    output: PathBuf,

    /// 抽出する最大文数（0 = 無制限）
    #[arg(long, default_value_t = 200_000)]
    max_sentences: usize,

    /// 1 文の最小文字数
    #[arg(long, default_value_t = 4)]
    min_chars: usize,

    /// 1 文の最大文字数
    #[arg(long, default_value_t = 128)]
    max_chars: usize,

    /// Sudachi システム辞書 (system.dic) のパス（省略時は自動検出）
    #[arg(short = 'l', long)]
    dict: Option<PathBuf>,

    /// Sudachi 設定 JSON ファイルのパス（省略時は組み込み設定を使用）
    #[arg(short = 'r', long)]
    config_file: Option<PathBuf>,

    /// Sudachi リソースディレクトリのパス
    #[arg(short = 'p', long)]
    resource_dir: Option<PathBuf>,
}

fn is_allowed_punct(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(ch) = chars.next() else {
        return false;
    };
    if chars.next().is_some() {
        return false;
    }
    matches!(
        ch,
        '、' | '。' | '！' | '？' | '「' | '」' | '『' | '』' | '（' | '）' | '・'
    )
}

fn append_bmes(out: &mut String, char_len: usize) {
    match char_len {
        0 => {}
        1 => out.push('S'),
        2 => out.push_str("BE"),
        n => {
            out.push('B');
            for _ in 0..(n - 2) {
                out.push('M');
            }
            out.push('E');
        }
    }
}

/// 6-bit BaseRole ID (0..=63) を 1 ASCII 文字 (`0-9`, `A-Z`, `a-z`, `-`, `_`) にエンコードする。
fn append_role_code(out: &mut String, role_id: u8, char_len: usize) {
    const TABLE: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
    let ch = TABLE[(role_id & 0x3F) as usize] as char;
    for _ in 0..char_len {
        out.push(ch);
    }
}

/// 文字列が半角・全角アラビア数字（`0-9` / `０-９`）のみで構成されていれば半角数字列を返す。
fn parse_arabic_digits(s: &str) -> Option<String> {
    if s.is_empty() {
        return None;
    }
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            out.push(ch);
        } else if ('０'..='９').contains(&ch) {
            out.push((b'0' + (ch as u32 - '０' as u32) as u8) as char);
        } else {
            return None;
        }
    }
    Some(out)
}

fn chunk_to_japanese_hiragana(n: u64, out: &mut String) {
    let sen = n / 1000;
    let hyaku = (n % 1000) / 100;
    let juu = (n % 100) / 10;
    let one = n % 10;
    match sen {
        0 => {}
        1 => out.push_str("せん"),
        2 => out.push_str("にせん"),
        3 => out.push_str("さんぜん"),
        4 => out.push_str("よんせん"),
        5 => out.push_str("ごせん"),
        6 => out.push_str("ろくせん"),
        7 => out.push_str("ななせん"),
        8 => out.push_str("はっせん"),
        9 => out.push_str("きゅうせん"),
        _ => {}
    }
    match hyaku {
        0 => {}
        1 => out.push_str("ひゃく"),
        2 => out.push_str("にひゃく"),
        3 => out.push_str("さんびゃく"),
        4 => out.push_str("よんひゃく"),
        5 => out.push_str("ごひゃく"),
        6 => out.push_str("ろっぴゃく"),
        7 => out.push_str("ななひゃく"),
        8 => out.push_str("はっぴゃく"),
        9 => out.push_str("きゅうひゃく"),
        _ => {}
    }
    match juu {
        0 => {}
        1 => out.push_str("じゅう"),
        2 => out.push_str("にじゅう"),
        3 => out.push_str("さんじゅう"),
        4 => out.push_str("よんじゅう"),
        5 => out.push_str("ごじゅう"),
        6 => out.push_str("ろくじゅう"),
        7 => out.push_str("ななじゅう"),
        8 => out.push_str("はちじゅう"),
        9 => out.push_str("きゅうじゅう"),
        _ => {}
    }
    match one {
        0 => {}
        1 => out.push_str("いち"),
        2 => out.push_str("に"),
        3 => out.push_str("さん"),
        4 => out.push_str("よん"),
        5 => out.push_str("ご"),
        6 => out.push_str("ろく"),
        7 => out.push_str("なな"),
        8 => out.push_str("はち"),
        9 => out.push_str("きゅう"),
        _ => {}
    }
}

/// 0〜99,999,999 の整数を自然な日本語ひらがな数詞読み（音便込み）へ変換する。
fn arabic_digits_to_hiragana(digits: &str) -> Option<String> {
    if digits.is_empty() || (digits.len() >= 2 && digits.starts_with('0')) {
        return None;
    }
    let val: u64 = digits.parse().ok()?;
    if val > 99_999_999 {
        return None;
    }
    if val == 0 {
        return Some("ぜろ".to_string());
    }
    let mut out = String::new();
    let man = val / 10_000;
    let rem = val % 10_000;
    if man > 0 {
        chunk_to_japanese_hiragana(man, &mut out);
        out.push_str("まん");
    }
    if rem > 0 {
        chunk_to_japanese_hiragana(rem, &mut out);
    }
    Some(out)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let inputs = if cli.inputs.is_empty() {
        vec![PathBuf::from("corpus_zenz"), PathBuf::from("corpus_jawiki")]
    } else {
        cli.inputs.clone()
    };

    let files = collect_text_files(&inputs)?;
    if files.is_empty() {
        bail!("対象のテキストファイルが見つかりませんでした。");
    }

    let resolved_config = resolve_config_path(cli.config_file.as_deref())?;
    let (dict, dict_path) = load_dictionary(
        cli.dict.as_deref(),
        resolved_config.as_deref(),
        cli.resource_dir.as_deref(),
    )?;
    eprintln!(
        "辞書読み込み完了: {} ({} ファイルから最大 {} 文を抽出)",
        dict_path.display(),
        files.len(),
        cli.max_sentences
    );

    if let Some(parent) = cli.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let out_file = File::create(&cli.output)
        .with_context(|| format!("出力ファイルを作成できませんでした: {}", cli.output.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);

    let per_file_limit = if cli.max_sentences > 0 {
        cli.max_sentences.div_ceil(files.len()).max(1)
    } else {
        usize::MAX
    };

    // 辞書（--max-split-b 1）と分割粒度を統一するため Mode::B を使用
    let mut tokenizer = StatefulTokenizer::new(&dict, Mode::B);
    let mut morphemes = MorphemeList::empty(&dict);

    let started = Instant::now();
    let mut total_written = 0usize;
    let mut total_scanned = 0usize;
    let mut reading_buf = String::with_capacity(256);
    let mut label_buf = String::with_capacity(256);
    let mut role_buf = String::with_capacity(256);
    let mut line = String::new();

    'outer: for path in &files {
        let file = File::open(path)
            .with_context(|| format!("入力ファイルを開けませんでした: {}", path.display()))?;
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let mut file_written = 0usize;

        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            // 長大な記事行（jawiki 等）は Sudachi 解析前に句点単位で先頭文だけ取り出す
            let candidate = if trimmed.len() > cli.max_chars * 6 {
                match trimmed.find('。') {
                    Some(idx) => &trimmed[..idx + '。'.len_utf8()],
                    None => continue,
                }
            } else {
                trimmed
            };
            if candidate.chars().count() > cli.max_chars {
                continue;
            }
            total_scanned += 1;

            tokenizer.reset().push_str(candidate);
            if tokenizer.do_tokenize().is_err() {
                continue;
            }
            if morphemes.collect_results(&mut tokenizer).is_err() {
                continue;
            }
            if morphemes.is_empty() {
                continue;
            }

            reading_buf.clear();
            label_buf.clear();
            role_buf.clear();
            let mut digit_run = String::new();
            let mut valid = true;

            let flush_digits = |digit_run: &mut String,
                                reading_buf: &mut String,
                                label_buf: &mut String,
                                role_buf: &mut String|
             -> bool {
                if digit_run.is_empty() {
                    return true;
                }
                let Some(hira) = arabic_digits_to_hiragana(digit_run) else {
                    digit_run.clear();
                    return false;
                };
                let clen = hira.chars().count();
                reading_buf.push_str(&hira);
                append_bmes(label_buf, clen);
                append_role_code(role_buf, BaseRole::Numeral as u8, clen);
                digit_run.clear();
                true
            };

            for m in morphemes.iter() {
                if m.is_oov() {
                    valid = false;
                    break;
                }
                let surface = m.surface();
                let reading = m.reading_form();
                let pos_vec: Vec<String> = m.part_of_speech().to_vec();
                let is_numeral_pos = pos_vec.first().map(String::as_str) == Some("名詞")
                    && pos_vec.get(1).map(String::as_str) == Some("数詞");
                if is_numeral_pos
                    && let Some(ascii_digits) = parse_arabic_digits(&surface)
                {
                    // 連続するアラビア数字（例: 2,0,2,2 -> 2022）をまとめて自然な漢数詞読みへ変換する
                    digit_run.push_str(&ascii_digits);
                    continue;
                }
                if !flush_digits(&mut digit_run, &mut reading_buf, &mut label_buf, &mut role_buf) {
                    valid = false;
                    break;
                }

                let is_symbol_pos = matches!(
                    pos_vec.first().map(String::as_str),
                    Some("補助記号" | "記号" | "空白")
                );
                if is_symbol_pos {
                    // Sudachi は多くの記号・空白に読み "キゴウ" を返すため、記号/空白品詞は読みではなく表層で判定する
                    if is_allowed_punct(&surface) {
                        reading_buf.push_str(&surface);
                        label_buf.push('S');
                        append_role_code(&mut role_buf, BaseRole::Symbol as u8, 1);
                    } else {
                        valid = false;
                        break;
                    }
                } else if reading == "キゴウ"
                    && !matches!(&*surface, "記号" | "きごう" | "キゴウ" | "揮毫" | "記合")
                {
                    // 記号・空白以外の品詞でも Sudachi が便宜的に "キゴウ" を返す文字は除外
                    valid = false;
                    break;
                } else if is_katakana_reading(reading) {
                    let base_role = RoleFlag::from_sudachi_pos(&pos_vec, &surface).base() as u8;
                    let hira = katakana_to_hiragana(reading);
                    let clen = hira.chars().count();
                    if clen == 0 {
                        valid = false;
                        break;
                    }
                    reading_buf.push_str(&hira);
                    append_bmes(&mut label_buf, clen);
                    append_role_code(&mut role_buf, base_role, clen);
                } else {
                    valid = false;
                    break;
                }
            }

            if valid && !flush_digits(&mut digit_run, &mut reading_buf, &mut label_buf, &mut role_buf) {
                valid = false;
            }

            if !valid {
                continue;
            }
            let total_chars = label_buf.len();
            if total_chars < cli.min_chars || total_chars > cli.max_chars {
                continue;
            }

            writeln!(writer, "{reading_buf}\t{label_buf}\t{role_buf}")?;
            total_written += 1;
            file_written += 1;

            if total_written % 25_000 == 0 {
                eprintln!(
                    "  抽出中... {total_written} 文 (スキャン {total_scanned} 行, {:.1}s)",
                    started.elapsed().as_secs_f64()
                );
            }
            if file_written >= per_file_limit {
                break;
            }
            if cli.max_sentences > 0 && total_written >= cli.max_sentences {
                break 'outer;
            }
        }
    }

    writer.flush()?;
    eprintln!(
        "完了: {} 文を {} に出力 ({:.1}s, スキャン {} 行)",
        total_written,
        cli.output.display(),
        started.elapsed().as_secs_f64(),
        total_scanned
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_arabic_numerals_to_natural_japanese_hiragana() {
        assert_eq!(arabic_digits_to_hiragana("0").as_deref(), Some("ぜろ"));
        assert_eq!(arabic_digits_to_hiragana("16").as_deref(), Some("じゅうろく"));
        assert_eq!(arabic_digits_to_hiragana("30").as_deref(), Some("さんじゅう"));
        assert_eq!(arabic_digits_to_hiragana("45").as_deref(), Some("よんじゅうご"));
        assert_eq!(arabic_digits_to_hiragana("150").as_deref(), Some("ひゃくごじゅう"));
        assert_eq!(arabic_digits_to_hiragana("300").as_deref(), Some("さんびゃく"));
        assert_eq!(arabic_digits_to_hiragana("600").as_deref(), Some("ろっぴゃく"));
        assert_eq!(arabic_digits_to_hiragana("800").as_deref(), Some("はっぴゃく"));
        assert_eq!(arabic_digits_to_hiragana("2022").as_deref(), Some("にせんにじゅうに"));
        assert_eq!(arabic_digits_to_hiragana("2800").as_deref(), Some("にせんはっぴゃく"));
        assert_eq!(arabic_digits_to_hiragana("3000").as_deref(), Some("さんぜん"));
        assert_eq!(arabic_digits_to_hiragana("8000").as_deref(), Some("はっせん"));
        assert_eq!(
            arabic_digits_to_hiragana("12345").as_deref(),
            Some("いちまんにせんさんびゃくよんじゅうご")
        );
        // ゼロ埋めコード・9桁超は除外
        assert_eq!(arabic_digits_to_hiragana("03"), None);
        assert_eq!(arabic_digits_to_hiragana("007"), None);
        assert_eq!(arabic_digits_to_hiragana("100000000"), None);
        assert_eq!(parse_arabic_digits("２０２２").as_deref(), Some("2022"));
    }
}
