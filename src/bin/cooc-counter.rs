//! 辞書候補（`dict/ime_candidates.tsv`）に含まれる語彙のみを対象に、
//! コーパステキストからウィンドウ共起頻度 TSV を集計するツール。

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use rusqlite::{Connection, OpenFlags};
use sudachi::analysis::Mode;
use sudachi::analysis::stateful_tokenizer::StatefulTokenizer;
use sudachi::dic::dictionary::JapaneseDictionary;
use sudachi::prelude::MorphemeList;

use japanese_ime_dict_builder::ppmi::{
    CLASS_NUMERAL, CoocCounter, CoocPosClass, DEFAULT_MAX_COOC_ENTRIES, classify_sudachi_pos,
    format_bigram_key, format_case_key, format_trigram_key, is_japanese_surface,
    is_sudachi_case_particle, is_sudachi_predicate_pos, is_sudachi_sahen_noun_pos,
};
use japanese_ime_dict_builder::span_dict::{BaseRole, RoleFlag};
use japanese_ime_dict_builder::variants::{
    collect_text_files, indices_sorted_by_size_desc, is_katakana_reading, katakana_to_hiragana,
    load_dictionary,
};

const DEFAULT_INPUT_DIR: &str = "corpus_jawiki";
const DEFAULT_CANDIDATES: &str = "dict/ime_candidates.tsv";
const DEFAULT_OUTPUT: &str = "dict/ime_cooccurrences.tsv";
const DEFAULT_CASE_OUTPUT: &str = "dict/ime_case_frames.tsv";
const DEFAULT_BIGRAM_OUTPUT: &str = "dict/ime_bigrams.tsv";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliMode {
    A,
    B,
    C,
}

impl From<CliMode> for Mode {
    fn from(m: CliMode) -> Self {
        match m {
            CliMode::A => Mode::A,
            CliMode::B => Mode::B,
            CliMode::C => Mode::C,
        }
    }
}

#[derive(Parser, Debug)]
#[command(name = "cooc-counter", version, about)]
struct Cli {
    /// 入力テキストファイル、ワイルドカード、またはディレクトリ（省略時は corpus）
    inputs: Vec<PathBuf>,

    /// 対象語彙を絞り込む候補 TSV（既定: dict/ime_candidates.tsv）
    #[arg(long, default_value = DEFAULT_CANDIDATES)]
    candidates: PathBuf,

    /// 対象語彙を span_dict.db から直接読み込む（指定時は --candidates より優先）
    #[arg(long = "span-dict")]
    span_dict: Option<PathBuf>,

    /// Sudachi の分割モード（既定: c。Mode B リランカー用には b を指定）
    #[arg(long, value_enum, default_value_t = CliMode::C)]
    mode: CliMode,

    /// 接頭辞・接尾辞（形状詞的含む）も集計対象（Surface）に含める
    #[arg(long = "include-affixes")]
    include_affixes: bool,

    /// 固有名詞（人名/地名/国名/固有）を表層優先＋クラス代表フォールバックのハイブリッドで集計する
    #[arg(long = "hybrid-proper")]
    hybrid_proper: bool,

    /// 出力する無向共起頻度 TSV（既定: dict/ime_cooccurrences.tsv）
    #[arg(short = 'o', long, default_value = DEFAULT_OUTPUT)]
    output: PathBuf,

    /// 出力する有向格フレーム共起 TSV（4列: `arg\tparticle\tpred\tcount`、既定: dict/ime_case_frames.tsv）
    #[arg(long = "case-output", default_value = DEFAULT_CASE_OUTPUT)]
    case_output: PathBuf,

    /// 格フレーム共起の同時集計を無効化する
    #[arg(long = "no-case-frames")]
    no_case_frames: bool,

    /// 出力する有向・隣接単語バイグラム TSV（3列: `>prev\tnext\tcount`、既定: dict/ime_bigrams.tsv）
    #[arg(long = "bigram-output", default_value = DEFAULT_BIGRAM_OUTPUT)]
    bigram_output: PathBuf,

    /// 隣接単語バイグラムの同時集計を無効化する
    #[arg(long = "no-bigrams")]
    no_bigrams: bool,

    /// 出力する有向・隣接単語トライグラム TSV（3列: `>>prev2:prev1\tnext\tcount`、指定時のみ集計）
    #[arg(long = "trigram-output")]
    trigram_output: Option<PathBuf>,

    /// Stage 1 教師データ TSV を同時出力するパス（`読み列\tBMESラベル列\tロール列`）
    #[arg(long = "seg-output")]
    seg_output: Option<PathBuf>,

    /// Stage 1 教師データとして抽出する最大文数（0 = 無制限）
    #[arg(long = "seg-max-sentences", default_value_t = 0)]
    seg_max_sentences: usize,

    /// Stage 1 教師データの 1 文あたり最小文字数
    #[arg(long = "seg-min-chars", default_value_t = 4)]
    seg_min_chars: usize,

    /// Stage 1 教師データの 1 文あたり最大文字数
    #[arg(long = "seg-max-chars", default_value_t = 128)]
    seg_max_chars: usize,

    /// 共起ウィンドウ幅（語数）
    #[arg(long, default_value_t = 2)]
    window: usize,

    /// 出力する最小共起回数
    #[arg(long, default_value_t = 5)]
    min_count: u64,

    /// 各カウンタがメモリ上に保持する最大エントリ数（超過時に低頻度ペアを枝刈り、0 で無制限）
    #[arg(long = "max-entries", default_value_t = DEFAULT_MAX_COOC_ENTRIES)]
    max_entries: usize,

    /// Sudachi 設定ファイル（省略時は組み込み設定を使用）
    #[arg(long)]
    config: Option<PathBuf>,

    /// 並列ワーカー数（0 で自動）
    #[arg(short = 'j', long, default_value_t = 0)]
    jobs: usize,

    /// 進捗バーを表示しない
    #[arg(long)]
    no_progress: bool,
}

fn load_candidate_vocab(path: &Path) -> Result<HashSet<String>> {
    let file = File::open(path)
        .with_context(|| format!("候補TSVを開けませんでした: {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut vocab = HashSet::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = trimmed.split('\t');
        let (_reading, _pos, Some(surface), _prio, base_form) = (
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
            cols.next(),
        ) else {
            continue;
        };
        if surface == "surface" {
            continue;
        }
        let key = base_form.filter(|b| !b.is_empty()).unwrap_or(surface);
        if is_japanese_surface(key) {
            vocab.insert(key.to_string());
        }
    }
    Ok(vocab)
}

fn load_span_dict_vocab(path: &Path) -> Result<HashSet<String>> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("span_dict.db を開けませんでした: {}", path.display()))?;
    let mut stmt = conn.prepare("SELECT surface, base_form FROM span_candidates")?;
    let mut vocab = HashSet::new();
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let surface: String = row.get(0)?;
        let base_form: String = row.get(1)?;
        let key = if base_form.is_empty() {
            surface.as_str()
        } else {
            base_form.as_str()
        };
        if is_japanese_surface(key) {
            vocab.insert(key.to_string());
        }
        if is_japanese_surface(&surface) {
            vocab.insert(surface);
        }
    }
    Ok(vocab)
}

#[inline]
fn classify_pos_for_cooc(pos: &[String], include_affixes: bool) -> CoocPosClass {
    let base = classify_sudachi_pos(pos);
    if include_affixes && base == CoocPosClass::Exclude {
        let p0 = pos.first().map(String::as_str).unwrap_or("");
        let p1 = pos.get(1).map(String::as_str).unwrap_or("");
        if p0 == "接頭辞" || (p0 == "接尾辞" && matches!(p1, "名詞的" | "形状詞的")) {
            return CoocPosClass::Surface;
        }
    }
    base
}

fn log_line(mp: &MultiProgress, no_progress: bool, msg: impl AsRef<str>) {
    let msg = msg.as_ref();
    if no_progress || mp.is_hidden() {
        eprintln!("{msg}");
    } else {
        let _ = mp.println(msg);
    }
}

fn format_eta(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "--:--:--".to_string();
    }
    let total = secs.round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn display_file_name(path: &Path) -> String {
    path.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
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

fn append_role_code(out: &mut String, role_id: u8, char_len: usize) {
    const TABLE: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
    let ch = TABLE[(role_id & 0x3F) as usize] as char;
    for _ in 0..char_len {
        out.push(ch);
    }
}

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

struct SegSink {
    writer: Mutex<BufWriter<File>>,
    written: AtomicUsize,
    max_sentences: usize,
    per_file_limit: usize,
    min_chars: usize,
    max_chars: usize,
}

impl SegSink {
    fn new(
        path: &Path,
        max_sentences: usize,
        total_files: usize,
        min_chars: usize,
        max_chars: usize,
    ) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("seg出力ファイルを作成できませんでした: {}", path.display()))?;
        let per_file_limit = if max_sentences > 0 && total_files > 0 {
            max_sentences.div_ceil(total_files).max(1)
        } else {
            usize::MAX
        };
        Ok(Self {
            writer: Mutex::new(BufWriter::with_capacity(256 * 1024, file)),
            written: AtomicUsize::new(0),
            max_sentences,
            per_file_limit,
            min_chars,
            max_chars,
        })
    }

    fn is_full(&self) -> bool {
        self.max_sentences > 0 && self.written.load(AtomicOrdering::Relaxed) >= self.max_sentences
    }

    fn write_batch(&self, lines: &[String]) -> Result<()> {
        if lines.is_empty() || self.is_full() {
            return Ok(());
        }
        let mut guard = self.writer.lock().expect("seg writer mutex poisoned");
        for l in lines {
            if self.max_sentences > 0
                && self.written.load(AtomicOrdering::Relaxed) >= self.max_sentences
            {
                break;
            }
            guard.write_all(l.as_bytes())?;
            self.written.fetch_add(1, AtomicOrdering::Relaxed);
        }
        Ok(())
    }

    fn flush(&self) -> Result<()> {
        let mut guard = self.writer.lock().expect("seg writer mutex poisoned");
        guard.flush()?;
        Ok(())
    }
}

fn format_seg_line(
    morphemes: &MorphemeList<&JapaneseDictionary>,
    vocab: &HashSet<String>,
    min_chars: usize,
    max_chars: usize,
    reading_buf: &mut String,
    label_buf: &mut String,
    role_buf: &mut String,
    digit_run: &mut String,
) -> Option<(String, u16)> {
    if morphemes.is_empty() {
        return None;
    }
    reading_buf.clear();
    label_buf.clear();
    role_buf.clear();
    digit_run.clear();
    let mut richness: u16 = 0;
    let mut prev_was_noun = false;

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
            return None;
        }
        let surface = m.surface();
        let reading = m.reading_form();
        let pos_vec: Vec<String> = m.part_of_speech().to_vec();
        let is_numeral_pos = pos_vec.first().map(String::as_str) == Some("名詞")
            && pos_vec.get(1).map(String::as_str) == Some("数詞");
        if is_numeral_pos
            && let Some(ascii_digits) = parse_arabic_digits(&surface)
        {
            digit_run.push_str(&ascii_digits);
            continue;
        }
        if !flush_digits(digit_run, reading_buf, label_buf, role_buf) {
            return None;
        }
        let is_symbol_pos = matches!(
            pos_vec.first().map(String::as_str),
            Some("補助記号" | "記号" | "空白")
        );
        if is_symbol_pos {
            if is_allowed_punct(&surface) {
                reading_buf.push_str(&surface);
                label_buf.push('S');
                append_role_code(role_buf, BaseRole::Symbol as u8, 1);
            } else {
                return None;
            }
        } else if reading == "キゴウ"
            && !matches!(&*surface, "記号" | "きごう" | "キゴウ" | "揮毫" | "記合")
        {
            return None;
        } else if is_katakana_reading(reading) {
            let base_role = RoleFlag::from_sudachi_pos(&pos_vec, &surface).base() as u8;
            let hira = katakana_to_hiragana(reading);
            let clen = hira.chars().count();
            if clen == 0 {
                return None;
            }
            reading_buf.push_str(&hira);
            append_bmes(label_buf, clen);
            append_role_code(role_buf, base_role, clen);
            let is_noun = pos_vec.first().map(String::as_str) == Some("名詞");
            if is_noun && prev_was_noun {
                richness = richness.saturating_add(2);
            }
            prev_was_noun = is_noun;
            if is_sudachi_case_particle(&pos_vec, &surface) {
                richness = richness.saturating_add(2);
            } else if vocab.contains(m.dictionary_form()) {
                richness = richness.saturating_add(1);
            }
        } else {
            return None;
        }
    }
    if !flush_digits(digit_run, reading_buf, label_buf, role_buf) {
        return None;
    }
    let total_chars = label_buf.len();
    if total_chars < min_chars || total_chars > max_chars {
        return None;
    }
    Some((format!("{reading_buf}\t{label_buf}\t{role_buf}\n"), richness))
}

#[allow(clippy::too_many_arguments)]
fn process_file(
    path: &Path,
    start_offset: u64,
    end_offset: u64,
    dict: &JapaneseDictionary,
    vocab: &HashSet<String>,
    mode: Mode,
    include_affixes: bool,
    hybrid_proper: bool,
    window: usize,
    collect_case_frames: bool,
    collect_bigrams: bool,
    collect_trigrams: bool,
    max_entries: usize,
    seg_sink: Option<&SegSink>,
    cancelled: &AtomicBool,
    mp: &MultiProgress,
    overall_pb: Option<&ProgressBar>,
    processed_bytes_total: &AtomicU64,
) -> Result<(CoocCounter, CoocCounter, CoocCounter, CoocCounter, u64)> {
    let display_name = if start_offset == 0 {
        display_file_name(path)
    } else {
        format!("{}@{}M", display_file_name(path), start_offset / (1024 * 1024))
    };
    let chunk_size = end_offset.saturating_sub(start_offset);
    let file_pb = mp.add(ProgressBar::new(chunk_size));
    file_pb.set_style(file_bar_style());
    file_pb.set_message(format!("{display_name} | lines: 0"));
    file_pb.enable_steady_tick(Duration::from_millis(120));

    let mut file =
        File::open(path).with_context(|| format!("入力を開けませんでした: {}", path.display()))?;
    let mut current_offset = start_offset;
    if start_offset > 0 {
        file.seek(SeekFrom::Start(start_offset))?;
    }
    let mut reader = BufReader::with_capacity(1 << 20, file);
    if start_offset > 0 {
        // 先頭チャンク以外の途中行をバイト単位で改行まで読み飛ばし、UTF-8途中シークやチャンク境界の重複を防ぐ
        let mut skip_buf: Vec<u8> = Vec::new();
        let skipped = reader.read_until(b'\n', &mut skip_buf)? as u64;
        current_offset += skipped;
    }
    let mut tokenizer = StatefulTokenizer::new(dict, mode);
    let mut morphemes = MorphemeList::empty(dict);
    let mut counter = CoocCounter::with_max_entries(max_entries);
    let mut case_counter = CoocCounter::with_max_entries(max_entries);
    let mut bigram_counter = CoocCounter::with_max_entries(max_entries);
    let mut trigram_counter = CoocCounter::with_max_entries(max_entries);

    let mut line = String::new();
    let mut lines_read = 0u64;
    let mut pending_bytes = 0u64;
    let mut file_bytes_read = 0u64;
    let mut seg_reading_buf = String::with_capacity(256);
    let mut seg_label_buf = String::with_capacity(256);
    let mut seg_role_buf = String::with_capacity(256);
    let mut seg_digit_buf = String::new();
    let mut seg_batch: Vec<String> = Vec::with_capacity(256);
    let mut seg_file_written = 0usize;

    loop {
        if cancelled.load(AtomicOrdering::Relaxed) {
            break;
        }
        if current_offset >= end_offset {
            break;
        }
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let nb = n as u64;
        current_offset += nb;
        pending_bytes += nb;
        file_bytes_read += nb;
        lines_read += 1;

        let trimmed = line.trim();
        if !trimmed.is_empty() {
            // 長大な記事行（jawiki 等）は seg 抽出向けに句点単位で先頭文を切り出せるようにする
            let seg_candidate = if let Some(sink) = seg_sink {
                if trimmed.len() > sink.max_chars * 6 {
                    trimmed.find('。').map(|idx| &trimmed[..idx + '。'.len_utf8()])
                } else {
                    Some(trimmed)
                }
            } else {
                None
            };
            tokenizer.reset().push_str(trimmed);
            if tokenizer.do_tokenize().is_ok()
                && morphemes.collect_results(&mut tokenizer).is_ok()
            {
                if let Some(sink) = seg_sink {
                    let seg_res = if let Some(cand) = seg_candidate
                        && cand.len() == trimmed.len()
                    {
                        format_seg_line(
                            &morphemes,
                            vocab,
                            sink.min_chars,
                            sink.max_chars,
                            &mut seg_reading_buf,
                            &mut seg_label_buf,
                            &mut seg_role_buf,
                            &mut seg_digit_buf,
                        )
                    } else if let Some(cand) = seg_candidate {
                        // 長大行（jawiki 等）の先頭文のみを別トークナイズして Stage 1 教師データに確保
                        tokenizer.reset().push_str(cand);
                        let res = if tokenizer.do_tokenize().is_ok()
                            && morphemes.collect_results(&mut tokenizer).is_ok()
                        {
                            format_seg_line(
                                &morphemes,
                                vocab,
                                sink.min_chars,
                                sink.max_chars,
                                &mut seg_reading_buf,
                                &mut seg_label_buf,
                                &mut seg_role_buf,
                                &mut seg_digit_buf,
                            )
                        } else {
                            None
                        };
                        // 共起集計用に行全体の形態素列を復元
                        tokenizer.reset().push_str(trimmed);
                        let _ = tokenizer.do_tokenize().is_ok()
                            && morphemes.collect_results(&mut tokenizer).is_ok();
                        res
                    } else {
                        None
                    };
                    if let Some((seg_line, richness)) = seg_res {
                        if !sink.is_full() && seg_file_written < sink.per_file_limit {
                            // 後半に余裕がない場合や通常時は、リッチな文（格助詞・複合名詞・辞書語彙が多い文）を優先採用
                            if richness >= 4 || seg_file_written < sink.per_file_limit / 2 {
                                seg_batch.push(seg_line);
                                seg_file_written += 1;
                                if seg_batch.len() >= 1024 {
                                    sink.write_batch(&seg_batch)?;
                                    seg_batch.clear();
                                }
                            }
                        }
                    } else if seg_candidate.is_some() && seg_label_buf.is_empty() {
                        // OOVや不正記号が先頭付近にあり全く解析できないノイズ行は共起集計からも除外
                        continue;
                    }
                }

                let mut words: Vec<(String, String)> = Vec::new();
                let mut prev_arg: Option<(String, Option<&'static str>)> = None;
                let mut pending_cases: Vec<(String, Option<&'static str>, String)> =
                    Vec::with_capacity(3);
                let mut prev2_bg: Option<(String, Option<&'static str>, bool)> = None;
                let mut prev_bg: Option<(String, Option<&'static str>, bool)> = None;

                for m in morphemes.iter() {
                    let wid = m.word_id();
                    if wid.is_oov() || wid.is_special() {
                        prev_arg = None;
                        pending_cases.clear();
                        prev2_bg = None;
                        prev_bg = None;
                        continue;
                    }
                    let pos = m.part_of_speech();
                    let surf = m.surface();
                    let pos_class = classify_pos_for_cooc(pos, include_affixes);

                    if collect_bigrams || collect_trigrams {
                        let cur_bg: Option<(String, Option<&'static str>, bool)> = match pos_class {
                            CoocPosClass::Class(tok) => {
                                if hybrid_proper && tok != CLASS_NUMERAL {
                                    let df = m.dictionary_form();
                                    if vocab.contains(df) {
                                        Some((df.to_string(), Some(tok), true))
                                    } else {
                                        Some((tok.to_string(), None, true))
                                    }
                                } else {
                                    Some((tok.to_string(), None, true))
                                }
                            }
                            CoocPosClass::Surface => {
                                let df = m.dictionary_form();
                                if vocab.contains(df) {
                                    Some((df.to_string(), None, true))
                                } else {
                                    None
                                }
                            }
                            CoocPosClass::Exclude => {
                                let p0 = pos.first().map(String::as_str).unwrap_or("");
                                if p0 == "助詞" || p0 == "助動詞" || p0 == "代名詞" || p0 == "接続詞" || p0 == "連体詞" {
                                    Some((surf.to_string(), None, false))
                                } else {
                                    None
                                }
                            }
                        };
                        if collect_bigrams
                            && let (
                                Some((p_tok, p_cls, p_content)),
                                Some((c_tok, c_cls, c_content)),
                            ) = (&prev_bg, &cur_bg)
                            && (*p_content || *c_content)
                        {
                            let bg_key = format_bigram_key(p_tok);
                            bigram_counter.add_directed_pair(&bg_key, c_tok);
                            if let Some(pc) = p_cls
                                && c_cls.is_none()
                            {
                                let cls_key = format_bigram_key(pc);
                                bigram_counter.add_directed_pair(&cls_key, c_tok);
                            }
                            if let Some(cc) = c_cls
                                && p_cls.is_none()
                            {
                                bigram_counter.add_directed_pair(&bg_key, cc);
                            }
                        }
                        if collect_trigrams
                            && let (
                                Some((p2_tok, _, p2_content)),
                                Some((p1_tok, _, _)),
                                Some((c_tok, _, c_content)),
                            ) = (&prev2_bg, &prev_bg, &cur_bg)
                            && *p2_content
                            && *c_content
                        {
                            let tg_key = format_trigram_key(p2_tok, p1_tok);
                            trigram_counter.add_directed_pair(&tg_key, c_tok);
                        }
                        prev2_bg = prev_bg;
                        prev_bg = cur_bg;
                    }

                    if collect_case_frames {
                        if is_sudachi_case_particle(pos, &surf) {
                            if let Some((arg, arg_cls)) = prev_arg.take() {
                                if pending_cases.len() >= 3 {
                                    pending_cases.remove(0);
                                }
                                pending_cases.push((arg, arg_cls, surf.to_string()));
                            }
                            continue;
                        }
                    }

                    match pos_class {
                        CoocPosClass::Exclude => {
                            prev_arg = None;
                            if matches!(
                                pos.first().map(String::as_str),
                                Some("補助記号" | "記号" | "接続詞")
                            ) {
                                pending_cases.clear();
                            }
                        }
                        CoocPosClass::Class(tok) => {
                            let (primary, fallback_cls) = if hybrid_proper && tok != CLASS_NUMERAL {
                                let df = m.dictionary_form();
                                if vocab.contains(df) {
                                    (df.to_string(), Some(tok))
                                } else {
                                    (tok.to_string(), None)
                                }
                            } else {
                                (tok.to_string(), None)
                            };
                            words.push((primary.clone(), primary.clone()));
                            if collect_case_frames {
                                prev_arg = Some((primary, fallback_cls));
                            }
                        }
                        CoocPosClass::Surface => {
                            let dict_form = m.dictionary_form();
                            let in_vocab = vocab.contains(dict_form);
                            if in_vocab {
                                words.push((dict_form.to_string(), dict_form.to_string()));
                            }
                            if collect_case_frames {
                                if is_sudachi_predicate_pos(pos) {
                                    if in_vocab {
                                        for (arg, arg_cls, particle) in pending_cases.drain(..) {
                                            let case_key = format_case_key(&arg, &particle);
                                            case_counter.add_directed_pair(&case_key, dict_form);
                                            if let Some(fc) = arg_cls {
                                                let cls_key = format_case_key(fc, &particle);
                                                case_counter.add_directed_pair(&cls_key, dict_form);
                                            }
                                        }
                                    } else {
                                        pending_cases.clear();
                                    }
                                    // サ変名詞は直後に「を/が/に」が来れば項にもなり得るため prev_arg を保持
                                    prev_arg = if in_vocab && is_sudachi_sahen_noun_pos(pos) {
                                        Some((dict_form.to_string(), None))
                                    } else {
                                        None
                                    };
                                } else if pos.first().map(String::as_str) == Some("副詞") {
                                    // 副詞は格助詞と用言の間に入りうるため pending_cases を保持
                                    prev_arg = None;
                                } else {
                                    // 複数格（例: 警察が 容疑者を 逮捕）を拾うため pending_cases は保持
                                    prev_arg = if in_vocab {
                                        Some((dict_form.to_string(), None))
                                    } else {
                                        None
                                    };
                                }
                            }
                        }
                    }
                }
                if words.len() >= 2 {
                    let refs: Vec<(&str, &str)> = words
                        .iter()
                        .map(|(s, l)| (s.as_str(), l.as_str()))
                        .collect();
                    counter.add_sentence_with_lemmas(&refs, window);
                }
            }
        }

        if pending_bytes >= 256 * 1024 || lines_read % 2000 == 0 {
            file_pb.inc(pending_bytes);
            if let Some(pb) = overall_pb {
                pb.inc(pending_bytes);
            }
            processed_bytes_total.fetch_add(pending_bytes, AtomicOrdering::Relaxed);
            pending_bytes = 0;
            file_pb.set_message(format!("{display_name} | lines: {lines_read}"));
        }
    }

    if let Some(sink) = seg_sink
        && !seg_batch.is_empty()
    {
        sink.write_batch(&seg_batch)?;
        seg_batch.clear();
    }

    if pending_bytes > 0 {
        file_pb.inc(pending_bytes);
        if let Some(pb) = overall_pb {
            pb.inc(pending_bytes);
        }
        processed_bytes_total.fetch_add(pending_bytes, AtomicOrdering::Relaxed);
    }

    file_pb.finish_and_clear();
    Ok((counter, case_counter, bigram_counter, trigram_counter, file_bytes_read))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let started = Instant::now();
    let inputs = if cli.inputs.is_empty() {
        vec![PathBuf::from(DEFAULT_INPUT_DIR)]
    } else {
        cli.inputs
    };
    let files = collect_text_files(&inputs)?;
    if files.is_empty() {
        bail!("処理対象のテキストファイルが見つかりませんでした。");
    }

    let mp = MultiProgress::new();
    if cli.no_progress {
        mp.set_draw_target(indicatif::ProgressDrawTarget::hidden());
    }

    let cancelled = Arc::new(AtomicBool::new(false));
    let cancelled_handler = Arc::clone(&cancelled);
    let mp_handler = mp.clone();
    let no_progress = cli.no_progress;
    ctrlc::set_handler(move || {
        if !cancelled_handler.swap(true, AtomicOrdering::SeqCst) {
            log_line(
                &mp_handler,
                no_progress,
                "[中断] Ctrl+C を受信しました。ここまでの集計結果を保存して終了します...",
            );
        }
    })
    .context("Ctrl+C ハンドラの登録に失敗しました")?;

    let (vocab_val, vocab_src) = if let Some(ref sd) = cli.span_dict {
        (load_span_dict_vocab(sd)?, sd.display().to_string())
    } else {
        (
            load_candidate_vocab(&cli.candidates)?,
            cli.candidates.display().to_string(),
        )
    };
    let vocab = Arc::new(vocab_val);
    let mode: Mode = cli.mode.into();
    let include_affixes = cli.include_affixes;
    let hybrid_proper = cli.hybrid_proper;
    log_line(
        &mp,
        no_progress,
        format!(
            "Loaded {} candidate surfaces from {} (mode={:?}, affixes={}, hybrid_proper={})",
            vocab.len(),
            vocab_src,
            cli.mode,
            include_affixes,
            hybrid_proper,
        ),
    );

    let (dict_val, _) = load_dictionary(None, cli.config.as_deref(), None)?;
    let dict = Arc::new(dict_val);

    let file_sizes: Vec<u64> = files
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .collect();
    let total_input_bytes: u64 = file_sizes.iter().sum();
    let total_files = files.len();
    let order = indices_sorted_by_size_desc(&file_sizes);
    const PARALLEL_CHUNK_BYTES: u64 = 64 * 1024 * 1024;
    let mut chunks: Vec<(usize, u64, u64)> = Vec::new();
    for &file_idx in &order {
        let fsize = file_sizes[file_idx];
        if fsize <= PARALLEL_CHUNK_BYTES {
            chunks.push((file_idx, 0, fsize));
        } else {
            let mut off = 0u64;
            while off < fsize {
                let end = (off + PARALLEL_CHUNK_BYTES).min(fsize);
                chunks.push((file_idx, off, end));
                off = end;
            }
        }
    }
    let total_chunks = chunks.len();
    let jobs = if cli.jobs == 0 {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        // SMT による L3 キャッシュ競合を避けるため、物理コア数相当（論理コア数の半分）を既定にする
        (logical / 2).max(1)
    } else {
        cli.jobs
    }
    .min(total_chunks.max(1))
    .max(1);

    log_line(
        &mp,
        no_progress,
        format!(
            "開始: {} ファイル ({} チャンク) / 合計 {:.2} GiB / jobs={}",
            total_files,
            total_chunks,
            (total_input_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            jobs
        ),
    );

    let overall_pb = if total_files > 1 {
        let pb = mp.add(ProgressBar::new(total_input_bytes));
        pb.set_style(overall_bar_style());
        pb.set_message(format!("0/{total_files} files (jobs: {jobs})"));
        pb.enable_steady_tick(Duration::from_millis(120));
        Some(pb)
    } else {
        None
    };

    let next_idx = Arc::new(AtomicUsize::new(0));
    let done_files = Arc::new(AtomicUsize::new(0));
    let processed_bytes_total = Arc::new(AtomicU64::new(0));
    let finished_flag = Arc::new(AtomicBool::new(false));

    // 10秒ごとに進捗サマリを出力するレポータースレッド（非TTY環境でも進捗を確認可能）
    let reporter_handle = {
        let done_files = Arc::clone(&done_files);
        let processed_bytes_total = Arc::clone(&processed_bytes_total);
        let finished_flag = Arc::clone(&finished_flag);
        let mp = mp.clone();
        std::thread::spawn(move || {
            while !finished_flag.load(AtomicOrdering::Relaxed) {
                for _ in 0..100 {
                    if finished_flag.load(AtomicOrdering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                let done = done_files.load(AtomicOrdering::Relaxed);
                let bytes_done = processed_bytes_total.load(AtomicOrdering::Relaxed);
                let elapsed = started.elapsed().as_secs_f64().max(0.001);
                let pct = if total_input_bytes > 0 {
                    (bytes_done as f64) * 100.0 / (total_input_bytes as f64)
                } else {
                    100.0
                };
                let mib_per_sec = (bytes_done as f64) / (1024.0 * 1024.0) / elapsed;
                let eta_secs = if bytes_done > 0 && bytes_done < total_input_bytes {
                    ((total_input_bytes - bytes_done) as f64) / ((bytes_done as f64) / elapsed)
                } else {
                    0.0
                };
                log_line(
                    &mp,
                    no_progress,
                    format!(
                        "[進捗] {done}/{total_files} files | {:.2}/{:.2} GiB ({pct:.1}%) | {mib_per_sec:.1} MiB/s | elapsed {} | ETA {}",
                        (bytes_done as f64) / (1024.0 * 1024.0 * 1024.0),
                        (total_input_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                        format_eta(elapsed),
                        format_eta(eta_secs),
                    ),
                );
            }
        })
    };
    let collect_case_frames = !cli.no_case_frames;
    let collect_bigrams = !cli.no_bigrams;
    let collect_trigrams = cli.trigram_output.is_some();
    let max_entries = cli.max_entries;
    let seg_sink = if let Some(ref seg_path) = cli.seg_output {
        Some(Arc::new(SegSink::new(
            seg_path,
            cli.seg_max_sentences,
            total_files,
            cli.seg_min_chars,
            cli.seg_max_chars,
        )?))
    } else {
        None
    };
    let mut handles = Vec::with_capacity(jobs);
    for _ in 0..jobs {
        let files = files.clone();
        let chunks = chunks.clone();
        let next_idx = Arc::clone(&next_idx);
        let done_files = Arc::clone(&done_files);
        let processed_bytes_total = Arc::clone(&processed_bytes_total);
        let cancelled = Arc::clone(&cancelled);
        let mp = mp.clone();
        let overall_pb = overall_pb.clone();
        let dict = Arc::clone(&dict);
        let vocab = Arc::clone(&vocab);
        let window = cli.window;
        let seg_sink = seg_sink.clone();
        handles.push(std::thread::spawn(
            move || -> Result<(CoocCounter, CoocCounter, CoocCounter, CoocCounter)> {
                let mut local = CoocCounter::with_max_entries(max_entries);
                let mut local_case = CoocCounter::with_max_entries(max_entries);
                let mut local_bigram = CoocCounter::with_max_entries(max_entries);
                let mut local_trigram = CoocCounter::with_max_entries(max_entries);
                loop {
                    if cancelled.load(AtomicOrdering::Relaxed) {
                        break;
                    }
                    let pos = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                    if pos >= chunks.len() {
                        break;
                    }
                    let (file_idx, start_off, end_off) = chunks[pos];
                    let path = &files[file_idx];
                    let (c, cc, bg, tg, _read_bytes) = process_file(
                        path,
                        start_off,
                        end_off,
                        &dict,
                        &vocab,
                        mode,
                        include_affixes,
                        hybrid_proper,
                        window,
                        collect_case_frames,
                        collect_bigrams,
                        collect_trigrams,
                        max_entries,
                        seg_sink.as_deref(),
                        &cancelled,
                        &mp,
                        overall_pb.as_ref(),
                        &processed_bytes_total,
                    )?;
                    local.merge(c);
                    if collect_case_frames {
                        local_case.merge(cc);
                    }
                    if collect_bigrams {
                        local_bigram.merge(bg);
                    }
                    if collect_trigrams {
                        local_trigram.merge(tg);
                    }

                    let done = done_files.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                    if let Some(pb) = overall_pb.as_ref() {
                        pb.set_message(format!("{done}/{total_files} files (jobs: {jobs})"));
                    }
                }
                Ok((local, local_case, local_bigram, local_trigram))
            },
        ));
    }

    let mut merged = CoocCounter::with_max_entries(max_entries);
    let mut merged_case = CoocCounter::with_max_entries(max_entries);
    let mut merged_bigram = CoocCounter::with_max_entries(max_entries);
    let mut merged_trigram = CoocCounter::with_max_entries(max_entries);
    for h in handles {
        let (c, cc, bg, tg) = h.join().map_err(|_| anyhow::anyhow!("worker panicked"))??;
        merged.merge(c);
        if collect_case_frames {
            merged_case.merge(cc);
        }
        if collect_bigrams {
            merged_bigram.merge(bg);
        }
        if collect_trigrams {
            merged_trigram.merge(tg);
        }
    }
    finished_flag.store(true, AtomicOrdering::Relaxed);
    let _ = reporter_handle.join();

    if let Some(pb) = overall_pb {
        pb.finish_and_clear();
    }

    eprintln!("TSV 書き出し中...");
    let was_cancelled = cancelled.load(AtomicOrdering::Relaxed);
    let written = merged.write_tsv(&cli.output, cli.min_count)?;
    let case_written = if collect_case_frames {
        Some(merged_case.write_case_frame_tsv(&cli.case_output, cli.min_count)?)
    } else {
        None
    };
    let bigram_written = if collect_bigrams {
        Some(merged_bigram.write_tsv(&cli.bigram_output, cli.min_count)?)
    } else {
        None
    };
    let trigram_written = if let Some(ref tg_out) = cli.trigram_output {
        Some(merged_trigram.write_tsv(tg_out, cli.min_count)?)
    } else {
        None
    };
    if was_cancelled {
        eprintln!(
            "[INTERRUPTED] {} (partial pairs saved: {}, elapsed {:.1}s)",
            cli.output.display(),
            written,
            started.elapsed().as_secs_f64()
        );
        if let Some(cw) = case_written {
            eprintln!(
                "[INTERRUPTED] {} (partial case-frame pairs saved: {})",
                cli.case_output.display(),
                cw
            );
        }
        if let Some(bw) = bigram_written {
            eprintln!(
                "[INTERRUPTED] {} (partial bigram pairs saved: {})",
                cli.bigram_output.display(),
                bw
            );
        }
        if let (Some(tg_out), Some(tw)) = (&cli.trigram_output, trigram_written) {
            eprintln!(
                "[INTERRUPTED] {} (partial trigram pairs saved: {})",
                tg_out.display(),
                tw
            );
        }
    } else {
        eprintln!(
            "[DONE] {} (pairs: {}, elapsed {:.1}s)",
            cli.output.display(),
            written,
            started.elapsed().as_secs_f64()
        );
        if let Some(cw) = case_written {
            eprintln!(
                "[DONE] {} (case-frame pairs: {})",
                cli.case_output.display(),
                cw
            );
        }
        if let Some(bw) = bigram_written {
            eprintln!(
                "[DONE] {} (bigram pairs: {})",
                cli.bigram_output.display(),
                bw
            );
        }
        if let (Some(tg_out), Some(tw)) = (&cli.trigram_output, trigram_written) {
            eprintln!(
                "[DONE] {} (trigram pairs: {})",
                tg_out.display(),
                tw
            );
        }
        if let (Some(seg_out), Some(sink)) = (&cli.seg_output, &seg_sink) {
            sink.flush()?;
            eprintln!(
                "[DONE] {} (seg sentences: {})",
                seg_out.display(),
                sink.written.load(AtomicOrdering::Relaxed)
            );
        }
    }
    // 巨大 HashMap（数千万件の Box<str>）の個別 HeapFree による終了待ち（Windows で数分〜十数分）を回避し、
    // 書き出し・フラッシュ完了後のメモリ回収は OS のプロセス終了処理に任せる。
    std::mem::forget((
        merged,
        merged_case,
        merged_bigram,
        merged_trigram,
        vocab,
        dict,
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_match_pipeline() {
        let cli = Cli::try_parse_from(["prog"]).unwrap();
        assert!(cli.inputs.is_empty());
        assert_eq!(cli.candidates, PathBuf::from("dict/ime_candidates.tsv"));
        assert_eq!(cli.output, PathBuf::from("dict/ime_cooccurrences.tsv"));
        assert_eq!(cli.window, 2);
        assert_eq!(cli.min_count, 5);
        assert!(!cli.no_progress);
    }
}
