//! Sudachi 辞書をベースにした日本語 IME 用辞書・モデル構築ツールの共通ライブラリ。
//!
//! ## パイプライン全体とモジュール対応
//! 1. **コーパス抽出・形態素解析**:
//!    - 本モジュール（`lib.rs`）: Wikimedia CirrusSearch JSON/bz2/gz からの年別テキスト抽出（`jawiki-text-extractor` 用）
//!    - [`reading_counter`]: Sudachi による読み頻度カウント（`corpus-counter` 用）
//!    - [`variants`]: Sudachi 辞書ロード・かな変換・ファイル収集などの共通ユーティリティ
//! 2. **Stage (1) かな分割（Char-BiLSTM `BSEG` v2 INT8）**:
//!    - [`bilstm_seg`]: 2 層 Char-BiLSTM 推論と N-best スパン分割（`BilstmSegmenter`）
//! 3. **Stage (2) 表記ゆれグループ辞書・展開（`span_dict.db`, Schema v5）**:
//!    - [`span_dict`]: `RoleFlag` + `role_mask: u64` による表記ゆれ辞書構築と 3 段階統合エンジン（`SpanExpandEngine`）
//!    - [`numeral`]: 動的複合数詞解析・連続数詞正規化
//!    - [`rewriter`]: 同音インターリーブ・数値/日付時刻短縮・カタカナ/記号変換
//! 4. **Stage (3) 文脈リランキング・SKK 辞書出力**:
//!    - [`ppmi`]: Mode B 共起・格フレーム・バイグラム（PPMI / Interpolated Kneser-Ney）集計・正規化ユーティリティ
//!    - [`sqlite_dict`]: `PpmiReranker` を含むリランカー DB 参照および共通設定定義
//!    - [`skk`]: `span_dict.db` からの SKK テキスト辞書・SQLite DB 生成（`skk-dict-builder` 用）
//!
//! ## 改造の入り口
//! - Wikipedia 脚注除去ルールを変えたい場合: 本ファイル内の `strip_wiki_references` 付近
//! - Stage (1) かな分割推論を変えたい場合: [`bilstm_seg`]
//! - Stage (2) 表記ゆれ辞書・ロール評価・3 段階統合を変えたい場合: [`span_dict`]
//! - 数詞変換・Rewriter ルールを変えたい場合: [`numeral`] / [`rewriter`]
//! - Stage (3) 共起・格フレーム・バイグラムリランキングを変えたい場合: [`ppmi`] / [`sqlite_dict`]


pub mod bilstm_seg;
pub mod models;
pub mod numeral;
pub mod ppmi;
pub mod reading_counter;
pub mod rewriter;
pub mod skk;
pub mod span_dict;
pub mod sqlite_dict;
pub mod variants;

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use bzip2::read::MultiBzDecoder;
use flate2::read::MultiGzDecoder;
use serde::de::{self, Deserialize, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};

const IO_BUF_SIZE: usize = 256 * 1024;
pub const DEFAULT_YEAR_FIELD: &str = "create_timestamp";
pub const DEFAULT_YEAR_PREFIX: &str = "jawiki_";
pub const UNKNOWN_YEAR: &str = "unknown";
pub const DEFAULT_BATCH_FLUSH_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldSelection {
    Selected(Vec<String>),
    All,
}

impl FieldSelection {
    pub fn from_fields(fields: Vec<String>) -> Self {
        let mut deduped = Vec::new();
        for f in fields {
            if !f.is_empty() && !deduped.contains(&f) {
                deduped.push(f);
            }
        }
        if deduped.is_empty() {
            deduped.push("text".to_string());
        }
        Self::Selected(deduped)
    }
}

#[derive(Debug, Clone)]
pub struct ExtractOptions {
    pub fields: FieldSelection,
    pub separator: String,
    pub skip_empty: bool,
    pub trim: bool,
    pub strip_references: bool,
    pub group_by_year: bool,
    pub year_field: String,
}

impl ExtractOptions {
    fn active_year_field(&self) -> Option<&str> {
        if self.group_by_year && !self.year_field.is_empty() {
            Some(self.year_field.as_str())
        } else {
            None
        }
    }
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            fields: FieldSelection::Selected(vec!["text".to_string()]),
            separator: "\n".to_string(),
            skip_empty: true,
            trim: false,
            strip_references: true,
            group_by_year: true,
            year_field: DEFAULT_YEAR_FIELD.to_string(),
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ExtractStats {
    pub records_seen: u64,
    pub values_written: u64,
    pub bytes_written: u64,
    pub per_field_counts: BTreeMap<String, u64>,
    pub per_year_field_counts: BTreeMap<String, BTreeMap<String, u64>>,
}

impl ExtractStats {
    pub fn add(&mut self, other: &ExtractStats) {
        self.records_seen += other.records_seen;
        self.values_written += other.values_written;
        self.bytes_written += other.bytes_written;
        for (field, count) in &other.per_field_counts {
            *self.per_field_counts.entry(field.clone()).or_insert(0) += *count;
        }
        for (year, field_counts) in &other.per_year_field_counts {
            let entry = self.per_year_field_counts.entry(year.clone()).or_default();
            for (field, count) in field_counts {
                *entry.entry(field.clone()).or_insert(0) += *count;
            }
        }
    }
}

/// Destination for per-field (optionally per-year) extracted byte slices.
pub trait FieldSink {
    fn write_field(&mut self, year: Option<&str>, field: &str, data: &[u8]) -> io::Result<()>;

    fn finish_record(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<S: FieldSink + ?Sized> FieldSink for &mut S {
    fn write_field(&mut self, year: Option<&str>, field: &str, data: &[u8]) -> io::Result<()> {
        (**self).write_field(year, field, data)
    }

    fn finish_record(&mut self) -> io::Result<()> {
        (**self).finish_record()
    }
}

/// Lazily opens and buffers one output file per `(year, field)` (or per `field` when ungrouped).
pub struct FieldFileSink {
    path_resolver: Box<dyn Fn(Option<&str>, &str) -> PathBuf + Send>,
    writers: BTreeMap<String, BTreeMap<String, (PathBuf, BufWriter<File>)>>,
}

impl FieldFileSink {
    pub fn new(path_resolver: impl Fn(Option<&str>, &str) -> PathBuf + Send + 'static) -> Self {
        Self {
            path_resolver: Box::new(path_resolver),
            writers: BTreeMap::new(),
        }
    }

    pub fn flush_all(&mut self) -> Result<()> {
        for (year_key, fields) in &mut self.writers {
            for (field, (path, writer)) in fields {
                writer.flush().with_context(|| {
                    if year_key.is_empty() {
                        format!(
                            "フィールド `{field}` の出力ファイル書き込みに失敗しました: {}",
                            path.display()
                        )
                    } else {
                        format!(
                            "年 `{year_key}` / フィールド `{field}` の出力ファイル書き込みに失敗しました: {}",
                            path.display()
                        )
                    }
                })?;
            }
        }
        Ok(())
    }

    pub fn output_files(&self) -> Vec<(Option<&str>, &str, &Path)> {
        let mut out = Vec::new();
        for (year_key, fields) in &self.writers {
            let year = if year_key.is_empty() {
                None
            } else {
                Some(year_key.as_str())
            };
            for (field, (path, _)) in fields {
                out.push((year, field.as_str(), path.as_path()));
            }
        }
        out
    }
}

impl FieldSink for FieldFileSink {
    fn write_field(&mut self, year: Option<&str>, field: &str, data: &[u8]) -> io::Result<()> {
        let year_key = year.unwrap_or("");
        if let Some((_, writer)) = self
            .writers
            .get_mut(year_key)
            .and_then(|fields| fields.get_mut(field))
        {
            return writer.write_all(data);
        }

        let path = (self.path_resolver)(year, field);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(&path)?;
        let fields_map = self.writers.entry(year_key.to_string()).or_default();
        fields_map.insert(
            field.to_string(),
            (path, BufWriter::with_capacity(IO_BUF_SIZE, file)),
        );
        let (_, writer) = fields_map.get_mut(field).expect("writer just inserted");
        writer.write_all(data)
    }
}

/// Buffers per-`(year, field)` writes locally and flushes complete records atomically
/// into a shared `Mutex<S>` sink to minimize lock contention during parallel file extraction.
pub struct BatchingSink<'a, S: FieldSink> {
    shared: &'a Mutex<S>,
    buffers: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    buffered_bytes: usize,
    flush_threshold: usize,
}

impl<'a, S: FieldSink> BatchingSink<'a, S> {
    pub fn new(shared: &'a Mutex<S>, flush_threshold: usize) -> Self {
        Self {
            shared,
            buffers: BTreeMap::new(),
            buffered_bytes: 0,
            flush_threshold,
        }
    }

    pub fn flush(&mut self) -> io::Result<()> {
        if self.buffered_bytes == 0 {
            return Ok(());
        }
        let mut guard = self
            .shared
            .lock()
            .map_err(|_| io::Error::other("sink mutex poisoned"))?;
        for (year_key, fields) in &mut self.buffers {
            let year = if year_key.is_empty() {
                None
            } else {
                Some(year_key.as_str())
            };
            for (field, buf) in fields {
                if !buf.is_empty() {
                    guard.write_field(year, field, buf)?;
                    buf.clear();
                }
            }
        }
        self.buffered_bytes = 0;
        Ok(())
    }
}

impl<S: FieldSink> FieldSink for BatchingSink<'_, S> {
    fn write_field(&mut self, year: Option<&str>, field: &str, data: &[u8]) -> io::Result<()> {
        let year_key = year.unwrap_or("");
        if let Some(buf) = self
            .buffers
            .get_mut(year_key)
            .and_then(|fields| fields.get_mut(field))
        {
            buf.extend_from_slice(data);
        } else {
            self.buffers
                .entry(year_key.to_string())
                .or_default()
                .entry(field.to_string())
                .or_default()
                .extend_from_slice(data);
        }
        self.buffered_bytes += data.len();
        Ok(())
    }

    fn finish_record(&mut self) -> io::Result<()> {
        if self.buffered_bytes >= self.flush_threshold {
            self.flush()?;
        }
        Ok(())
    }
}

/// Wraps a `Read` to report raw (compressed) bytes read for accurate progress bars.
struct ProgressReader<R, F> {
    inner: R,
    on_bytes: F,
}

impl<R: Read, F: FnMut(u64)> Read for ProgressReader<R, F> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            (self.on_bytes)(n as u64);
        }
        Ok(n)
    }
}

/// Opens a file and wraps it with transparent bzip2 / gzip decompression
/// detected via magic bytes or file extension, reporting raw bytes read.
pub fn open_json_reader_with_progress<F>(
    path: &Path,
    on_bytes: F,
) -> Result<(Box<dyn BufRead>, u64)>
where
    F: FnMut(u64) + 'static,
{
    let file = File::open(path)
        .with_context(|| format!("入力ファイルを開けませんでした: {}", path.display()))?;
    let file_size = file.metadata().map(|m| m.len()).unwrap_or(0);

    let progress_reader = ProgressReader {
        inner: file,
        on_bytes,
    };
    let mut buf_file = BufReader::with_capacity(IO_BUF_SIZE, progress_reader);

    let magic = buf_file
        .fill_buf()
        .with_context(|| format!("入力ファイルの読み込みに失敗しました: {}", path.display()))?;

    let is_bz2 = magic.starts_with(b"BZh") || has_ext_ignore_case(path, "bz2");
    let is_gz = magic.starts_with(&[0x1f, 0x8b]) || has_ext_ignore_case(path, "gz");

    let reader: Box<dyn BufRead> = if is_bz2 {
        let decoder = MultiBzDecoder::new(buf_file);
        Box::new(BufReader::with_capacity(IO_BUF_SIZE, decoder))
    } else if is_gz {
        let decoder = MultiGzDecoder::new(buf_file);
        Box::new(BufReader::with_capacity(IO_BUF_SIZE, decoder))
    } else {
        Box::new(buf_file)
    };

    Ok((reader, file_size))
}

/// Extracts fields from `input_path` into `sink`, invoking progress callbacks.
pub fn extract_file_to_sink<S, FB, FR>(
    input_path: &Path,
    sink: &mut S,
    options: &ExtractOptions,
    on_bytes: FB,
    on_record: FR,
) -> Result<ExtractStats>
where
    S: FieldSink,
    FB: FnMut(u64) + 'static,
    FR: FnMut(&ExtractStats),
{
    let (reader, _) = open_json_reader_with_progress(input_path, on_bytes)?;
    extract_from_reader_with_progress(reader, sink, options, on_record)
        .with_context(|| format!("JSONの解析に失敗しました: {}", input_path.display()))
}

/// Sanitizes a JSON field name so it is safe to embed in Windows/POSIX file names.
pub fn sanitize_field_name(field: &str) -> String {
    let mut out = String::with_capacity(field.len());
    for ch in field.chars() {
        if matches!(
            ch,
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' | '\0'..='\x1f'
        ) {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    let trimmed = out.trim_matches(|c: char| c == ' ' || c == '.');
    if trimmed.is_empty() {
        "field".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Derives a per-field `.txt` output path from an input file path.
/// Example: `jawiki_content-20261129-00011.json.bz2` + field `text`
/// -> `jawiki_content-20261129-00011.text.txt`
pub fn field_output_path_for_input(input: &Path, output_dir: Option<&Path>, field: &str) -> PathBuf {
    let file_name = input
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    let mut stem = file_name;
    for comp_ext in [".bz2", ".gz"] {
        if let Some(stripped) = strip_suffix_ignore_case(stem, comp_ext) {
            stem = stripped;
            break;
        }
    }
    for json_ext in [".json", ".jsonl", ".ndjson"] {
        if let Some(stripped) = strip_suffix_ignore_case(stem, json_ext) {
            stem = stripped;
            break;
        }
    }

    let safe_field = sanitize_field_name(field);
    let out_name = format!("{stem}.{safe_field}.txt");
    let candidate = match output_dir {
        Some(dir) => dir.join(&out_name),
        None => input.with_file_name(&out_name),
    };

    if candidate == input {
        let fallback = format!("{stem}.{safe_field}.extracted.txt");
        match output_dir {
            Some(dir) => dir.join(fallback),
            None => input.with_file_name(fallback),
        }
    } else {
        candidate
    }
}

/// Extracts a 4-digit year from a timestamp/date/year string.
/// Examples:
/// - `"2026-11-29T12:34:56Z"` -> `Some("2026")`
/// - `"2024-10-19"` -> `Some("2024")`
/// - `"2025/01/15"` -> `Some("2025")`
/// - `"20261129"` -> `Some("2026")`
/// - `"2025"` -> `Some("2025")`
pub fn extract_year(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() < 4 || !bytes[..4].iter().all(u8::is_ascii_digit) {
        return None;
    }
    if bytes.len() == 4
        || !bytes[4].is_ascii_digit()
        || (bytes.len() == 8 && bytes.iter().all(u8::is_ascii_digit))
    {
        Some(trimmed[..4].to_string())
    } else {
        None
    }
}

/// Derives a year-grouped `.txt` output path without `-o` (`jawiki_<year>.<field>.txt`).
/// Examples:
/// - `output_dir = Some("out")`, `year = "2026"`, `field = "text"` -> `out/jawiki_2026.text.txt`
/// - `output_dir = None`, `fallback_dir = "data"`, `year = "2025"`, `field = "title"` -> `data/jawiki_2025.title.txt`
pub fn field_output_path_for_year(
    output_dir: Option<&Path>,
    fallback_dir: &Path,
    year: &str,
    field: &str,
) -> PathBuf {
    let safe_year = sanitize_field_name(year);
    let safe_field = sanitize_field_name(field);
    let out_name = format!("{DEFAULT_YEAR_PREFIX}{safe_year}.{safe_field}.txt");
    let dir = output_dir.unwrap_or(fallback_dir);
    if dir.as_os_str().is_empty() {
        PathBuf::from(out_name)
    } else {
        dir.join(out_name)
    }
}

/// Derives a year-grouped output path from a `-o / --output` base path.
/// Examples:
/// - `out/jawiki.txt` + `2026` + `text` -> `out/jawiki.2026.text.txt`
/// - `out/jawiki` + `2026` + `title` -> `out/jawiki.2026.title.txt`
/// - `out/data.tsv` + `2025` + `text` -> `out/data.2025.text.tsv`
pub fn field_output_path_for_merged_by_year(base: &Path, year: &str, field: &str) -> PathBuf {
    let safe_year = sanitize_field_name(year);
    let safe_field = sanitize_field_name(field);
    let file_name = base
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    let out_name = match file_name.rfind('.') {
        Some(dot) if dot > 0 => {
            let (stem, ext) = file_name.split_at(dot);
            format!("{stem}.{safe_year}.{safe_field}{ext}")
        }
        _ => format!("{file_name}.{safe_year}.{safe_field}.txt"),
    };

    base.with_file_name(out_name)
}

/// Derives a per-field output path from a `-o / --output` base path.
/// Examples:
/// - `jawiki.txt` + `text` -> `jawiki.text.txt`
/// - `jawiki` + `title` -> `jawiki.title.txt`
/// - `out/data.tsv` + `text` -> `out/data.text.tsv`
pub fn field_output_path_for_merged(base: &Path, field: &str) -> PathBuf {
    let safe_field = sanitize_field_name(field);
    let file_name = base
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    let out_name = match file_name.rfind('.') {
        Some(dot) if dot > 0 => {
            let (stem, ext) = file_name.split_at(dot);
            format!("{stem}.{safe_field}{ext}")
        }
        _ => format!("{file_name}.{safe_field}.txt"),
    };

    base.with_file_name(out_name)
}

/// Resolves input paths:
/// - Existing directories are expanded (sorted) to supported JSON / compressed JSON files.
/// - Patterns containing glob wildcards (`*`, `?`, `[`) are expanded (sorted) to matching files.
/// - Regular file paths are kept as-is.
pub fn collect_input_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for path in inputs {
        if path.is_dir() {
            let mut dir_files = Vec::new();
            for entry in fs::read_dir(path).with_context(|| {
                format!("ディレクトリを読み込めませんでした: {}", path.display())
            })? {
                let entry = entry?;
                let p = entry.path();
                if p.is_file() && is_supported_json_file(&p) {
                    dir_files.push(p);
                }
            }
            dir_files.sort();
            push_unique(&mut files, dir_files);
        } else if !path.exists()
            && let Some(pattern) = path.to_str()
            && has_glob_pattern(pattern)
        {
            let mut matched = Vec::new();
            for entry in glob::glob(pattern)
                .with_context(|| format!("不正なワイルドカードパターンです: {pattern}"))?
            {
                let p = entry.with_context(|| {
                    format!("ワイルドカード展開中の読み込みエラー: {pattern}")
                })?;
                if p.is_file() {
                    matched.push(p);
                }
            }
            if matched.is_empty() {
                bail!("ワイルドカードに一致するファイルが見つかりませんでした: {pattern}");
            }
            matched.sort();
            push_unique(&mut files, matched);
        } else {
            push_unique(&mut files, vec![path.clone()]);
        }
    }
    Ok(files)
}

fn has_glob_pattern(s: &str) -> bool {
    s.contains('*') || s.contains('?') || s.contains('[')
}

fn push_unique(dest: &mut Vec<PathBuf>, items: Vec<PathBuf>) {
    for item in items {
        if !dest.contains(&item) {
            dest.push(item);
        }
    }
}

pub fn is_supported_json_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".json")
        || lower.ends_with(".jsonl")
        || lower.ends_with(".ndjson")
        || lower.ends_with(".json.bz2")
        || lower.ends_with(".jsonl.bz2")
        || lower.ends_with(".ndjson.bz2")
        || lower.ends_with(".json.gz")
        || lower.ends_with(".jsonl.gz")
        || lower.ends_with(".ndjson.gz")
}

/// Unescapes common escape sequences (`\n`, `\r`, `\t`, `\\`) for CLI separator strings.
pub fn unescape_separator(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Streams JSON records from `reader` and writes extracted fields to `sink`.
pub fn extract_from_reader<R: BufRead, S: FieldSink>(
    reader: R,
    sink: &mut S,
    options: &ExtractOptions,
) -> Result<ExtractStats> {
    extract_from_reader_with_progress(reader, sink, options, |_| {})
}

/// Streams JSON records from `reader` and writes extracted fields to `sink`,
/// calling `on_record` after each record.
pub fn extract_from_reader_with_progress<R: BufRead, S: FieldSink, F: FnMut(&ExtractStats)>(
    mut reader: R,
    sink: &mut S,
    options: &ExtractOptions,
    mut on_record: F,
) -> Result<ExtractStats> {
    strip_utf8_bom(&mut reader)?;

    let first_byte = peek_first_non_ws_byte(&mut reader)?;
    let Some(first_byte) = first_byte else {
        return Ok(ExtractStats::default());
    };

    if first_byte == b'[' {
        let mut stats = ExtractStats::default();
        let mut de = serde_json::Deserializer::from_reader(reader);
        let seed = ArrayStreamSeed {
            options,
            sink,
            stats: &mut stats,
            on_record: &mut on_record,
        };
        seed.deserialize(&mut de)?;
        de.end()?;
        return Ok(stats);
    }

    extract_line_or_stream(reader, sink, options, on_record)
}

fn extract_line_or_stream<R: BufRead, S: FieldSink, F: FnMut(&ExtractStats)>(
    mut reader: R,
    sink: &mut S,
    options: &ExtractOptions,
    mut on_record: F,
) -> Result<ExtractStats> {
    let mut stats = ExtractStats::default();
    let mut buf = String::new();
    let mut line_no: u64 = 0;

    loop {
        buf.clear();
        let bytes_read = reader.read_line(&mut buf)?;
        if bytes_read == 0 {
            break;
        }
        line_no += 1;

        if buf.trim().is_empty() {
            continue;
        }

        let seed = ObjectFieldsSeed {
            selection: &options.fields,
            year_field: options.active_year_field(),
        };
        let mut de = serde_json::Deserializer::from_str(&buf);
        match seed.deserialize(&mut de) {
            Ok(extracted) => match de.end() {
                Ok(()) => {
                    stats.records_seen += 1;
                    write_record_fields(sink, extracted, options, &mut stats)?;
                    on_record(&stats);
                }
                Err(_) => {
                    let mut rest = buf.as_bytes();
                    parse_concatenated_slice(
                        &mut rest,
                        sink,
                        options,
                        &mut stats,
                        &mut on_record,
                    )?;
                }
            },
            Err(err) if err.is_eof() => {
                let start_line = line_no;
                loop {
                    let more = reader.read_line(&mut buf)?;
                    if more == 0 {
                        return Err(err).with_context(|| {
                            format!("{start_line}行目付近のJSONが途中で終了しています")
                        });
                    }
                    line_no += 1;

                    let seed = ObjectFieldsSeed {
                        selection: &options.fields,
                        year_field: options.active_year_field(),
                    };
                    let mut de = serde_json::Deserializer::from_str(&buf);
                    match seed.deserialize(&mut de) {
                        Ok(extracted) => match de.end() {
                            Ok(()) => {
                                stats.records_seen += 1;
                                write_record_fields(sink, extracted, options, &mut stats)?;
                                on_record(&stats);
                                break;
                            }
                            Err(_) => {
                                let mut rest = buf.as_bytes();
                                parse_concatenated_slice(
                                    &mut rest,
                                    sink,
                                    options,
                                    &mut stats,
                                    &mut on_record,
                                )?;
                                break;
                            }
                        },
                        Err(next_err) if next_err.is_eof() => continue,
                        Err(next_err) => {
                            return Err(next_err).with_context(|| {
                                format!("{start_line}〜{line_no}行目のJSON解析エラー")
                            });
                        }
                    }
                }
            }
            Err(err) => {
                return Err(err).with_context(|| format!("{line_no}行目のJSON解析エラー"));
            }
        }
    }

    Ok(stats)
}

fn parse_concatenated_slice<S: FieldSink, F: FnMut(&ExtractStats)>(
    slice: &mut &[u8],
    sink: &mut S,
    options: &ExtractOptions,
    stats: &mut ExtractStats,
    on_record: &mut F,
) -> Result<()> {
    loop {
        while let Some(&b) = slice.first() {
            if b.is_ascii_whitespace() {
                *slice = &slice[1..];
            } else {
                break;
            }
        }
        if slice.is_empty() {
            break;
        }

        let seed = ObjectFieldsSeed {
            selection: &options.fields,
            year_field: options.active_year_field(),
        };
        let mut de = serde_json::Deserializer::from_reader(SliceReader(slice));
        let extracted = seed.deserialize(&mut de)?;
        stats.records_seen += 1;
        write_record_fields(sink, extracted, options, stats)?;
        on_record(stats);
    }
    Ok(())
}

struct SliceReader<'a, 'b>(&'a mut &'b [u8]);

impl Read for SliceReader<'_, '_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = buf.len().min(self.0.len());
        buf[..n].copy_from_slice(&self.0[..n]);
        *self.0 = &self.0[n..];
        Ok(n)
    }
}

enum FieldKey<'a> {
    Selected(&'a str),
    Owned(String),
}

impl FieldKey<'_> {
    fn as_str(&self) -> &str {
        match self {
            FieldKey::Selected(s) => s,
            FieldKey::Owned(s) => s.as_str(),
        }
    }
}

/// Strips Wikipedia CirrusSearch footnote/reference sections starting at a `^`
/// backlink marker (e.g. ` ^ 著者名...`, ` ^ a b ...`, `\n^ ...`).
/// Preserves inline exponents/expressions such as `10^6`, `m^2`, or `[^a-z]`.
pub fn strip_wiki_references(text: &str) -> &str {
    for (idx, _) in text.match_indices('^') {
        let prev = text[..idx].chars().next_back();
        let next = text[idx + 1..].chars().next();

        let prev_ok = match prev {
            None => true,
            Some(c) => {
                c.is_whitespace()
                    || matches!(
                        c,
                        '。' | '．' | '！' | '？' | '!' | '?' | '」' | '』' | '）' | ')' | '】' | ']'
                    )
            }
        };
        let next_ok = match next {
            None => true,
            Some(c) => c.is_whitespace(),
        };

        if prev_ok && next_ok {
            return text[..idx].trim_end();
        }
    }
    text
}

struct ExtractedRecord<'a> {
    fields: Vec<(FieldKey<'a>, String)>,
    year: Option<String>,
}

impl Default for ExtractedRecord<'_> {
    fn default() -> Self {
        Self {
            fields: Vec::new(),
            year: None,
        }
    }
}

fn write_record_fields<S: FieldSink>(
    sink: &mut S,
    extracted: ExtractedRecord<'_>,
    options: &ExtractOptions,
    stats: &mut ExtractStats,
) -> io::Result<()> {
    if extracted.fields.is_empty() {
        return Ok(());
    }
    let year_opt = if options.group_by_year {
        Some(extracted.year.as_deref().unwrap_or(UNKNOWN_YEAR))
    } else {
        None
    };

    let mut wrote_any = false;
    for (field_key, raw) in extracted.fields {
        let field = field_key.as_str();
        let mut text = raw.as_str();
        if options.strip_references && field == "text" {
            text = strip_wiki_references(text);
        }
        if options.trim {
            text = text.trim();
        }
        if options.skip_empty && text.trim().is_empty() {
            continue;
        }

        sink.write_field(year_opt, field, text.as_bytes())?;
        sink.write_field(year_opt, field, options.separator.as_bytes())?;
        wrote_any = true;

        stats.values_written += 1;
        stats.bytes_written += (text.len() + options.separator.len()) as u64;
        if let Some(count) = stats.per_field_counts.get_mut(field) {
            *count += 1;
        } else {
            stats.per_field_counts.insert(field.to_string(), 1);
        }
        if let Some(year) = year_opt {
            if let Some(count) = stats
                .per_year_field_counts
                .get_mut(year)
                .and_then(|m| m.get_mut(field))
            {
                *count += 1;
            } else {
                stats
                    .per_year_field_counts
                    .entry(year.to_string())
                    .or_default()
                    .insert(field.to_string(), 1);
            }
        }
    }
    if wrote_any {
        sink.finish_record()?;
    }
    Ok(())
}

fn strip_utf8_bom<R: BufRead>(reader: &mut R) -> io::Result<()> {
    const BOM: &[u8] = b"\xEF\xBB\xBF";
    let buf = reader.fill_buf()?;
    if buf.starts_with(BOM) {
        reader.consume(BOM.len());
    }
    Ok(())
}

fn peek_first_non_ws_byte<R: BufRead>(reader: &mut R) -> io::Result<Option<u8>> {
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(None);
        }
        let mut ws_count = 0;
        for &b in buf {
            if b.is_ascii_whitespace() {
                ws_count += 1;
            } else {
                reader.consume(ws_count);
                return Ok(Some(b));
            }
        }
        reader.consume(ws_count);
    }
}

fn has_ext_ignore_case(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn strip_suffix_ignore_case<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    if s.len() >= suffix.len() {
        let split_at = s.len() - suffix.len();
        if s.is_char_boundary(split_at) && s[split_at..].eq_ignore_ascii_case(suffix) {
            return Some(&s[..split_at]);
        }
    }
    None
}

// --- Streaming Serde seeds (zero allocation for skipped fields) ---

struct ArrayStreamSeed<'a, S, F> {
    options: &'a ExtractOptions,
    sink: &'a mut S,
    stats: &'a mut ExtractStats,
    on_record: &'a mut F,
}

impl<'de, S: FieldSink, F: FnMut(&ExtractStats)> DeserializeSeed<'de>
    for ArrayStreamSeed<'_, S, F>
{
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_seq(self)
    }
}

impl<'de, S: FieldSink, F: FnMut(&ExtractStats)> Visitor<'de> for ArrayStreamSeed<'_, S, F> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON array of objects")
    }

    fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while let Some(extracted) = seq.next_element_seed(ObjectFieldsSeed {
            selection: &self.options.fields,
            year_field: self.options.active_year_field(),
        })? {
            self.stats.records_seen += 1;
            write_record_fields(self.sink, extracted, self.options, self.stats)
                .map_err(de::Error::custom)?;
            (self.on_record)(self.stats);
        }
        Ok(())
    }
}

struct ObjectFieldsSeed<'a> {
    selection: &'a FieldSelection,
    year_field: Option<&'a str>,
}

impl<'de, 'a> DeserializeSeed<'de> for ObjectFieldsSeed<'a> {
    type Value = ExtractedRecord<'a>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de, 'a> Visitor<'de> for ObjectFieldsSeed<'a> {
    type Value = ExtractedRecord<'a>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut record = ExtractedRecord::default();
        while let Some(matched_key) = map.next_key_seed(KeySelectSeed {
            selection: self.selection,
            year_field: self.year_field,
        })? {
            match matched_key {
                KeyMatch::Skip => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
                KeyMatch::ExtractOnly(field_key) => {
                    if let Some(value) = map.next_value_seed(OptionalValueSeed)? {
                        record.fields.push((field_key, value));
                    }
                }
                KeyMatch::YearOnly => {
                    if let Some(value) = map.next_value_seed(OptionalValueSeed)?
                        && record.year.is_none()
                    {
                        record.year = extract_year(&value);
                    }
                }
                KeyMatch::ExtractAndYear(field_key) => {
                    if let Some(value) = map.next_value_seed(OptionalValueSeed)? {
                        if record.year.is_none() {
                            record.year = extract_year(&value);
                        }
                        record.fields.push((field_key, value));
                    }
                }
            }
        }
        Ok(record)
    }

    fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(ExtractedRecord::default())
    }
    fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(ExtractedRecord::default())
    }
    fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(ExtractedRecord::default())
    }
    fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(ExtractedRecord::default())
    }
    fn visit_str<E>(self, _: &str) -> std::result::Result<Self::Value, E> {
        Ok(ExtractedRecord::default())
    }
    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(ExtractedRecord::default())
    }
    fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(ExtractedRecord::default())
    }
    fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(ExtractedRecord::default())
    }
}

enum KeyMatch<'a> {
    Skip,
    ExtractOnly(FieldKey<'a>),
    YearOnly,
    ExtractAndYear(FieldKey<'a>),
}

struct KeySelectSeed<'a> {
    selection: &'a FieldSelection,
    year_field: Option<&'a str>,
}

impl<'de, 'a> DeserializeSeed<'de> for KeySelectSeed<'a> {
    type Value = KeyMatch<'a>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl<'de, 'a> Visitor<'de> for KeySelectSeed<'a> {
    type Value = KeyMatch<'a>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON object key")
    }

    fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
        let is_year = self.year_field.is_some_and(|yf| yf == v);
        let selected = match self.selection {
            FieldSelection::Selected(fields) => fields
                .iter()
                .find(|f| f.as_str() == v)
                .map(|f| FieldKey::Selected(f.as_str())),
            FieldSelection::All => Some(FieldKey::Owned(v.to_owned())),
        };
        Ok(match (selected, is_year) {
            (Some(key), true) => KeyMatch::ExtractAndYear(key),
            (Some(key), false) => KeyMatch::ExtractOnly(key),
            (None, true) => KeyMatch::YearOnly,
            (None, false) => KeyMatch::Skip,
        })
    }

    fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E> {
        let is_year = self.year_field.is_some_and(|yf| yf == v.as_str());
        let selected = match self.selection {
            FieldSelection::Selected(fields) => fields
                .iter()
                .find(|f| f.as_str() == v.as_str())
                .map(|f| FieldKey::Selected(f.as_str())),
            FieldSelection::All => Some(FieldKey::Owned(v)),
        };
        Ok(match (selected, is_year) {
            (Some(key), true) => KeyMatch::ExtractAndYear(key),
            (Some(key), false) => KeyMatch::ExtractOnly(key),
            (None, true) => KeyMatch::YearOnly,
            (None, false) => KeyMatch::Skip,
        })
    }
}

struct OptionalValueSeed;

impl<'de> DeserializeSeed<'de> for OptionalValueSeed {
    type Value = Option<String>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for OptionalValueSeed {
    type Value = Option<String>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("any JSON value")
    }

    fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
        Ok(Some(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E> {
        Ok(Some(v))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E>(self, v: bool) -> std::result::Result<Self::Value, E> {
        Ok(Some(v.to_string()))
    }

    fn visit_i64<E>(self, v: i64) -> std::result::Result<Self::Value, E> {
        Ok(Some(v.to_string()))
    }

    fn visit_u64<E>(self, v: u64) -> std::result::Result<Self::Value, E> {
        Ok(Some(v.to_string()))
    }

    fn visit_f64<E>(self, v: f64) -> std::result::Result<Self::Value, E> {
        Ok(Some(v.to_string()))
    }

    fn visit_seq<A>(self, seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let value =
            serde_json::Value::deserialize(de::value::SeqAccessDeserializer::new(seq))?;
        serde_json::to_string(&value)
            .map(Some)
            .map_err(de::Error::custom)
    }

    fn visit_map<A>(self, map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let value =
            serde_json::Value::deserialize(de::value::MapAccessDeserializer::new(map))?;
        serde_json::to_string(&value)
            .map(Some)
            .map_err(de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bzip2::Compression as BzCompression;
    use bzip2::write::BzEncoder;
    use flate2::Compression as GzCompression;
    use flate2::write::GzEncoder;
    use std::io::Cursor;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct MemorySink {
        buffers: BTreeMap<(Option<String>, String), Vec<u8>>,
    }

    impl MemorySink {
        fn text(&self, field: &str) -> String {
            self.text_for(None, field)
        }

        fn text_for(&self, year: Option<&str>, field: &str) -> String {
            self.buffers
                .get(&(year.map(str::to_owned), field.to_string()))
                .map(|b| String::from_utf8(b.clone()).unwrap())
                .unwrap_or_default()
        }
    }

    impl FieldSink for MemorySink {
        fn write_field(&mut self, year: Option<&str>, field: &str, data: &[u8]) -> io::Result<()> {
            self.buffers
                .entry((year.map(str::to_owned), field.to_string()))
                .or_default()
                .extend_from_slice(data);
            Ok(())
        }
    }

    fn ungrouped_options(fields: FieldSelection) -> ExtractOptions {
        ExtractOptions {
            fields,
            group_by_year: false,
            ..ExtractOptions::default()
        }
    }

    #[test]
    fn extracts_multiple_selected_fields_separately() {
        let input = concat!(
            r#"{"index":{"_type":"page","_id":"1"}}"#, "\n",
            r#"{"title":"日本","text":"日本は東アジアに位置する島国である。","version":1}"#, "\n",
            r#"{"index":{"_type":"page","_id":"2"}}"#, "\n",
            r#"{"title":"空白","text":"   "}"#, "\n",
            r#"{"title":"Rust","text":"Rustはシステムプログラミング言語である。"}"#, "\n",
        );

        let options = ungrouped_options(FieldSelection::from_fields(vec![
            "title".to_string(),
            "text".to_string(),
        ]));

        let mut sink = MemorySink::default();
        let stats = extract_from_reader(Cursor::new(input), &mut sink, &options).unwrap();

        assert_eq!(stats.records_seen, 5);
        assert_eq!(stats.values_written, 5);
        assert_eq!(stats.per_field_counts.get("title"), Some(&3));
        assert_eq!(stats.per_field_counts.get("text"), Some(&2));
        assert_eq!(sink.text("title"), "日本\n空白\nRust\n");
        assert_eq!(
            sink.text("text"),
            "日本は東アジアに位置する島国である。\nRustはシステムプログラミング言語である。\n"
        );
    }

    #[test]
    fn groups_extracted_fields_by_create_timestamp_year_by_default() {
        let input = concat!(
            r#"{"index":{"_type":"page","_id":"1"}}"#, "\n",
            r#"{"create_timestamp":"2026-01-10T00:00:00Z","title":"記事2026","text":"2026年の本文"}"#, "\n",
            r#"{"text":"2025年の本文","title":"記事2025","create_timestamp":"2025-11-16T14:43:45Z"}"#, "\n",
            r#"{"create_timestamp":"2026-08-01T12:00:00Z","title":"記事2026その2","text":"2026年の2件目"}"#, "\n",
            r#"{"create_timestamp":"2024-10-19T01:36:50Z","title":"記事2024","text":"2024年の本文"}"#, "\n",
            r#"{"title":"年なし","text":"初出年がない本文"}"#, "\n",
        );

        let options = ExtractOptions {
            fields: FieldSelection::from_fields(vec!["title".to_string(), "text".to_string()]),
            ..ExtractOptions::default()
        };

        let mut sink = MemorySink::default();
        let stats = extract_from_reader(Cursor::new(input), &mut sink, &options).unwrap();

        assert_eq!(stats.records_seen, 6);
        assert_eq!(stats.values_written, 10);
        assert_eq!(
            sink.text_for(Some("2026"), "title"),
            "記事2026\n記事2026その2\n"
        );
        assert_eq!(
            sink.text_for(Some("2026"), "text"),
            "2026年の本文\n2026年の2件目\n"
        );
        assert_eq!(sink.text_for(Some("2025"), "title"), "記事2025\n");
        assert_eq!(sink.text_for(Some("2025"), "text"), "2025年の本文\n");
        assert_eq!(sink.text_for(Some("2024"), "text"), "2024年の本文\n");
        assert_eq!(sink.text_for(Some("unknown"), "title"), "年なし\n");
        assert_eq!(sink.text_for(Some("unknown"), "text"), "初出年がない本文\n");
        assert_eq!(
            stats
                .per_year_field_counts
                .get("2026")
                .and_then(|m| m.get("text")),
            Some(&2)
        );
        assert_eq!(
            stats
                .per_year_field_counts
                .get("unknown")
                .and_then(|m| m.get("text")),
            Some(&1)
        );
    }

    #[test]
    fn extracts_year_field_itself_while_grouping_by_year() {
        let input = concat!(
            r#"{"create_timestamp":"2025-05-01T00:00:00Z","text":"A"}"#, "\n",
            r#"{"text":"B","create_timestamp":"2024-02-03T04:05:06Z"}"#, "\n",
        );

        let options = ExtractOptions {
            fields: FieldSelection::from_fields(vec![
                "create_timestamp".to_string(),
                "text".to_string(),
            ]),
            ..ExtractOptions::default()
        };
        let mut sink = MemorySink::default();
        extract_from_reader(Cursor::new(input), &mut sink, &options).unwrap();

        assert_eq!(
            sink.text_for(Some("2025"), "create_timestamp"),
            "2025-05-01T00:00:00Z\n"
        );
        assert_eq!(sink.text_for(Some("2025"), "text"), "A\n");
        assert_eq!(
            sink.text_for(Some("2024"), "create_timestamp"),
            "2024-02-03T04:05:06Z\n"
        );
        assert_eq!(sink.text_for(Some("2024"), "text"), "B\n");
    }

    #[test]
    fn extracts_year_from_various_formats() {
        assert_eq!(extract_year("2026-11-29T12:34:56Z"), Some("2026".into()));
        assert_eq!(extract_year("2024-10-19"), Some("2024".into()));
        assert_eq!(extract_year("2025/01/15"), Some("2025".into()));
        assert_eq!(extract_year(" 2023 "), Some("2023".into()));
        assert_eq!(extract_year("20221129"), Some("2022".into()));
        assert_eq!(extract_year("2026年1月"), Some("2026".into()));
        assert_eq!(extract_year("123"), None);
        assert_eq!(extract_year("1700000000"), None);
        assert_eq!(extract_year("abcd-01-01"), None);
        assert_eq!(extract_year(""), None);
    }

    #[test]
    fn extracts_all_fields_from_json_array() {
        let input = r#"
        [
            {"id": 1, "title": "A", "body": "最初の記事", "tags": ["x", "y"]},
            {"id": 2, "title": null, "body": "2番目の記事"}
        ]
        "#;

        let options = ungrouped_options(FieldSelection::All);
        let mut sink = MemorySink::default();
        let stats = extract_from_reader(Cursor::new(input), &mut sink, &options).unwrap();

        assert_eq!(stats.records_seen, 2);
        assert_eq!(sink.text("id"), "1\n2\n");
        assert_eq!(sink.text("title"), "A\n");
        assert_eq!(sink.text("body"), "最初の記事\n2番目の記事\n");
        assert_eq!(sink.text("tags"), "[\"x\",\"y\"]\n");
    }

    #[test]
    fn extracts_pretty_printed_and_bom_without_duplicates() {
        let input = "\u{FEFF}{\n  \"title\": \"A\",\n  \"text\": \"一行目\\n二行目\"\n}\n{\n  \"title\": \"B\",\n  \"text\": \"次のオブジェクト\"\n}\n";
        let options = ungrouped_options(FieldSelection::from_fields(vec![
            "title".to_string(),
            "text".to_string(),
        ]));

        let mut sink = MemorySink::default();
        let stats = extract_from_reader(Cursor::new(input), &mut sink, &options).unwrap();

        assert_eq!(stats.records_seen, 2);
        assert_eq!(sink.text("title"), "A\nB\n");
        assert_eq!(sink.text("text"), "一行目\n二行目\n次のオブジェクト\n");
    }

    #[test]
    fn extracts_multistream_bz2_grouped_by_year_files_and_reports_progress() {
        let dir = tempfile::tempdir().unwrap();

        let bz2_path = dir.path().join("jawiki_content-20261129-00011.json.bz2");
        let mut bz2_bytes = Vec::new();
        {
            let mut enc1 = BzEncoder::new(&mut bz2_bytes, BzCompression::fast());
            enc1.write_all(
                "{\"create_timestamp\":\"2026-02-01T00:00:00Z\",\"title\":\"T1\",\"text\":\"ストリーム1\"}\n"
                    .as_bytes(),
            )
            .unwrap();
            enc1.finish().unwrap();
        }
        {
            let mut enc2 = BzEncoder::new(&mut bz2_bytes, BzCompression::fast());
            enc2.write_all(
                "{\"create_timestamp\":\"2025-07-01T00:00:00Z\",\"title\":\"T2\",\"text\":\"ストリーム2\"}\n"
                    .as_bytes(),
            )
            .unwrap();
            enc2.finish().unwrap();
        }
        let expected_size = bz2_bytes.len() as u64;
        fs::write(&bz2_path, bz2_bytes).unwrap();

        let options = ExtractOptions {
            fields: FieldSelection::from_fields(vec!["title".to_string(), "text".to_string()]),
            ..ExtractOptions::default()
        };

        let bytes_read = Arc::new(Mutex::new(0u64));
        let bytes_read_cb = Arc::clone(&bytes_read);
        let mut record_callbacks = 0u64;

        let out_dir = dir.path().join("out");
        let out_dir_clone = out_dir.clone();
        let mut sink = FieldFileSink::new(move |year, field| {
            field_output_path_for_year(
                Some(&out_dir_clone),
                Path::new(""),
                year.unwrap_or(UNKNOWN_YEAR),
                field,
            )
        });

        let stats = extract_file_to_sink(
            &bz2_path,
            &mut sink,
            &options,
            move |delta| {
                *bytes_read_cb.lock().unwrap() += delta;
            },
            |_| {
                record_callbacks += 1;
            },
        )
        .unwrap();
        sink.flush_all().unwrap();

        assert_eq!(stats.records_seen, 2);
        assert_eq!(record_callbacks, 2);
        assert_eq!(*bytes_read.lock().unwrap(), expected_size);

        assert_eq!(
            fs::read_to_string(out_dir.join("jawiki_2026.title.txt")).unwrap(),
            "T1\n"
        );
        assert_eq!(
            fs::read_to_string(out_dir.join("jawiki_2026.text.txt")).unwrap(),
            "ストリーム1\n"
        );
        assert_eq!(
            fs::read_to_string(out_dir.join("jawiki_2025.title.txt")).unwrap(),
            "T2\n"
        );
        assert_eq!(
            fs::read_to_string(out_dir.join("jawiki_2025.text.txt")).unwrap(),
            "ストリーム2\n"
        );
    }

    #[test]
    fn batching_sink_aggregates_multiple_threads_by_year() {
        let dir = tempfile::tempdir().unwrap();
        let out_dir = dir.path().join("out");
        let out_dir_clone = out_dir.clone();

        let shared = Mutex::new(FieldFileSink::new(move |year, field| {
            field_output_path_for_year(
                Some(&out_dir_clone),
                Path::new(""),
                year.unwrap_or(UNKNOWN_YEAR),
                field,
            )
        }));

        let inputs = [
            "{\"create_timestamp\":\"2026-01-01T00:00:00Z\",\"text\":\"A1\"}\n{\"create_timestamp\":\"2025-01-01T00:00:00Z\",\"text\":\"B1\"}\n",
            "{\"create_timestamp\":\"2026-06-01T00:00:00Z\",\"text\":\"A2\"}\n{\"create_timestamp\":\"2025-06-01T00:00:00Z\",\"text\":\"B2\"}\n",
        ];
        let options = ExtractOptions::default();

        let shared_ref = &shared;
        let options_ref = &options;
        std::thread::scope(|s| {
            for data in inputs {
                s.spawn(move || {
                    let mut batch = BatchingSink::new(shared_ref, 16);
                    extract_from_reader(Cursor::new(data), &mut batch, options_ref).unwrap();
                    batch.flush().unwrap();
                });
            }
        });
        shared.into_inner().unwrap().flush_all().unwrap();

        let mut lines_2026: Vec<String> = fs::read_to_string(out_dir.join("jawiki_2026.text.txt"))
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        lines_2026.sort();
        assert_eq!(lines_2026, vec!["A1", "A2"]);

        let mut lines_2025: Vec<String> = fs::read_to_string(out_dir.join("jawiki_2025.text.txt"))
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        lines_2025.sort();
        assert_eq!(lines_2025, vec!["B1", "B2"]);
    }

    #[test]
    fn extracts_gz_and_concatenated_single_line() {
        let dir = tempfile::tempdir().unwrap();
        let gz_path = dir.path().join("sample.json.gz");
        let mut gz_bytes = Vec::new();
        {
            let mut enc = GzEncoder::new(&mut gz_bytes, GzCompression::fast());
            enc.write_all(r#"{"text":"最初"}{"title":"skip"}{"text":"最後"}"#.as_bytes())
                .unwrap();
            enc.finish().unwrap();
        }
        fs::write(&gz_path, gz_bytes).unwrap();

        let mut sink = MemorySink::default();
        let stats = extract_file_to_sink(
            &gz_path,
            &mut sink,
            &ungrouped_options(FieldSelection::from_fields(vec!["text".to_string()])),
            |_| {},
            |_| {},
        )
        .unwrap();
        assert_eq!(stats.records_seen, 3);
        assert_eq!(sink.text("text"), "最初\n最後\n");
    }

    #[test]
    fn derives_output_paths_and_sanitizes_field_names() {
        let input = Path::new("dumps/jawiki_content-20261129-00011.json.bz2");
        assert_eq!(
            field_output_path_for_input(input, None, "text"),
            PathBuf::from("dumps/jawiki_content-20261129-00011.text.txt")
        );
        assert_eq!(
            field_output_path_for_input(input, Some(Path::new("out")), "opening:text"),
            PathBuf::from("out/jawiki_content-20261129-00011.opening_text.txt")
        );
        assert_eq!(
            field_output_path_for_merged(Path::new("out/jawiki.txt"), "title"),
            PathBuf::from("out/jawiki.title.txt")
        );
        assert_eq!(
            field_output_path_for_merged(Path::new("out/jawiki"), "text"),
            PathBuf::from("out/jawiki.text.txt")
        );
        assert_eq!(
            field_output_path_for_year(Some(Path::new("out")), Path::new("data"), "2026", "text"),
            PathBuf::from("out/jawiki_2026.text.txt")
        );
        assert_eq!(
            field_output_path_for_year(None, Path::new("data"), "2025", "opening:text"),
            PathBuf::from("data/jawiki_2025.opening_text.txt")
        );
        assert_eq!(
            field_output_path_for_year(None, Path::new(""), "2024", "text"),
            PathBuf::from("jawiki_2024.text.txt")
        );
        assert_eq!(
            field_output_path_for_merged_by_year(Path::new("out/jawiki.txt"), "2026", "text"),
            PathBuf::from("out/jawiki.2026.text.txt")
        );
        assert_eq!(
            field_output_path_for_merged_by_year(Path::new("out/jawiki"), "2025", "title"),
            PathBuf::from("out/jawiki.2025.title.txt")
        );
        assert_eq!(
            field_output_path_for_merged_by_year(Path::new("out/data.tsv"), "2024", "text"),
            PathBuf::from("out/data.2024.text.tsv")
        );
    }

    #[test]
    fn strips_wiki_references_by_default_and_preserves_when_disabled() {
        assert_eq!(
            strip_wiki_references("日本は東アジアの島国である。 ^ 脚注1 ^ a b 脚注2"),
            "日本は東アジアの島国である。"
        );
        assert_eq!(
            strip_wiki_references("面積は10^6 km^2であり、[^a-z]を使う。 ^ 出典情報"),
            "面積は10^6 km^2であり、[^a-z]を使う。"
        );
        assert_eq!(strip_wiki_references("本文。^ 脚注1"), "本文。");
        assert_eq!(strip_wiki_references("^ 脚注のみ"), "");

        let input = concat!(
            r#"{"title":"a ^ b","text":"本文です。 ^ 脚注1 ^ a b 脚注2"}"#,
            "\n",
            r#"{"title":"脚注のみ","text":"^ 脚注だけ"}"#,
            "\n",
        );

        // Default: strip_references = true (only applied to `text`, not `title`)
        let options_strip = ungrouped_options(FieldSelection::from_fields(vec![
            "title".to_string(),
            "text".to_string(),
        ]));
        let mut sink = MemorySink::default();
        extract_from_reader(Cursor::new(input), &mut sink, &options_strip).unwrap();
        assert_eq!(sink.text("title"), "a ^ b\n脚注のみ\n");
        assert_eq!(sink.text("text"), "本文です。\n");

        // Disabled: strip_references = false
        let options_keep = ExtractOptions {
            strip_references: false,
            ..options_strip
        };
        let mut sink_keep = MemorySink::default();
        extract_from_reader(Cursor::new(input), &mut sink_keep, &options_keep).unwrap();
        assert_eq!(
            sink_keep.text("text"),
            "本文です。 ^ 脚注1 ^ a b 脚注2\n^ 脚注だけ\n"
        );
    }

    #[test]
    fn expands_glob_wildcards_in_sorted_order() {
        let dir = tempfile::tempdir().unwrap();
        let f2 = dir.path().join("jawiki_content-20261129-00012.json.bz2");
        let f1 = dir.path().join("jawiki_content-20261129-00011.json.bz2");
        let other = dir.path().join("other.json.bz2");
        fs::write(&f2, b"").unwrap();
        fs::write(&f1, b"").unwrap();
        fs::write(&other, b"").unwrap();

        let pattern = dir.path().join("jawiki_content-20261129-*.json.bz2");
        let found = collect_input_files(&[pattern]).unwrap();
        assert_eq!(found, vec![f1, f2]);

        let missing = dir.path().join("jawiki_content-99999999-*.json.bz2");
        assert!(collect_input_files(&[missing]).is_err());
    }

    #[test]
    fn unescapes_separator() {
        assert_eq!(unescape_separator(r"\n\n"), "\n\n");
        assert_eq!(unescape_separator(r"\r\n---\t\\"), "\r\n---\t\\");
    }
}
