//! 読み・表記・Sudachi 文脈 ID（`left_id`, `right_id`）・6 階層品詞・Mode A/B/C 分割数の
//! カウンタおよび TSV ライタを提供するモジュール。
//!
//! ## 設計のポイント
//! - 高速集計用 [`WordIdCounter`]: 解析中は Sudachi の `WordId`（`u32`）単位でカウントし、
//!   全コーパス解析後に 1 回だけ辞書から読み・表記・品詞・A/B/C 分割数を解決することで、
//!   文字列アロケーションとハッシュ計算のコストを大幅に削減しています。
//! - 汎用カウンタ [`ReadingCounter`]: `pos-aggregator` など、文字列ベースの集約・ソート・TSV 出力に使用します。
//!
//! ## 改造ポイント
//! - 出力 TSV のソート順を追加・変更したい場合: [`ReadingSortOrder`] と `write_tsv` 内のソート比較
//! - Mode A/B/C 分割数の算出方法を変えたい場合: `WordIdCounter::into_reading_counter` 付近

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use sudachi::analysis::Mode;
use sudachi::analysis::stateful_tokenizer::StatefulTokenizer;
use sudachi::dic::dictionary::JapaneseDictionary;
use sudachi::dic::subset::InfoSubset;
use sudachi::dic::word_id::WordId;
use sudachi::prelude::MorphemeList;
use sudachi::sentence_splitter::{SentenceSplitter, SplitSentences};

use crate::variants::{format_pos, is_katakana_reading, katakana_to_hiragana};

const IO_BUF_SIZE: usize = 256 * 1024;
const MAX_CHUNK_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReadingSortOrder {
    /// `reading` 昇順 → `left_id` 昇順 → `right_id` 昇順 → `pos` 昇順 → `surface` 昇順
    #[default]
    Reading,
    /// `(reading, left_id, right_id, pos)` グループ内の `count` 降順（グループ間は `reading` → `left_id` → `right_id` → `pos` 昇順）
    GroupCount,
    /// 全体の `count` 降順
    Count,
}

#[derive(Debug, Clone)]
pub struct ReadingOptions {
    pub mode: Mode,
    pub katakana_reading_only: bool,
    pub convert_to_hiragana: bool,
    pub exclude_pos: Vec<String>,
    pub min_count: u64,
    pub min_variants: usize,
    pub sort: ReadingSortOrder,
    pub write_header: bool,
}

impl Default for ReadingOptions {
    fn default() -> Self {
        Self {
            mode: Mode::C,
            katakana_reading_only: true,
            convert_to_hiragana: false,
            exclude_pos: Vec::new(),
            min_count: 1,
            min_variants: 1,
            sort: ReadingSortOrder::Reading,
            write_header: true,
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReadingAnalyzeStats {
    pub lines_processed: u64,
    pub bytes_read: u64,
    pub tokens_seen: u64,
    pub tokens_counted: u64,
}

impl ReadingAnalyzeStats {
    pub fn add(&mut self, other: &ReadingAnalyzeStats) {
        self.lines_processed += other.lines_processed;
        self.bytes_read += other.bytes_read;
        self.tokens_seen += other.tokens_seen;
        self.tokens_counted += other.tokens_counted;
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReadingWriteStats {
    pub groups_written: u64,
    pub rows_written: u64,
    pub total_count_written: u64,
}

/// Precomputed allow-table and 6-level POS labels indexed by Sudachi `pos_id`.
#[derive(Debug, Clone)]
pub struct PosIdFilter {
    allowed: Vec<bool>,
    pos6: Vec<String>,
}

impl PosIdFilter {
    pub fn from_dictionary(dict: &JapaneseDictionary, exclude_pos: &[String]) -> Self {
        let pos_list = &dict.grammar().pos_list;
        let mut allowed = Vec::with_capacity(pos_list.len());
        let mut pos6 = Vec::with_capacity(pos_list.len());
        for comps in pos_list.iter() {
            let major = comps.first().map(String::as_str).unwrap_or("");
            allowed.push(!exclude_pos.iter().any(|ex| ex == major));
            pos6.push(format_pos(comps, 6));
        }
        Self { allowed, pos6 }
    }

    #[inline]
    pub fn is_allowed(&self, pos_id: u16) -> bool {
        self.allowed.get(pos_id as usize).copied().unwrap_or(false)
    }

    #[inline]
    pub fn pos6_of(&self, pos_id: u16) -> &str {
        self.pos6
            .get(pos_id as usize)
            .map(String::as_str)
            .unwrap_or("*,*,*,*,*,*")
    }

    pub fn num_pos_ids(&self) -> usize {
        self.allowed.len()
    }
}

/// Sudachi split counts for Mode A, B, and C (each >= 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitCounts {
    pub a: u16,
    pub b: u16,
    pub c: u16,
}

impl SplitCounts {
    #[inline]
    pub fn new(a: usize, b: usize, c: usize) -> Self {
        Self {
            a: u16::try_from(a.max(1)).unwrap_or(u16::MAX),
            b: u16::try_from(b.max(1)).unwrap_or(u16::MAX),
            c: u16::try_from(c.max(1)).unwrap_or(u16::MAX),
        }
    }

    #[inline]
    pub fn from_word_info(info: &sudachi::dic::word_info::WordInfo) -> Self {
        Self::new(
            info.a_unit_split().len(),
            info.b_unit_split().len(),
            info.c_unit_split().len(),
        )
    }

    #[inline]
    fn merge_min(&mut self, other: Self) {
        self.a = self.a.min(other.a.max(1));
        self.b = self.b.min(other.b.max(1));
        self.c = self.c.min(other.c.max(1));
    }
}

impl Default for SplitCounts {
    fn default() -> Self {
        Self { a: 1, b: 1, c: 1 }
    }
}

type SurfaceCountsMap = HashMap<Box<str>, (u64, SplitCounts)>;
type ReadingMap = HashMap<Box<str>, SurfaceCountsMap>;
type PosReadingMap = HashMap<Box<str>, ReadingMap>;

/// Counts `(left_id, right_id, pos, reading, surface)` occurrences together with Sudachi Mode A/B/C split counts.
#[derive(Debug, Default, Clone)]
pub struct ReadingCounter {
    by_ctx: HashMap<(i16, i16), PosReadingMap>,
}

impl ReadingCounter {
    pub fn new() -> Self {
        Self {
            by_ctx: HashMap::new(),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        left_id: i16,
        right_id: i16,
        pos: &str,
        reading: &str,
        surface: &str,
        count: u64,
        splits: SplitCounts,
    ) {
        let splits = SplitCounts {
            a: splits.a.max(1),
            b: splits.b.max(1),
            c: splits.c.max(1),
        };
        let pos_map = self.by_ctx.entry((left_id, right_id)).or_default();
        if let Some(reading_map) = pos_map.get_mut(pos) {
            if let Some(variants) = reading_map.get_mut(reading) {
                if let Some((c, s)) = variants.get_mut(surface) {
                    *c += count;
                    s.merge_min(splits);
                } else {
                    variants.insert(surface.into(), (count, splits));
                }
            } else {
                let mut variants = HashMap::with_capacity(1);
                variants.insert(surface.into(), (count, splits));
                reading_map.insert(reading.into(), variants);
            }
        } else {
            let mut variants = HashMap::with_capacity(1);
            variants.insert(surface.into(), (count, splits));
            let mut reading_map = HashMap::with_capacity(1);
            reading_map.insert(reading.into(), variants);
            pos_map.insert(pos.into(), reading_map);
        }
    }

    pub fn merge_from(&mut self, other: ReadingCounter) {
        if self.by_ctx.is_empty() {
            self.by_ctx = other.by_ctx;
            return;
        }
        for (ctx_ids, src_pos_map) in other.by_ctx {
            if let Some(dst_pos_map) = self.by_ctx.get_mut(&ctx_ids) {
                for (pos, src_readings) in src_pos_map {
                    if let Some(dst_readings) = dst_pos_map.get_mut(&pos) {
                        for (reading, src_variants) in src_readings {
                            if let Some(dst_variants) = dst_readings.get_mut(&reading) {
                                for (surface, (count, splits)) in src_variants {
                                    if let Some((c, s)) = dst_variants.get_mut(&surface) {
                                        *c += count;
                                        s.merge_min(splits);
                                    } else {
                                        dst_variants.insert(surface, (count, splits));
                                    }
                                }
                            } else {
                                dst_readings.insert(reading, src_variants);
                            }
                        }
                    } else {
                        dst_pos_map.insert(pos, src_readings);
                    }
                }
            } else {
                self.by_ctx.insert(ctx_ids, src_pos_map);
            }
        }
    }

    /// Writes `reading\tsurface\tleft_id\tright_id\tpos\tsplit_a\tsplit_b\tsplit_c\tcount` rows.
    pub fn write_tsv<W: Write>(
        &self,
        writer: W,
        options: &ReadingOptions,
    ) -> Result<ReadingWriteStats> {
        self.write_tsv_inner(writer, options, false)
    }

    /// Writes `reading\tsurface\tpos_id\tpos\tsplit_a\tsplit_b\tsplit_c\tcount` rows
    /// (for merged outputs where `left_id == right_id == pos_id`).
    pub fn write_single_pos_tsv<W: Write>(
        &self,
        writer: W,
        options: &ReadingOptions,
    ) -> Result<ReadingWriteStats> {
        self.write_tsv_inner(writer, options, true)
    }

    fn write_tsv_inner<W: Write>(
        &self,
        mut writer: W,
        options: &ReadingOptions,
        single_pos_id: bool,
    ) -> Result<ReadingWriteStats> {
        struct Row<'a> {
            reading: String,
            surface: &'a str,
            left_id: i16,
            right_id: i16,
            pos: &'a str,
            splits: SplitCounts,
            count: u64,
        }

        let mut rows: Vec<Row<'_>> = Vec::new();
        let mut groups_written: u64 = 0;

        for (&(left_id, right_id), pos_map) in &self.by_ctx {
            for (pos, reading_map) in pos_map {
                for (raw_reading, variants_map) in reading_map {
                    let mut variants: Vec<(&str, u64, SplitCounts)> = variants_map
                        .iter()
                        .filter(|&(_, &(c, _))| c >= options.min_count)
                        .map(|(s, &(c, sc))| (s.as_ref(), c, sc))
                        .collect();
                    if variants.len() < options.min_variants {
                        continue;
                    }
                    groups_written += 1;

                    let reading = if options.convert_to_hiragana {
                        katakana_to_hiragana(raw_reading)
                    } else {
                        raw_reading.to_string()
                    };

                    for (surface, count, splits) in variants.drain(..) {
                        rows.push(Row {
                            reading: reading.clone(),
                            surface,
                            left_id,
                            right_id,
                            pos: pos.as_ref(),
                            splits,
                            count,
                        });
                    }
                }
            }
        }

        match options.sort {
            ReadingSortOrder::Reading => rows.sort_unstable_by(|a, b| {
                a.reading
                    .cmp(&b.reading)
                    .then_with(|| a.left_id.cmp(&b.left_id))
                    .then_with(|| a.right_id.cmp(&b.right_id))
                    .then_with(|| a.pos.cmp(b.pos))
                    .then_with(|| a.surface.cmp(b.surface))
            }),
            ReadingSortOrder::GroupCount => rows.sort_unstable_by(|a, b| {
                a.reading
                    .cmp(&b.reading)
                    .then_with(|| a.left_id.cmp(&b.left_id))
                    .then_with(|| a.right_id.cmp(&b.right_id))
                    .then_with(|| a.pos.cmp(b.pos))
                    .then_with(|| b.count.cmp(&a.count))
                    .then_with(|| a.surface.cmp(b.surface))
            }),
            ReadingSortOrder::Count => rows.sort_unstable_by(|a, b| {
                b.count
                    .cmp(&a.count)
                    .then_with(|| a.reading.cmp(&b.reading))
                    .then_with(|| a.left_id.cmp(&b.left_id))
                    .then_with(|| a.right_id.cmp(&b.right_id))
                    .then_with(|| a.pos.cmp(b.pos))
                    .then_with(|| a.surface.cmp(b.surface))
            }),
        }

        if options.write_header {
            if single_pos_id {
                writer.write_all(
                    b"reading\tsurface\tpos_id\tpos\tsplit_a\tsplit_b\tsplit_c\tcount\n",
                )?;
            } else {
                writer.write_all(
                    b"reading\tsurface\tleft_id\tright_id\tpos\tsplit_a\tsplit_b\tsplit_c\tcount\n",
                )?;
            }
        }

        let mut stats = ReadingWriteStats {
            groups_written,
            rows_written: 0,
            total_count_written: 0,
        };
        for r in rows {
            if single_pos_id {
                writeln!(
                    writer,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    r.reading,
                    r.surface,
                    r.left_id,
                    r.pos,
                    r.splits.a,
                    r.splits.b,
                    r.splits.c,
                    r.count
                )?;
            } else {
                writeln!(
                    writer,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    r.reading,
                    r.surface,
                    r.left_id,
                    r.right_id,
                    r.pos,
                    r.splits.a,
                    r.splits.b,
                    r.splits.c,
                    r.count
                )?;
            }
            stats.rows_written += 1;
            stats.total_count_written += r.count;
        }

        Ok(stats)
    }

    pub fn write_tsv_to_path(
        &self,
        path: &Path,
        options: &ReadingOptions,
    ) -> Result<ReadingWriteStats> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("出力ファイルを作成できませんでした: {}", path.display()))?;
        let mut writer = BufWriter::with_capacity(IO_BUF_SIZE, file);
        let stats = self.write_tsv(&mut writer, options)?;
        writer
            .flush()
            .with_context(|| format!("出力ファイルの書き込みに失敗しました: {}", path.display()))?;
        Ok(stats)
    }

    /// `(reading, pos)` 単位でカウントを合算し、Viterbi ノード生の基礎データとなる `reading\tpos\tcount`（3列 TSV）として書き出します。
    pub fn write_reading_pos_tsv<W: Write>(
        &self,
        mut writer: W,
        options: &ReadingOptions,
    ) -> Result<ReadingPosWriteStats> {
        let mut map: HashMap<(String, &str), u64> = HashMap::new();
        for pos_map in self.by_ctx.values() {
            for (pos, reading_map) in pos_map {
                for (reading, surface_map) in reading_map {
                    let key_reading = if options.convert_to_hiragana {
                        katakana_to_hiragana(reading)
                    } else {
                        reading.to_string()
                    };
                    let mut sum: u64 = 0;
                    for (count, _) in surface_map.values() {
                        sum = sum.saturating_add(*count);
                    }
                    *map.entry((key_reading, pos)).or_insert(0) += sum;
                }
            }
        }

        let mut rows: Vec<(String, &str, u64)> = map
            .into_iter()
            .filter(|&(_, c)| c >= options.min_count)
            .map(|((r, p), c)| (r, p, c))
            .collect();

        rows.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(b.1))
                .then_with(|| b.2.cmp(&a.2))
        });

        if options.write_header {
            writeln!(writer, "reading\tpos\tcount")?;
        }

        let mut stats = ReadingPosWriteStats::default();
        for (reading, pos, count) in rows {
            writeln!(writer, "{reading}\t{pos}\t{count}")?;
            stats.rows_written += 1;
            stats.total_count_written = stats.total_count_written.saturating_add(count);
        }

        Ok(stats)
    }

    pub fn write_reading_pos_tsv_to_path(
        &self,
        path: &Path,
        options: &ReadingOptions,
    ) -> Result<ReadingPosWriteStats> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)
            .with_context(|| format!("出力ファイルを作成できませんでした: {}", path.display()))?;
        let mut writer = BufWriter::with_capacity(IO_BUF_SIZE, file);
        let stats = self.write_reading_pos_tsv(&mut writer, options)?;
        writer
            .flush()
            .with_context(|| format!("出力ファイルの書き込みに失敗しました: {}", path.display()))?;
        Ok(stats)
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReadingPosWriteStats {
    pub rows_written: u64,
    pub total_count_written: u64,
}

/// Fast, zero-string-allocation counter keyed by Sudachi dictionary `WordId` (`u32`).
/// During corpus analysis only integer increments are performed; `reading`, `headword`,
/// and `pos_id` are resolved once at the end when materializing into `ReadingCounter`.
#[derive(Debug, Default, Clone)]
pub struct WordIdCounter {
    counts: HashMap<u32, u64>,
}

impl WordIdCounter {
    pub fn new() -> Self {
        Self {
            counts: HashMap::with_capacity(64 * 1024),
        }
    }

    #[inline]
    pub fn add(&mut self, word_id: WordId, count: u64) {
        *self.counts.entry(word_id.as_raw()).or_insert(0) += count;
    }

    pub fn merge_from(&mut self, other: WordIdCounter) {
        if self.counts.is_empty() {
            self.counts = other.counts;
            return;
        }
        for (raw_id, count) in other.counts {
            *self.counts.entry(raw_id).or_insert(0) += count;
        }
    }

    pub fn len(&self) -> usize {
        self.counts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// Resolves all counted `WordId`s against `dict` and aggregates them into a `ReadingCounter`
    /// keyed by `(left_id, right_id, pos, reading, headword)` using Sudachi dictionary's native
    /// `left_id` / `right_id` and 6-level POS string.
    pub fn into_reading_counter(
        self,
        dict: &JapaneseDictionary,
        pos_filter: &PosIdFilter,
        options: &ReadingOptions,
    ) -> Result<(ReadingCounter, u64)> {
        let lexicon = dict.lexicon();
        let subset = InfoSubset::POS_ID
            | InfoSubset::HEADWORD
            | InfoSubset::READING_FORM
            | InfoSubset::SPLIT_A
            | InfoSubset::SPLIT_B
            | InfoSubset::SPLIT_C;
        let mut reading_counter = ReadingCounter::new();
        let mut tokens_counted: u64 = 0;

        for (raw_id, count) in self.counts {
            let word_id = WordId::new((raw_id >> 28) as u8, raw_id & 0x0FFF_FFFF);
            if word_id.is_oov() || word_id.is_special() {
                continue;
            }
            let info = lexicon
                .get_word_info_subset(word_id, subset)
                .with_context(|| format!("WordInfo取得に失敗しました: {word_id}"))?;
            let dict_pos_id = info.pos_id();
            if !pos_filter.is_allowed(dict_pos_id) {
                continue;
            }
            let reading = info.reading_form(lexicon);
            if options.katakana_reading_only && !is_katakana_reading(reading) {
                continue;
            }
            let surface = info.headword(lexicon);
            if !is_valid_tsv_token(reading) || !is_valid_tsv_token(surface) {
                continue;
            }
            let (left_id, right_id, _cost) = lexicon.get_word_param(word_id);
            let pos = pos_filter.pos6_of(dict_pos_id);
            let splits = SplitCounts::from_word_info(&info);
            reading_counter.add(left_id, right_id, pos, reading, surface, count, splits);
            tokens_counted += count;
        }

        Ok((reading_counter, tokens_counted))
    }
}

pub fn split_oversized_chunk(text: &str, max_bytes: usize) -> Vec<&str> {
    if text.len() <= max_bytes {
        return vec![text];
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let remaining = &text[start..];
        if remaining.len() <= max_bytes {
            chunks.push(remaining);
            break;
        }
        let mut split_at = max_bytes;
        while split_at > 0 && !remaining.is_char_boundary(split_at) {
            split_at -= 1;
        }
        if split_at == 0 {
            split_at = remaining.chars().next().map_or(remaining.len(), char::len_utf8);
        } else if let Some(ws_pos) = remaining[..split_at].rfind(char::is_whitespace)
            && ws_pos > split_at / 2
        {
            split_at = ws_pos + remaining[ws_pos..].chars().next().map_or(1, char::len_utf8);
        }
        chunks.push(&remaining[..split_at]);
        start += split_at;
    }
    chunks
}

pub fn is_valid_tsv_token(s: &str) -> bool {
    !s.is_empty()
        && !s.trim().is_empty()
        && !s.bytes().any(|b| matches!(b, b'\t' | b'\r' | b'\n' | 0))
}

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

/// Analyzes UTF-8 text line-by-line with Sudachi and counts `(reading, surface, left_id, right_id, pos)`.
pub fn analyze_readings_reader_with_progress<R, F>(
    mut reader: R,
    dict: &JapaneseDictionary,
    pos_filter: &PosIdFilter,
    options: &ReadingOptions,
    counter: &mut ReadingCounter,
    mut on_line: F,
) -> Result<ReadingAnalyzeStats>
where
    R: BufRead,
    F: FnMut(&ReadingAnalyzeStats),
{
    let mut tokenizer = StatefulTokenizer::create(dict, false, options.mode);
    tokenizer.set_subset(
        InfoSubset::POS_ID
            | InfoSubset::READING_FORM
            | InfoSubset::SPLIT_A
            | InfoSubset::SPLIT_B
            | InfoSubset::SPLIT_C,
    );
    let mut morphemes = MorphemeList::empty(dict);
    let splitter = SentenceSplitter::new().with_checker(dict.lexicon());
    let lexicon = dict.lexicon();

    let mut stats = ReadingAnalyzeStats::default();
    let mut line = String::with_capacity(8 * 1024);
    let mut is_first_line = true;

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        stats.bytes_read += n as u64;
        stats.lines_processed += 1;

        let mut slice = line.as_str();
        if is_first_line {
            is_first_line = false;
            slice = slice.strip_prefix('\u{FEFF}').unwrap_or(slice);
        }
        slice = slice.trim_end_matches(['\r', '\n']);
        if slice.trim().is_empty() {
            on_line(&stats);
            continue;
        }

        for (_, sent) in splitter.split(slice) {
            if sent.trim().is_empty() {
                continue;
            }
            for chunk in split_oversized_chunk(sent, MAX_CHUNK_BYTES) {
                if chunk.trim().is_empty() {
                    continue;
                }
                tokenizer.reset().push_str(chunk);
                tokenizer
                    .do_tokenize()
                    .context("Sudachi形態素解析に失敗しました")?;
                morphemes
                    .collect_results(&mut tokenizer)
                    .context("Sudachi解析結果の取得に失敗しました")?;

                for m in morphemes.iter() {
                    stats.tokens_seen += 1;
                    let word_id = m.word_id();
                    if word_id.is_oov() || word_id.is_special() {
                        continue;
                    }
                    let dict_pos_id = m.part_of_speech_id();
                    if !pos_filter.is_allowed(dict_pos_id) {
                        continue;
                    }
                    let reading = m.reading_form();
                    if options.katakana_reading_only && !is_katakana_reading(reading) {
                        continue;
                    }
                    let surface = m.surface();
                    let surface_str: &str = &surface;
                    if !is_valid_tsv_token(reading) || !is_valid_tsv_token(surface_str) {
                        continue;
                    }
                    let (left_id, right_id, _cost) = lexicon.get_word_param(word_id);
                    let pos = pos_filter.pos6_of(dict_pos_id);
                    let splits = SplitCounts::from_word_info(m.get_word_info());
                    counter.add(
                        left_id,
                        right_id,
                        pos,
                        reading,
                        surface_str,
                        1,
                        splits,
                    );
                    stats.tokens_counted += 1;
                }
            }
        }

        on_line(&stats);
    }

    Ok(stats)
}

#[allow(clippy::too_many_arguments)]
pub fn analyze_readings_file_with_progress<FB, FL>(
    path: &Path,
    dict: &JapaneseDictionary,
    pos_filter: &PosIdFilter,
    options: &ReadingOptions,
    counter: &mut ReadingCounter,
    on_bytes: FB,
    on_line: FL,
) -> Result<ReadingAnalyzeStats>
where
    FB: FnMut(u64),
    FL: FnMut(&ReadingAnalyzeStats),
{
    let file = File::open(path)
        .with_context(|| format!("入力ファイルを開けませんでした: {}", path.display()))?;
    let progress_reader = ProgressReader {
        inner: file,
        on_bytes,
    };
    let reader = BufReader::with_capacity(IO_BUF_SIZE, progress_reader);
    analyze_readings_reader_with_progress(
        reader,
        dict,
        pos_filter,
        options,
        counter,
        on_line,
    )
    .with_context(|| format!("テキスト解析中にエラーが発生しました: {}", path.display()))
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AnalyzeStats {
    pub lines_processed: u64,
    pub bytes_read: u64,
    pub sentences_processed: u64,
    pub tokens_seen: u64,
    pub tokens_oov_skipped: u64,
}

impl AnalyzeStats {
    pub fn add(&mut self, other: &AnalyzeStats) {
        self.lines_processed += other.lines_processed;
        self.bytes_read += other.bytes_read;
        self.sentences_processed += other.sentences_processed;
        self.tokens_seen += other.tokens_seen;
        self.tokens_oov_skipped += other.tokens_oov_skipped;
    }
}

/// コーパステキストファイルを Sudachi で形態素解析し、辞書登録語の `WordId` 出現回数を集計します。
#[allow(clippy::too_many_arguments)]
pub fn analyze_corpus_file_cancellable<FB, FL>(
    path: &Path,
    dict: &JapaneseDictionary,
    mode: Mode,
    word_id_counter: &mut WordIdCounter,
    cancel_flag: Option<&AtomicBool>,
    on_bytes: FB,
    on_line: FL,
) -> Result<AnalyzeStats>
where
    FB: FnMut(u64),
    FL: FnMut(&AnalyzeStats),
{
    let file = File::open(path)
        .with_context(|| format!("入力ファイルを開けませんでした: {}", path.display()))?;
    let prog_reader = ProgressReader {
        inner: file,
        on_bytes,
    };
    let reader = BufReader::with_capacity(IO_BUF_SIZE, prog_reader);
    analyze_corpus_reader_cancellable(
        reader,
        dict,
        mode,
        word_id_counter,
        cancel_flag,
        on_line,
    )
}

/// `BufRead` からテキストを 1 行ずつ Sudachi で形態素解析し、辞書登録語の `WordId` 出現回数を集計します。
pub fn analyze_corpus_reader_cancellable<R, F>(
    mut reader: R,
    dict: &JapaneseDictionary,
    mode: Mode,
    word_id_counter: &mut WordIdCounter,
    cancel_flag: Option<&AtomicBool>,
    mut on_line: F,
) -> Result<AnalyzeStats>
where
    R: BufRead,
    F: FnMut(&AnalyzeStats),
{
    let mut tokenizer = StatefulTokenizer::create(dict, false, mode);
    tokenizer.set_subset(InfoSubset::empty());
    let mut morphemes = MorphemeList::empty(dict);
    let splitter = SentenceSplitter::new().with_checker(dict.lexicon());

    let mut stats = AnalyzeStats::default();
    let mut line = String::with_capacity(8 * 1024);
    let mut is_first_line = true;

    loop {
        if stats.lines_processed.is_multiple_of(256)
            && let Some(flag) = cancel_flag
            && flag.load(Ordering::Relaxed)
        {
            break;
        }
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        stats.bytes_read += n as u64;
        stats.lines_processed += 1;

        let mut slice = line.as_str();
        if is_first_line {
            is_first_line = false;
            slice = slice.strip_prefix('\u{FEFF}').unwrap_or(slice);
        }
        slice = slice.trim_end_matches(['\r', '\n']);
        if slice.trim().is_empty() {
            on_line(&stats);
            continue;
        }

        for (_, sent) in splitter.split(slice) {
            if sent.trim().is_empty() {
                continue;
            }
            stats.sentences_processed += 1;

            for chunk in split_oversized_chunk(sent, MAX_CHUNK_BYTES) {
                if chunk.trim().is_empty() {
                    continue;
                }
                tokenizer.reset().push_str(chunk);
                tokenizer
                    .do_tokenize()
                    .context("Sudachi形態素解析に失敗しました")?;
                morphemes
                    .collect_results(&mut tokenizer)
                    .context("Sudachi解析結果の取得に失敗しました")?;

                for m in morphemes.iter() {
                    stats.tokens_seen += 1;
                    let word_id = m.word_id();
                    if word_id.is_oov() || word_id.is_special() {
                        stats.tokens_oov_skipped += 1;
                        continue;
                    }
                    word_id_counter.add(word_id, 1);
                }
            }
        }
        on_line(&stats);
    }
    Ok(stats)
}

pub fn reading_output_path_for_input(input: &Path, output_dir: Option<&Path>) -> PathBuf {
    let file_name = input
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let stem = file_name
        .strip_suffix(".txt")
        .or_else(|| file_name.strip_suffix(".TXT"))
        .unwrap_or(file_name);
    let out_name = format!("{stem}.readings.tsv");
    match output_dir {
        Some(dir) => dir.join(out_name),
        None => input.with_file_name(out_name),
    }
}

/// テキスト（1行・1文）に Sudachi 辞書未登録語（OOV または特殊語）が含まれているか判定します。
pub fn line_has_oov(
    tokenizer: &mut StatefulTokenizer<&JapaneseDictionary>,
    morphemes: &mut MorphemeList<&JapaneseDictionary>,
    text: &str,
) -> Result<bool> {
    for chunk in split_oversized_chunk(text, MAX_CHUNK_BYTES) {
        if chunk.trim().is_empty() {
            continue;
        }
        tokenizer.reset().push_str(chunk);
        tokenizer
            .do_tokenize()
            .context("Sudachi形態素解析に失敗しました")?;
        morphemes
            .collect_results(tokenizer)
            .context("Sudachi解析結果の取得に失敗しました")?;

        for m in morphemes.iter() {
            let word_id = m.word_id();
            if word_id.is_oov() || word_id.is_special() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::variants::load_dictionary;
    use std::io::Cursor;

    #[test]
    fn counter_groups_by_reading_and_context_ids_and_writes_tsv() {
        let mut c1 = ReadingCounter::new();
        c1.add(
            10,
            11,
            "動詞,一般,*,*,五段-サ行,終止形-一般",
            "アラワス",
            "表す",
            3,
            SplitCounts::default(),
        );
        c1.add(
            10,
            11,
            "動詞,一般,*,*,五段-サ行,終止形-一般",
            "アラワス",
            "表わす",
            1,
            SplitCounts::default(),
        );
        c1.add(
            5,
            5,
            "名詞,固有名詞,地名,国,*,*",
            "ニホン",
            "日本",
            2,
            SplitCounts::default(),
        );

        let mut c2 = ReadingCounter::new();
        c2.add(
            10,
            11,
            "動詞,一般,*,*,五段-サ行,終止形-一般",
            "アラワス",
            "表す",
            2,
            SplitCounts::default(),
        );
        c2.add(
            10,
            11,
            "動詞,一般,*,*,五段-サ行,終止形-一般",
            "アラワス",
            "あらわす",
            4,
            SplitCounts::default(),
        );
        c2.add(
            6,
            6,
            "名詞,固有名詞,地名,国,*,*",
            "ニホン",
            "日本",
            9,
            SplitCounts::new(3, 2, 1),
        );

        c1.merge_from(c2);

        let mut out = Vec::new();
        let opts = ReadingOptions {
            min_variants: 2,
            sort: ReadingSortOrder::GroupCount,
            ..ReadingOptions::default()
        };
        let wstats = c1.write_tsv(&mut out, &opts).unwrap();
        assert_eq!(wstats.groups_written, 1);
        assert_eq!(wstats.rows_written, 3);
        assert_eq!(wstats.total_count_written, 10);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            concat!(
                "reading\tsurface\tleft_id\tright_id\tpos\tsplit_a\tsplit_b\tsplit_c\tcount\n",
                "アラワス\t表す\t10\t11\t動詞,一般,*,*,五段-サ行,終止形-一般\t1\t1\t1\t5\n",
                "アラワス\tあらわす\t10\t11\t動詞,一般,*,*,五段-サ行,終止形-一般\t1\t1\t1\t4\n",
                "アラワス\t表わす\t10\t11\t動詞,一般,*,*,五段-サ行,終止形-一般\t1\t1\t1\t1\n",
            )
        );
    }

    #[test]
    fn preserves_negative_one_context_ids_as_i16() {
        let mut c = ReadingCounter::new();
        c.add(
            -1,
            -1,
            "名詞,普通名詞,一般,*,*,*",
            "テスト",
            "テスト",
            3,
            SplitCounts::default(),
        );
        let mut out = Vec::new();
        c.write_tsv(&mut out, &ReadingOptions::default()).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            concat!(
                "reading\tsurface\tleft_id\tright_id\tpos\tsplit_a\tsplit_b\tsplit_c\tcount\n",
                "テスト\tテスト\t-1\t-1\t名詞,普通名詞,一般,*,*,*\t1\t1\t1\t3\n",
            )
        );
    }

    #[test]
    fn write_reading_pos_tsv_aggregates_reading_pos_counts() {
        let mut c = ReadingCounter::new();
        c.add(1, 1, "動詞,一般,*,*,*,*", "アラワス", "表す", 3, SplitCounts::default());
        c.add(2, 2, "動詞,一般,*,*,*,*", "アラワス", "表わす", 2, SplitCounts::default());
        c.add(3, 3, "名詞,普通名詞,一般,*,*,*", "テスト", "テスト", 5, SplitCounts::default());

        let mut out = Vec::new();
        c.write_reading_pos_tsv(&mut out, &ReadingOptions::default()).unwrap();
        let tsv = String::from_utf8(out).unwrap();
        assert_eq!(
            tsv,
            concat!(
                "reading\tpos\tcount\n",
                "アラワス\t動詞,一般,*,*,*,*\t5\n",
                "テスト\t名詞,普通名詞,一般,*,*,*\t5\n",
            )
        );
    }

    #[test]
    fn analyzes_text_into_reading_surface_context_ids_count_with_sudachi() {
        let Ok((dict, _)) = load_dictionary(None, None, None) else {
            return;
        };

        let sample = "表す。表わす。あらわす。表す。\n";
        let opts = ReadingOptions {
            min_variants: 2,
            sort: ReadingSortOrder::GroupCount,
            ..ReadingOptions::default()
        };
        let pos_filter = PosIdFilter::from_dictionary(&dict, &opts.exclude_pos);
        let mut counter = ReadingCounter::new();
        let stats = analyze_readings_reader_with_progress(
            Cursor::new(sample),
            &dict,
            &pos_filter,
            &opts,
            &mut counter,
            |_| {},
        )
        .unwrap();
        assert!(stats.tokens_counted >= 4);

        let mut out = Vec::new();
        let wstats = counter.write_tsv(&mut out, &opts).unwrap();
        let tsv = String::from_utf8(out).unwrap();
        assert_eq!(wstats.groups_written, 1);
        assert_eq!(wstats.rows_written, 3);
        assert!(
            tsv.starts_with(
                "reading\tsurface\tleft_id\tright_id\tpos\tsplit_a\tsplit_b\tsplit_c\tcount\n"
            ),
            "{tsv}"
        );
        assert!(tsv.contains("アラワス\t表す\t"), "{tsv}");
        assert!(tsv.contains("アラワス\t表わす\t"), "{tsv}");
        assert!(tsv.contains("アラワス\tあらわす\t"), "{tsv}");
        assert!(tsv.contains("\t動詞,一般,*,*,五段-サ行,終止形-一般\t"), "{tsv}");
    }

    #[test]
    fn word_id_counter_resolves_to_same_reading_variants_with_sudachi() {
        let Ok((dict, _)) = load_dictionary(None, None, None) else {
            return;
        };

        let sample = "表す。表わす。あらわす。表す。\n";
        let opts = ReadingOptions {
            min_variants: 2,
            sort: ReadingSortOrder::GroupCount,
            ..ReadingOptions::default()
        };
        let pos_filter = PosIdFilter::from_dictionary(&dict, &opts.exclude_pos);
        let mut wc = WordIdCounter::new();

        analyze_corpus_reader_cancellable(
            Cursor::new(sample),
            &dict,
            opts.mode,
            &mut wc,
            None,
            |_| {},
        )
        .unwrap();

        let (rc, tokens_counted) = wc
            .into_reading_counter(&dict, &pos_filter, &opts)
            .unwrap();
        assert!(tokens_counted >= 4);

        let mut out = Vec::new();
        let wstats = rc.write_tsv(&mut out, &opts).unwrap();
        let tsv = String::from_utf8(out).unwrap();
        assert_eq!(wstats.groups_written, 1);
        assert_eq!(wstats.rows_written, 3);
        assert!(tsv.contains("アラワス\t表す\t"), "{tsv}");
        assert!(tsv.contains("アラワス\t表わす\t"), "{tsv}");
        assert!(tsv.contains("アラワス\tあらわす\t"), "{tsv}");
        assert!(tsv.contains("\t動詞,一般,*,*,五段-サ行,終止形-一般\t"), "{tsv}");
    }
}
