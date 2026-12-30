//! 単語間のウィンドウ共起集計および PPMI（Positive Pointwise Mutual Information）算出モジュール。
//!
//! 周辺文脈（「歯が痛いので歯医者」「車が壊れたので廃車」など）を考慮した
//! 表記候補のリランキングに使用します。

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};

/// 固有名詞・数詞を集約するためのクラス代表トークン。
pub const CLASS_PLACE: &str = "<地名>";
pub const CLASS_COUNTRY: &str = "<国名>";
pub const CLASS_PERSON: &str = "<人名>";
pub const CLASS_PROPER: &str = "<固有>";
pub const CLASS_NUMERAL: &str = "<数詞>";

/// 共起集計・PPMI リランキングにおける品詞の扱い。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoocPosClass {
    /// 対象外（助詞・助動詞・非自立動詞・代名詞など）
    Exclude,
    /// 表層形（または辞書形）そのものを使う内容語（普通名詞・漢字接尾辞・一般動詞・形容詞・形状詞・副詞）
    Surface,
    /// 個別表記の代わりにクラス代表トークン（`<地名>` 等）を使う語
    Class(&'static str),
}

/// 文字列がクラス代表トークンかどうかを判定する。
#[inline]
pub fn is_class_token(s: &str) -> bool {
    matches!(
        s,
        CLASS_PLACE | CLASS_COUNTRY | CLASS_PERSON | CLASS_PROPER | CLASS_NUMERAL
    )
}

/// 格フレーム共起の対象とする主要格助詞かどうかを判定する。
#[inline]
pub fn is_case_particle_surface(s: &str) -> bool {
    matches!(s, "を" | "が" | "に" | "で" | "へ" | "と" | "から")
}

/// Sudachi 6 階層品詞＋表層形が対象格助詞かどうかを判定する。
#[inline]
pub fn is_sudachi_case_particle(pos: &[String], surface: &str) -> bool {
    pos.first().map(String::as_str) == Some("助詞")
        && pos.get(1).map(String::as_str) == Some("格助詞")
        && is_case_particle_surface(surface)
}

/// Sudachi 6 階層品詞がサ変名詞（`名詞-普通名詞-サ変可能` / `サ変形状詞可能`）かどうかを判定する。
#[inline]
pub fn is_sudachi_sahen_noun_pos(pos: &[String]) -> bool {
    pos.first().map(String::as_str) == Some("名詞")
        && pos.get(1).map(String::as_str) == Some("普通名詞")
        && matches!(
            pos.get(2).map(String::as_str),
            Some("サ変可能" | "サ変形状詞可能")
        )
}

/// Sudachi 6 階層品詞が格フレームの述語（用言：非自立除く動詞・形容詞・形状詞、およびサ変可能名詞）かどうかを判定する。
#[inline]
pub fn is_sudachi_predicate_pos(pos: &[String]) -> bool {
    let p0 = pos.first().map(String::as_str).unwrap_or("");
    let p1 = pos.get(1).map(String::as_str).unwrap_or("");
    (matches!(p0, "動詞" | "形容詞" | "形状詞") && p1 != "非自立可能")
        || is_sudachi_sahen_noun_pos(pos)
}

/// 格フレーム共起キー（`arg:particle` 形式、例: `熱:を`, `<地名>:へ`）を生成する。
#[inline]
pub fn format_case_key(arg: &str, particle: &str) -> String {
    format!("{arg}:{particle}")
}

/// 有向・隣接単語バイグラムの先行語キー（`>prev` 形式、例: `>昨日`, `>経済成長`）を生成する。
#[inline]
pub fn format_bigram_key(prev: &str) -> String {
    format!(">{prev}")
}

/// 有向・隣接単語トライグラムの先行2語キー（`>>prev2:prev1` 形式、例: `>>工場:の`, `>>人工:知能`）を生成する。
#[inline]
pub fn format_trigram_key(prev2: &str, prev1: &str) -> String {
    format!(">>{prev2}:{prev1}")
}

/// Sudachi の 6 階層品詞から共起集計上の分類を返す（`cooc-counter` 用）。
pub fn classify_sudachi_pos(pos: &[String]) -> CoocPosClass {
    let p0 = pos.first().map(String::as_str).unwrap_or("");
    let p1 = pos.get(1).map(String::as_str).unwrap_or("");
    let p2 = pos.get(2).map(String::as_str).unwrap_or("");
    let p3 = pos.get(3).map(String::as_str).unwrap_or("");

    match p0 {
        "名詞" => match p1 {
            "固有名詞" => match p2 {
                "地名" => {
                    if p3 == "国" {
                        CoocPosClass::Class(CLASS_COUNTRY)
                    } else {
                        CoocPosClass::Class(CLASS_PLACE)
                    }
                }
                "人名" => CoocPosClass::Class(CLASS_PERSON),
                _ => CoocPosClass::Class(CLASS_PROPER),
            },
            "数詞" => CoocPosClass::Class(CLASS_NUMERAL),
            "普通名詞" => CoocPosClass::Surface,
            _ => CoocPosClass::Exclude,
        },
        "接尾辞" => {
            if p1 == "名詞的" {
                CoocPosClass::Surface
            } else {
                CoocPosClass::Exclude
            }
        }
        "動詞" => {
            if p1 == "非自立可能" {
                CoocPosClass::Exclude
            } else {
                CoocPosClass::Surface
            }
        }
        "形容詞" | "形状詞" => {
            if p1 == "非自立可能" {
                CoocPosClass::Exclude
            } else {
                CoocPosClass::Surface
            }
        }
        "副詞" => CoocPosClass::Surface,
        _ => CoocPosClass::Exclude,
    }
}

/// 共起集計の対象とする内容語品詞（Sudachi 品詞第1階層）かどうかを判定する。
#[inline]
pub fn is_content_pos(pos0: &str) -> bool {
    matches!(pos0, "名詞" | "動詞" | "形容詞" | "形状詞" | "副詞")
}

/// 表記が日本語文字のみで構成され、かつ「少なくとも1文字以上の漢字を含む」または
/// 「2文字以上のカタカナ語（長音含む）」であるかを判定する。
#[inline]
pub fn is_japanese_surface(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let mut has_kanji = false;
    let mut all_katakana = true;
    let mut has_katakana_letter = false;
    let mut char_count = 0usize;

    for c in s.chars() {
        char_count += 1;
        let is_kanji = matches!(
            c,
            '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}'
        );
        if is_kanji {
            has_kanji = true;
            all_katakana = false;
            continue;
        }
        let is_kata_letter = matches!(c, '\u{30A1}'..='\u{30F6}');
        let is_prolonged = c == '\u{30FC}';
        if is_kata_letter {
            has_katakana_letter = true;
            continue;
        }
        if is_prolonged {
            continue;
        }
        all_katakana = false;
        let is_hira_or_iter = matches!(c, '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}' | '\u{3005}');
        if !is_hira_or_iter {
            return false;
        }
    }

    has_kanji || (all_katakana && has_katakana_letter && char_count >= 2)
}

pub const DEFAULT_MAX_COOC_ENTRIES: usize = 2_000_000;

/// ウィンドウ共起回数を集計するカウンタ。
/// 文字列を `u32` ID へインターン化し、フラットな `HashMap<(u32, u32), u64>` で保持することで
/// ポインタ追跡を排除し、L3 キャッシュ効率とメモリ密度を大幅に向上させています。
#[derive(Debug, Clone)]
pub struct CoocCounter {
    str_to_id: HashMap<Box<str>, u32>,
    id_to_str: Vec<Box<str>>,
    counts: HashMap<(u32, u32), u64>,
    max_entries: usize,
}

impl Default for CoocCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl CoocCounter {
    pub fn new() -> Self {
        Self::with_max_entries(DEFAULT_MAX_COOC_ENTRIES)
    }

    /// メモリ上限エントリ数を指定してカウンタを生成する（`0` の場合は無制限）。
    pub fn with_max_entries(max_entries: usize) -> Self {
        Self {
            str_to_id: HashMap::new(),
            id_to_str: Vec::new(),
            counts: HashMap::new(),
            max_entries,
        }
    }

    #[inline]
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.str_to_id.get(s) {
            return id;
        }
        let id = self.id_to_str.len() as u32;
        let boxed: Box<str> = s.into();
        self.str_to_id.insert(boxed.clone(), id);
        self.id_to_str.push(boxed);
        id
    }

    /// ペア `(a, b)` の現在のカウントを取得する。
    pub fn get(&self, a: &str, b: &str) -> Option<u64> {
        let &id_a = self.str_to_id.get(a)?;
        let &id_b = self.str_to_id.get(b)?;
        self.counts.get(&(id_a, id_b)).copied()
    }

    /// 1文分の内容語リストから、前後 `window_size` 語以内の共起ペアを加算する。
    /// ペアは辞書順 `(w1 <= w2)` に正規化し、同一語のペアはスキップする。
    pub fn add_sentence(&mut self, content_words: &[&str], window_size: usize) {
        if window_size == 0 || content_words.len() < 2 {
            return;
        }
        for i in 0..content_words.len() {
            let w_i = content_words[i];
            if w_i.is_empty() {
                continue;
            }
            let end = (i + window_size + 1).min(content_words.len());
            for j in (i + 1)..end {
                let w_j = content_words[j];
                if w_j.is_empty() || w_i == w_j {
                    continue;
                }
                self.insert_pair(w_i, w_j);
            }
        }
    }

    /// 1文分の `(表層形, 基本形)` リストから、前後 `window_size` 語以内の共起ペアを加算する。
    /// 表層形または基本形が同じ語同士（活用違いの同一語）はスキップする。
    pub fn add_sentence_with_lemmas(&mut self, words: &[(&str, &str)], window_size: usize) {
        if window_size == 0 || words.len() < 2 {
            return;
        }
        for i in 0..words.len() {
            let (s_i, l_i) = words[i];
            if s_i.is_empty() {
                continue;
            }
            let end = (i + window_size + 1).min(words.len());
            for j in (i + 1)..end {
                let (s_j, l_j) = words[j];
                if s_j.is_empty()
                    || s_i == s_j
                    || (!l_i.is_empty() && l_i == l_j)
                    || (is_class_token(s_i) && is_class_token(s_j))
                {
                    continue;
                }
                self.insert_pair(s_i, s_j);
            }
        }
    }

    /// 任意の 1 ペア（無向共起、辞書順正規化）を加算する。
    pub fn add_pair(&mut self, w_i: &str, w_j: &str) {
        if w_i.is_empty() || w_j.is_empty() || w_i == w_j {
            return;
        }
        self.insert_pair(w_i, w_j);
    }

    /// 任意の有向 1 ペア（格フレーム共起 `arg:particle` -> `pred` 等、順序保持）を加算する。
    pub fn add_directed_pair(&mut self, first: &str, second: &str) {
        if first.is_empty() || second.is_empty() || first == second {
            return;
        }
        self.insert_raw_pair(first, second);
    }

    fn insert_pair(&mut self, w_i: &str, w_j: &str) {
        let (a, b) = if w_i <= w_j { (w_i, w_j) } else { (w_j, w_i) };
        self.insert_raw_pair(a, b);
    }

    fn insert_raw_pair(&mut self, a: &str, b: &str) {
        if let (Some(&id_a), Some(&id_b)) = (self.str_to_id.get(a), self.str_to_id.get(b))
            && let Some(c) = self.counts.get_mut(&(id_a, id_b))
        {
            *c = c.saturating_add(1);
            return;
        }
        if self.max_entries > 0 && self.counts.len() >= self.max_entries {
            self.prune_low_frequency();
        }
        let id_a = self.intern(a);
        let id_b = self.intern(b);
        *self.counts.entry((id_a, id_b)).or_insert(0) += 1;
    }

    /// メモリ圧迫を防ぐため、エントリ数が上限の 75% 以下になるまで低頻度ペアを段階的に枝刈りする。
    pub fn prune_low_frequency(&mut self) {
        if self.max_entries == 0 {
            return;
        }
        let target = (self.max_entries * 3) / 4;
        let mut threshold = 1u64;
        while self.counts.len() > target {
            self.counts.retain(|_, c| *c > threshold);
            if threshold >= 1024 || self.counts.is_empty() {
                break;
            }
            threshold = if threshold < 4 {
                threshold + 1
            } else {
                threshold * 2
            };
        }
    }

    /// 別の `CoocCounter` の集計結果をマージする。
    pub fn merge(&mut self, other: CoocCounter) {
        let mut remap: Vec<u32> = Vec::with_capacity(other.id_to_str.len());
        for s in &other.id_to_str {
            let id = self.intern(s);
            remap.push(id);
        }
        for ((oa, ob), count) in other.counts {
            let na = remap[oa as usize];
            let nb = remap[ob as usize];
            let entry = self.counts.entry((na, nb)).or_insert(0);
            *entry = entry.saturating_add(count);
        }
        if self.max_entries > 0 && self.counts.len() >= self.max_entries {
            self.prune_low_frequency();
        }
    }

    pub fn len(&self) -> usize {
        self.counts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// `min_count` 以上の共起ペアを `word1\tword2\tcount` 形式で TSV 出力する。
    pub fn write_tsv(&self, path: &Path, min_count: u64) -> Result<usize> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory: {}", parent.display()))?;
        }
        let mut rows: Vec<(&str, &str, u64)> = Vec::new();
        for (&(ia, ib), &c) in &self.counts {
            if c >= min_count {
                rows.push((
                    self.id_to_str[ia as usize].as_ref(),
                    self.id_to_str[ib as usize].as_ref(),
                    c,
                ));
            }
        }
        rows.sort_unstable_by(|x, y| x.0.cmp(y.0).then_with(|| x.1.cmp(y.1)));

        let file = File::create(path)
            .with_context(|| format!("Failed to create co-occurrence TSV: {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        for (w1, w2, c) in &rows {
            writeln!(writer, "{w1}\t{w2}\t{c}")?;
        }
        writer.flush()?;
        Ok(rows.len())
    }

    /// `min_count` 以上の有向格フレーム共起（`first = "arg:particle"`, `second = "pred"`）を
    /// 人間可読な 4 列 TSV (`arg\tparticle\tpred\tcount`) 形式で出力する。
    pub fn write_case_frame_tsv(&self, path: &Path, min_count: u64) -> Result<usize> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory: {}", parent.display()))?;
        }
        let mut rows: Vec<(&str, &str, &str, u64)> = Vec::new();
        for (&(ia, ib), &c) in &self.counts {
            if c < min_count {
                continue;
            }
            let case_key = self.id_to_str[ia as usize].as_ref();
            let Some((arg, particle)) = case_key.rsplit_once(':') else {
                continue;
            };
            rows.push((arg, particle, self.id_to_str[ib as usize].as_ref(), c));
        }
        rows.sort_unstable_by(|x, y| {
            x.0.cmp(y.0)
                .then_with(|| x.1.cmp(y.1))
                .then_with(|| x.2.cmp(y.2))
        });

        let file = File::create(path)
            .with_context(|| format!("Failed to create case-frame TSV: {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        for (arg, particle, pred, c) in &rows {
            writeln!(writer, "{arg}\t{particle}\t{pred}\t{c}")?;
        }
        writer.flush()?;
        Ok(rows.len())
    }
}

/// PPMI テーブル絞り込みオプション。
#[derive(Debug, Default, Clone, Copy)]
pub struct PpmiFilterOptions {
    /// 全体の上位件数制限（共起回数降順）
    pub top_n: Option<usize>,
    /// 全体の上位割合制限（0.0..=1.0、共起回数降順）
    pub top_ratio: Option<f64>,
    /// 各共起元ごとの上位件数制限（共起回数降順）
    pub per_word_top_k: Option<usize>,
    /// 各共起元ごとの上位割合制限（0.0..=1.0、共起回数降順）
    pub per_word_top_ratio: Option<f64>,
}

/// 隣接バイグラムのスコアリング方式。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum BigramScoring {
    /// 従来の PPMI スコア
    #[default]
    Ppmi,
    /// Interpolated Kneser-Ney 2-gram（未観測バックオフに対する対数尤度比）
    KneserNey,
}

/// 既定の Kneser-Ney 割引値 D。
pub const DEFAULT_KN_DISCOUNT: f64 = 0.75;

/// 共起 TSV (`word1\tword2\tcount`) から PPMI スコア `(w1, w2, score)` を算出する。
///
/// `score = round(max(0, log2((c(w1, w2) * total_marginal) / (c(w1) * c(w2)))) * scale)`
pub fn compute_ppmi_from_cooc_tsv(
    path: &Path,
    min_count: u64,
    scale: f64,
) -> Result<Vec<(String, String, i32)>> {
    compute_ppmi_from_cooc_tsv_with_options(path, min_count, scale, PpmiFilterOptions::default())
}

/// 共起 TSV (`word1\tword2\tcount`) から PPMI スコアを算出し、オプションに応じて絞り込む。
///
/// - 周辺和は全ペアから正確に計算し、`score > 0` のペアのみ残す。
/// - `per_word_top_k` / `per_word_top_ratio` が指定された場合、各語 `w` ごとに
///   共起回数 `count` 降順（同点は `score` 降順）で上位のみを選び、
///   `w1` または `w2` のいずれかで選ばれたペアを残す。
/// - `top_n` / `top_ratio` が指定された場合、さらに全体の上位のみを残す。
pub fn compute_ppmi_from_cooc_tsv_with_options(
    path: &Path,
    min_count: u64,
    scale: f64,
    opts: PpmiFilterOptions,
) -> Result<Vec<(String, String, i32)>> {
    compute_ppmi_from_cooc_tsvs_with_options(&[path], min_count, scale, opts)
}

/// 複数の共起 TSV (`word1\tword2\tcount` または 4 列格フレーム TSV) の出現回数を合算し、
/// PPMI スコアを算出してオプションに応じて絞り込む。
pub fn compute_ppmi_from_cooc_tsvs_with_options<P: AsRef<Path>>(
    paths: &[P],
    min_count: u64,
    scale: f64,
    opts: PpmiFilterOptions,
) -> Result<Vec<(String, String, i32)>> {
    let mut pairs: Vec<(String, String, u64)> = Vec::new();
    let mut marginal: HashMap<String, u64> = HashMap::new();
    let mut total_marginal: u64 = 0;

    if paths.len() == 1 {
        let path = paths[0].as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open co-occurrence TSV: {}", path.display()))?;
        let reader = BufReader::new(file);

        for (line_no, line) in reader.lines().enumerate() {
            let line = line.with_context(|| format!("Failed to read line {}", line_no + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            let (w1_owned, w2_str, c_str) = match cols.as_slice() {
                [w1, w2, c] => (w1.to_string(), *w2, *c),
                // 4列の格フレーム TSV: `arg\tparticle\tpred\tcount`
                [arg, particle, pred, c] if !arg.is_empty() && !particle.is_empty() => {
                    (format_case_key(arg, particle), *pred, *c)
                }
                _ => continue,
            };
            let Ok(count) = c_str.parse::<u64>() else {
                continue;
            };
            if count < min_count || w1_owned.is_empty() || w2_str.is_empty() || w1_owned == w2_str {
                continue;
            }
            let (a, b) = if w1_owned.as_str() <= w2_str {
                (w1_owned, w2_str.to_string())
            } else {
                (w2_str.to_string(), w1_owned)
            };
            *marginal.entry(a.clone()).or_insert(0) += count;
            *marginal.entry(b.clone()).or_insert(0) += count;
            total_marginal = total_marginal.saturating_add(count * 2);
            pairs.push((a, b, count));
        }
    } else {
        let mut merged: HashMap<(String, String), u64> = HashMap::new();
        for p in paths {
            let path = p.as_ref();
            let file = File::open(path)
                .with_context(|| format!("Failed to open co-occurrence TSV: {}", path.display()))?;
            let reader = BufReader::new(file);
            for (line_no, line) in reader.lines().enumerate() {
                let line = line.with_context(|| format!("Failed to read line {}", line_no + 1))?;
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = trimmed.split('\t').collect();
                let (w1_owned, w2_str, c_str) = match cols.as_slice() {
                    [w1, w2, c] => (w1.to_string(), *w2, *c),
                    [arg, particle, pred, c] if !arg.is_empty() && !particle.is_empty() => {
                        (format_case_key(arg, particle), *pred, *c)
                    }
                    _ => continue,
                };
                let Ok(count) = c_str.parse::<u64>() else {
                    continue;
                };
                if count == 0 || w1_owned.is_empty() || w2_str.is_empty() || w1_owned == w2_str {
                    continue;
                }
                let key = if w1_owned.as_str() <= w2_str {
                    (w1_owned, w2_str.to_string())
                } else {
                    (w2_str.to_string(), w1_owned)
                };
                *merged.entry(key).or_insert(0) += count;
            }
        }
        for ((a, b), count) in merged {
            if count < min_count {
                continue;
            }
            *marginal.entry(a.clone()).or_insert(0) += count;
            *marginal.entry(b.clone()).or_insert(0) += count;
            total_marginal = total_marginal.saturating_add(count * 2);
            pairs.push((a, b, count));
        }
    }

    if total_marginal == 0 {
        return Ok(Vec::new());
    }

    let total_f = total_marginal as f64;
    let mut scored: Vec<(String, String, i32, u64)> = Vec::with_capacity(pairs.len());
    for (w1, w2, c12) in pairs {
        let c1 = *marginal.get(&w1).unwrap_or(&1) as f64;
        let c2 = *marginal.get(&w2).unwrap_or(&1) as f64;
        let pmi = ((c12 as f64 * total_f) / (c1 * c2)).log2();
        if pmi > 0.0 {
            let score = (pmi * scale).round() as i32;
            if score > 0 {
                scored.push((w1, w2, score, c12));
            }
        }
    }

    // 各共起元ごとの上位絞り込み
    if opts.per_word_top_k.is_some() || opts.per_word_top_ratio.is_some() {
        let mut adj: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, (w1, w2, _, _)) in scored.iter().enumerate() {
            adj.entry(w1.as_str()).or_default().push(idx);
            adj.entry(w2.as_str()).or_default().push(idx);
        }

        let mut keep = vec![false; scored.len()];
        for indices in adj.values_mut() {
            let len = indices.len();
            let k_from_ratio = opts.per_word_top_ratio.map(|r| {
                let clamped = r.clamp(0.0, 1.0);
                (((len as f64) * clamped).ceil() as usize).max(if clamped > 0.0 { 1 } else { 0 })
            });
            let k = match (opts.per_word_top_k, k_from_ratio) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => len,
            };
            if k == 0 {
                continue;
            }
            if k < len {
                indices.select_nth_unstable_by(k, |&ia, &ib| {
                    let a = &scored[ia];
                    let b = &scored[ib];
                    b.3.cmp(&a.3).then_with(|| b.2.cmp(&a.2))
                });
                for &idx in &indices[..k] {
                    keep[idx] = true;
                }
            } else {
                for &idx in indices.iter() {
                    keep[idx] = true;
                }
            }
        }

        let mut filtered = Vec::with_capacity(scored.len());
        for (idx, item) in scored.into_iter().enumerate() {
            if keep[idx] {
                filtered.push(item);
            }
        }
        scored = filtered;
    }

    // 全体の上位絞り込み
    let limit_from_ratio = opts.top_ratio.map(|r| {
        let clamped = r.clamp(0.0, 1.0);
        ((scored.len() as f64) * clamped).round() as usize
    });
    let limit = match (opts.top_n, limit_from_ratio) {
        (Some(n), Some(r)) => Some(n.min(r)),
        (Some(n), None) => Some(n),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    };

    if let Some(lim) = limit
        && lim < scored.len()
    {
        if lim == 0 {
            scored.clear();
        } else {
            scored.select_nth_unstable_by(lim, |a, b| {
                b.3.cmp(&a.3)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            scored.truncate(lim);
        }
    }

    let mut out: Vec<(String, String, i32)> = scored
        .into_iter()
        .map(|(w1, w2, score, _)| (w1, w2, score))
        .collect();
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Ok(out)
}

/// 有向バイグラム TSV (`>prev\tnext\tcount`) から Interpolated Kneser-Ney 2-gram に基づく
/// 正の対数確率比スコア（KN-PMI） `(w1, w2, score)` を算出する。
///
/// 継続確率 `P_cont(next) = U(*, next) / U(*, *)` に対する Kneser-Ney 2-gram 確率:
/// `P_KN(next | prev) = max(0, C(prev, next) - D) / C(prev, *) + (D * U(prev, *) / C(prev, *)) * P_cont(next)`
/// の比から `score = round(max(0, log2(P_KN(next | prev) / P_cont(next))) * scale)` を計算する。
///
/// - 周辺頻度 `C(prev, *)` および異なり数統計 `U(prev, *)`, `U(*, next)`, `U(*, *)` は TSV 全行から算出する。
/// - 出力対象は `count >= min_count` かつ `score > 0` のペアとし、
///   `per_word_top_k` / `per_word_top_ratio` は先行語 `prev` ごとに適用する。
pub fn compute_kneser_ney_bigram_from_tsv_with_options(
    path: &Path,
    min_count: u64,
    scale: f64,
    discount: f64,
    opts: PpmiFilterOptions,
) -> Result<Vec<(String, String, i32)>> {
    compute_kneser_ney_bigram_from_tsvs_with_options(&[path], min_count, scale, discount, opts)
}

/// 複数の有向バイグラム / 格フレーム TSV を合算して Interpolated Kneser-Ney スコアを算出する。
pub fn compute_kneser_ney_bigram_from_tsvs_with_options<P: AsRef<Path>>(
    paths: &[P],
    min_count: u64,
    scale: f64,
    discount: f64,
    opts: PpmiFilterOptions,
) -> Result<Vec<(String, String, i32)>> {
    let d = discount.clamp(1e-6, 0.999_999);
    let mut pairs: Vec<(String, String, u64)> = Vec::new();
    let mut c_prev: HashMap<String, u64> = HashMap::new();
    let mut u_prev: HashMap<String, u64> = HashMap::new();
    let mut u_next: HashMap<String, u64> = HashMap::new();
    let mut u_total: u64 = 0;

    if paths.len() == 1 {
        let path = paths[0].as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open bigram TSV: {}", path.display()))?;
        let reader = BufReader::new(file);

        for (line_no, line) in reader.lines().enumerate() {
            let line = line.with_context(|| format!("Failed to read line {}", line_no + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            let (prev_owned, next_str, c_str) = match cols.as_slice() {
                [prev, next, c] => (prev.to_string(), *next, *c),
                // 4列の格フレーム TSV: `arg\tparticle\tpred\tcount`
                [arg, particle, pred, c] if !arg.is_empty() && !particle.is_empty() => {
                    (format_case_key(arg, particle), *pred, *c)
                }
                _ => continue,
            };
            let Ok(count) = c_str.parse::<u64>() else {
                continue;
            };
            if count == 0 || prev_owned.is_empty() || next_str.is_empty() || prev_owned == next_str
            {
                continue;
            }
            *c_prev.entry(prev_owned.clone()).or_insert(0) += count;
            *u_prev.entry(prev_owned.clone()).or_insert(0) += 1;
            *u_next.entry(next_str.to_string()).or_insert(0) += 1;
            u_total = u_total.saturating_add(1);
            if count >= min_count {
                pairs.push((prev_owned, next_str.to_string(), count));
            }
        }
    } else {
        let mut merged: HashMap<(String, String), u64> = HashMap::new();
        for p in paths {
            let path = p.as_ref();
            let file = File::open(path)
                .with_context(|| format!("Failed to open bigram TSV: {}", path.display()))?;
            let reader = BufReader::new(file);
            for (line_no, line) in reader.lines().enumerate() {
                let line = line.with_context(|| format!("Failed to read line {}", line_no + 1))?;
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = trimmed.split('\t').collect();
                let (prev_owned, next_str, c_str) = match cols.as_slice() {
                    [prev, next, c] => (prev.to_string(), *next, *c),
                    [arg, particle, pred, c] if !arg.is_empty() && !particle.is_empty() => {
                        (format_case_key(arg, particle), *pred, *c)
                    }
                    _ => continue,
                };
                let Ok(count) = c_str.parse::<u64>() else {
                    continue;
                };
                if count == 0
                    || prev_owned.is_empty()
                    || next_str.is_empty()
                    || prev_owned == next_str
                {
                    continue;
                }
                *merged.entry((prev_owned, next_str.to_string())).or_insert(0) += count;
            }
        }
        for ((prev_owned, next_owned), count) in merged {
            *c_prev.entry(prev_owned.clone()).or_insert(0) += count;
            *u_prev.entry(prev_owned.clone()).or_insert(0) += 1;
            *u_next.entry(next_owned.clone()).or_insert(0) += 1;
            u_total = u_total.saturating_add(1);
            if count >= min_count {
                pairs.push((prev_owned, next_owned, count));
            }
        }
    }

    if u_total == 0 || pairs.is_empty() {
        return Ok(Vec::new());
    }

    let u_total_f = u_total as f64;
    // (prev, next, score, count)
    let mut scored: Vec<(String, String, i32, u64)> = Vec::with_capacity(pairs.len());
    for (prev, next, c_ab) in pairs {
        let cp = *c_prev.get(&prev).unwrap_or(&1) as f64;
        let up = *u_prev.get(&prev).unwrap_or(&1) as f64;
        let un = *u_next.get(&next).unwrap_or(&1) as f64;
        let p_cont = un / u_total_f;
        if cp <= 0.0 || p_cont <= 0.0 {
            continue;
        }
        let discounted = (c_ab as f64 - d).max(0.0);
        let p_kn = discounted / cp + (d * up / cp) * p_cont;
        let ratio = p_kn / p_cont;
        if ratio > 1.0 {
            let score = (ratio.log2() * scale).round() as i32;
            if score > 0 {
                scored.push((prev, next, score, c_ab));
            }
        }
    }

    // 各先行語ごとの上位絞り込み（count 降順、同点は score 降順）
    if opts.per_word_top_k.is_some() || opts.per_word_top_ratio.is_some() {
        let mut by_prev: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, (prev, _, _, _)) in scored.iter().enumerate() {
            by_prev.entry(prev.as_str()).or_default().push(idx);
        }

        let mut keep = vec![false; scored.len()];
        for (prev_key, indices) in by_prev.iter_mut() {
            let len = indices.len();
            let k_from_ratio = opts.per_word_top_ratio.map(|r| {
                let clamped = r.clamp(0.0, 1.0);
                (((len as f64) * clamped).ceil() as usize).max(if clamped > 0.0 { 1 } else { 0 })
            });
            let mut k = match (opts.per_word_top_k, k_from_ratio) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => len,
            };
            // クラス代表トークン（><数詞>, ><人名> 等）は全語彙が合流するため上限を大幅に緩和する
            if prev_key.starts_with("><") && k > 0 {
                k = k.max(500).min(len);
            }
            if k == 0 {
                continue;
            }
            if k < len {
                indices.select_nth_unstable_by(k, |&ia, &ib| {
                    let a = &scored[ia];
                    let b = &scored[ib];
                    b.3.cmp(&a.3).then_with(|| b.2.cmp(&a.2))
                });
                for &idx in &indices[..k] {
                    keep[idx] = true;
                }
            } else {
                for &idx in indices.iter() {
                    keep[idx] = true;
                }
            }
        }

        let mut filtered = Vec::with_capacity(scored.len());
        for (idx, item) in scored.into_iter().enumerate() {
            if keep[idx] {
                filtered.push(item);
            }
        }
        scored = filtered;
    }

    // 全体の上位絞り込み
    let limit_from_ratio = opts.top_ratio.map(|r| {
        let clamped = r.clamp(0.0, 1.0);
        ((scored.len() as f64) * clamped).round() as usize
    });
    let limit = match (opts.top_n, limit_from_ratio) {
        (Some(n), Some(r)) => Some(n.min(r)),
        (Some(n), None) => Some(n),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    };

    if let Some(lim) = limit
        && lim < scored.len()
    {
        if lim == 0 {
            scored.clear();
        } else {
            scored.select_nth_unstable_by(lim, |a, b| {
                b.3.cmp(&a.3)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            scored.truncate(lim);
        }
    }

    // rerank_scores テーブル格納用に (w1 <= w2) で正規化
    let mut out: Vec<(String, String, i32)> = scored
        .into_iter()
        .map(|(prev, next, score, _)| {
            if prev <= next {
                (prev, next, score)
            } else {
                (next, prev, score)
            }
        })
        .collect();
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Ok(out)
}

/// 有向トライグラム TSV (`>>prev2:prev1\tnext\tcount`) から、
/// Interpolated Kneser-Ney 3-gram（3-gram → 2-gram 継続確率 → 1-gram 継続確率）の
/// 2-gram に対する純増対数確率比スコア `(w1, w2, score)` を算出する。
pub fn compute_kneser_ney_trigram_from_tsv_with_options(
    path: &Path,
    min_count: u64,
    scale: f64,
    discount: f64,
    opts: PpmiFilterOptions,
) -> Result<Vec<(String, String, i32)>> {
    compute_kneser_ney_trigram_from_tsvs_with_options(&[path], min_count, scale, discount, opts)
}

pub fn compute_kneser_ney_trigram_from_tsvs_with_options<P: AsRef<Path>>(
    paths: &[P],
    min_count: u64,
    scale: f64,
    discount: f64,
    opts: PpmiFilterOptions,
) -> Result<Vec<(String, String, i32)>> {
    let d = discount.clamp(1e-6, 0.999_999);
    let mut pairs: Vec<(String, String, String, u64)> = Vec::new();
    let mut c_ab: HashMap<String, u64> = HashMap::new();
    let mut u_ab: HashMap<String, u64> = HashMap::new();
    let mut u_xbc: HashMap<(String, String), u64> = HashMap::new();

    for path in paths {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open trigram TSV: {}", path.display()))?;
        let reader = BufReader::new(file);

        for (line_no, line) in reader.lines().enumerate() {
            let line = line.with_context(|| format!("Failed to read line {} in {}", line_no + 1, path.display()))?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut cols = trimmed.split('\t');
            let (Some(ctx_key), Some(c), Some(c_str)) = (cols.next(), cols.next(), cols.next()) else {
                continue;
            };
            let Ok(count) = c_str.parse::<u64>() else {
                continue;
            };
            if count == 0 || ctx_key.is_empty() || c.is_empty() {
                continue;
            }
            let Some(rest) = ctx_key.strip_prefix(">>") else {
                continue;
            };
            let Some((a, b)) = rest.split_once(':') else {
                continue;
            };
            if a.is_empty() || b.is_empty() {
                continue;
            }
            *c_ab.entry(ctx_key.to_string()).or_insert(0) += count;
            *u_ab.entry(ctx_key.to_string()).or_insert(0) += 1;
            *u_xbc.entry((b.to_string(), c.to_string())).or_insert(0) += 1;

            if count >= min_count {
                pairs.push((ctx_key.to_string(), b.to_string(), c.to_string(), count));
            }
        }
    }

    if u_xbc.is_empty() || pairs.is_empty() {
        return Ok(Vec::new());
    }

    let mut u_xbx: HashMap<String, u64> = HashMap::new();
    let mut r_xbx: HashMap<String, u64> = HashMap::new();
    let mut u_bg_c: HashMap<String, u64> = HashMap::new();
    let u_bg_total = u_xbc.len() as f64;

    for ((b, c), &cnt) in &u_xbc {
        *u_xbx.entry(b.clone()).or_insert(0) += cnt;
        *r_xbx.entry(b.clone()).or_insert(0) += 1;
        *u_bg_c.entry(c.clone()).or_insert(0) += 1;
    }

    let mut scored: Vec<(String, String, i32, u64)> = Vec::with_capacity(pairs.len());
    for (ctx_key, b, c, c_abc) in pairs {
        let cab = *c_ab.get(&ctx_key).unwrap_or(&1) as f64;
        let uab = *u_ab.get(&ctx_key).unwrap_or(&1) as f64;
        let u_bc = *u_xbc.get(&(b.clone(), c.clone())).unwrap_or(&1) as f64;
        let u_b = *u_xbx.get(&b).unwrap_or(&1) as f64;
        let r_b = *r_xbx.get(&b).unwrap_or(&1) as f64;
        let u_c = *u_bg_c.get(&c).unwrap_or(&1) as f64;

        let p1 = u_c / u_bg_total;
        let p2 = (u_bc - d).max(0.0) / u_b + (d * r_b / u_b) * p1;
        if p2 <= 0.0 {
            continue;
        }
        let p3 = (c_abc as f64 - d).max(0.0) / cab + (d * uab / cab) * p2;
        let ratio = p3 / p2;
        if ratio > 1.0 {
            let score = (ratio.log2() * scale).round() as i32;
            if score > 0 {
                scored.push((ctx_key, c, score, c_abc));
            }
        }
    }

    if opts.per_word_top_k.is_some() || opts.per_word_top_ratio.is_some() {
        let mut by_ctx: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, (ctx, _, _, _)) in scored.iter().enumerate() {
            by_ctx.entry(ctx.as_str()).or_default().push(idx);
        }

        let mut keep = vec![false; scored.len()];
        for indices in by_ctx.values_mut() {
            let len = indices.len();
            let k_from_ratio = opts.per_word_top_ratio.map(|r| {
                let clamped = r.clamp(0.0, 1.0);
                (((len as f64) * clamped).ceil() as usize).max(if clamped > 0.0 { 1 } else { 0 })
            });
            let k = match (opts.per_word_top_k, k_from_ratio) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => len,
            };
            if k == 0 {
                continue;
            }
            if k < len {
                indices.select_nth_unstable_by(k, |&ia, &ib| {
                    let a = &scored[ia];
                    let b = &scored[ib];
                    b.3.cmp(&a.3).then_with(|| b.2.cmp(&a.2))
                });
                for &idx in &indices[..k] {
                    keep[idx] = true;
                }
            } else {
                for &idx in indices.iter() {
                    keep[idx] = true;
                }
            }
        }

        let mut filtered = Vec::with_capacity(scored.len());
        for (idx, item) in scored.into_iter().enumerate() {
            if keep[idx] {
                filtered.push(item);
            }
        }
        scored = filtered;
    }

    let limit_from_ratio = opts.top_ratio.map(|r| {
        let clamped = r.clamp(0.0, 1.0);
        ((scored.len() as f64) * clamped).round() as usize
    });
    let limit = match (opts.top_n, limit_from_ratio) {
        (Some(n), Some(r)) => Some(n.min(r)),
        (Some(n), None) => Some(n),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    };

    if let Some(lim) = limit
        && lim < scored.len()
    {
        if lim == 0 {
            scored.clear();
        } else {
            scored.select_nth_unstable_by(lim, |a, b| {
                b.3.cmp(&a.3)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            scored.truncate(lim);
        }
    }

    let mut out: Vec<(String, String, i32)> = scored
        .into_iter()
        .map(|(ctx, next, score, _)| {
            if ctx <= next {
                (ctx, next, score)
            } else {
                (next, ctx, score)
            }
        })
        .collect();
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cooc_counter_counts_normalized_pairs_within_window() {
        let mut counter = CoocCounter::new();
        counter.add_sentence(&["歯", "痛い", "歯医者"], 2);
        // (歯, 痛い), (歯, 歯医者), (痛い, 歯医者)
        assert_eq!(counter.len(), 3);
        assert_eq!(counter.get("歯", "痛い"), Some(1));
        assert_eq!(counter.get("歯", "歯医者"), Some(1));
    }

    #[test]
    fn compute_ppmi_scores_strongly_associated_pairs_higher() {
        let dir = std::env::temp_dir().join("sudachi_ppmi_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("cooc.tsv");

        let mut c = CoocCounter::new();
        for _ in 0..10 {
            c.add_sentence(&["歯", "痛い", "歯医者"], 3);
            c.add_sentence(&["車", "壊れる", "廃車"], 3);
        }
        // ノイズ共起
        c.add_sentence(&["歯", "車"], 1);
        c.write_tsv(&path, 1).unwrap();

        let ppmi = compute_ppmi_from_cooc_tsv(&path, 1, 100.0).unwrap();
        let score_ha = ppmi
            .iter()
            .find(|(a, b, _)| a == "歯" && b == "歯医者")
            .map(|x| x.2)
            .unwrap_or(0);
        let score_noise = ppmi
            .iter()
            .find(|(a, b, _)| a == "歯" && b == "車")
            .map(|x| x.2)
            .unwrap_or(0);
        assert!(score_ha > score_noise);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pos_classification_maps_proper_nouns_and_excludes_non_independent_verbs() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(
            classify_sudachi_pos(&s(&["名詞", "固有名詞", "地名", "一般", "*", "*"])),
            CoocPosClass::Class(CLASS_PLACE)
        );
        assert_eq!(
            crate::span_dict::BaseRole::Place.cooc_class(),
            CoocPosClass::Class(CLASS_PLACE)
        );
        assert_eq!(
            classify_sudachi_pos(&s(&["名詞", "固有名詞", "人名", "姓", "*", "*"])),
            CoocPosClass::Class(CLASS_PERSON)
        );
        assert_eq!(
            crate::span_dict::BaseRole::Person.cooc_class(),
            CoocPosClass::Class(CLASS_PERSON)
        );
        assert_eq!(
            classify_sudachi_pos(&s(&["名詞", "数詞", "*", "*", "*", "*"])),
            CoocPosClass::Class(CLASS_NUMERAL)
        );
        assert_eq!(
            crate::span_dict::BaseRole::Numeral.cooc_class(),
            CoocPosClass::Class(CLASS_NUMERAL)
        );
        assert_eq!(
            classify_sudachi_pos(&s(&["動詞", "非自立可能", "*", "*", "サ行変格", "連用形"])),
            CoocPosClass::Exclude
        );
        assert_eq!(
            crate::span_dict::BaseRole::Aux.cooc_class(),
            CoocPosClass::Exclude
        );
        assert_eq!(
            classify_sudachi_pos(&s(&["名詞", "普通名詞", "一般", "*", "*", "*"])),
            CoocPosClass::Surface
        );
        assert_eq!(
            crate::span_dict::BaseRole::Noun.cooc_class(),
            CoocPosClass::Surface
        );

        let mut counter = CoocCounter::new();
        counter.add_sentence_with_lemmas(
            &[
                (CLASS_PLACE, CLASS_PLACE),
                (CLASS_PERSON, CLASS_PERSON),
                ("方面", "方面"),
            ],
            2,
        );
        // クラス同士 (<地名>, <人名>) は除外され、(<地名>, 方面) と (<人名>, 方面) のみ残る
        assert_eq!(counter.len(), 2);
        assert_eq!(counter.get(CLASS_PLACE, "方面"), Some(1));
    }

    #[test]
    fn case_frame_four_column_tsv_roundtrip() {
        let mut cf = CoocCounter::new();
        for _ in 0..10 {
            cf.add_directed_pair(&format_case_key("熱", "を"), "測る");
        }
        for _ in 0..8 {
            cf.add_directed_pair(&format_case_key("解決", "を"), "図る");
        }
        for _ in 0..6 {
            cf.add_directed_pair(&format_case_key(CLASS_PLACE, "へ"), "向かう");
        }
        cf.add_directed_pair(&format_case_key("水", "を"), "飲む"); // count=1 -> filtered out

        let tmp = std::env::temp_dir().join("test_case_frame_4col.tsv");
        let written = cf.write_case_frame_tsv(&tmp, 5).unwrap();
        assert_eq!(written, 3);

        let content = std::fs::read_to_string(&tmp).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(
            lines,
            vec![
                "<地名>\tへ\t向かう\t6",
                "熱\tを\t測る\t10",
                "解決\tを\t図る\t8",
            ]
        );

        let ppmi = compute_ppmi_from_cooc_tsv(&tmp, 1, 100.0).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(ppmi.len(), 3);
        // rerank_scores 格納時は辞書順正規化 (w1 <= w2) で `測る` × `熱:を` になる
        assert!(
            ppmi.iter()
                .any(|(w1, w2, s)| w1 == "測る" && w2 == "熱:を" && *s > 0)
        );
        assert!(
            ppmi.iter()
                .any(|(w1, w2, s)| w1 == "<地名>:へ" && w2 == "向かう" && *s > 0)
        );
    }

    #[test]
    fn kneser_ney_bigram_prefers_low_continuation_diversity_and_applies_discount() {
        // 同じ先行語 `>サン`・同じ頻度 10 でも、
        // - `フランシスコ` は `>サン` の後ろにしか現れない (U(*, フランシスコ) = 1)
        // - `する` は多数の語の後ろに現れる (U(*, する) = 5)
        // ため、Kneser-Ney では `>サン -> フランシスコ` のスコアが大幅に高くなる。
        let dir = std::env::temp_dir().join("sudachi_kn_bigram_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("bigrams.tsv");
        let tsv = concat!(
            ">サン\tフランシスコ\t10\n",
            ">サン\tする\t10\n",
            ">A\tする\t10\n",
            ">B\tする\t10\n",
            ">C\tする\t10\n",
            ">D\tする\t10\n",
            ">X\tノイズ\t1\n",
        );
        std::fs::write(&path, tsv).unwrap();

        let scores = compute_kneser_ney_bigram_from_tsv_with_options(
            &path,
            1,
            100.0,
            DEFAULT_KN_DISCOUNT,
            PpmiFilterOptions::default(),
        )
        .unwrap();

        let find_score = |a: &str, b: &str| {
            let (k1, k2) = if a <= b { (a, b) } else { (b, a) };
            scores
                .iter()
                .find(|(w1, w2, _)| w1 == k1 && w2 == k2)
                .map(|x| x.2)
                .unwrap_or(0)
        };

        let s_francisco = find_score(">サン", "フランシスコ");
        let s_suru = find_score(">サン", "する");
        let s_noise = find_score(">X", "ノイズ");
        assert!(
            s_francisco > s_suru,
            "expected francisco ({s_francisco}) > suru ({s_suru})"
        );
        assert!(s_francisco > 0 && s_suru == 0 && s_noise > 0);

        // per_word_top_k = 1 の場合、>サン からは上位 1 件 (フランシスコ) のみ残る
        let top1 = compute_kneser_ney_bigram_from_tsv_with_options(
            &path,
            1,
            100.0,
            DEFAULT_KN_DISCOUNT,
            PpmiFilterOptions {
                per_word_top_k: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        let has_san_francisco = top1
            .iter()
            .any(|(w1, w2, _)| w1 == ">サン" && w2 == "フランシスコ");
        let has_san_suru = top1.iter().any(|(w1, w2, _)| w1 == ">サン" && w2 == "する");
        assert!(has_san_francisco && !has_san_suru);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kneser_ney_trigram_boosts_particle_bridged_specific_context() {
        let dir = std::env::temp_dir().join("sudachi_kn_trigram_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("trigrams.tsv");
        let tsv = concat!(
            ">>工場:の\t稼働率\t10\n",
            ">>工場:の\t生産\t5\n",
            ">>企業:の\t利益\t10\n",
            ">>学校:の\t生徒\t10\n",
            ">>病院:の\t医師\t10\n",
        );
        std::fs::write(&path, tsv).unwrap();

        let scores = compute_kneser_ney_trigram_from_tsv_with_options(
            &path,
            1,
            100.0,
            DEFAULT_KN_DISCOUNT,
            PpmiFilterOptions::default(),
        )
        .unwrap();

        let s = scores
            .iter()
            .find(|(w1, w2, _)| w1 == ">>工場:の" && w2 == "稼働率")
            .map(|x| x.2)
            .unwrap_or(0);
        assert!(s > 0, "expected positive KN 3-gram score, got {s}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sahen_noun_recognized_as_predicate_and_kn_reads_four_col_case_frames() {
        let sahen = ["名詞", "普通名詞", "サ変可能", "*", "*", "*"]
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        assert!(is_sudachi_sahen_noun_pos(&sahen));
        assert!(is_sudachi_predicate_pos(&sahen));
        assert!(crate::span_dict::BaseRole::SahenNoun.can_pred());

        let dir = std::env::temp_dir().join("sudachi_kn_case_4col_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("case.tsv");
        let tsv = concat!(
            "稼働率\tを\t改善\t20\n",
            "問題\tを\t解決\t15\n",
            "計画\tを\t行う\t10\n",
            "調査\tを\t行う\t10\n",
            "実験\tを\t行う\t10\n",
            "会議\tを\t行う\t10\n",
        );
        std::fs::write(&path, tsv).unwrap();

        let scores = compute_kneser_ney_bigram_from_tsv_with_options(
            &path,
            1,
            100.0,
            DEFAULT_KN_DISCOUNT,
            PpmiFilterOptions::default(),
        )
        .unwrap();
        let find_score = |a: &str, b: &str| {
            let (k1, k2) = if a <= b { (a, b) } else { (b, a) };
            scores
                .iter()
                .find(|(w1, w2, _)| w1 == k1 && w2 == k2)
                .map(|x| x.2)
                .unwrap_or(0)
        };
        assert!(find_score("稼働率:を", "改善") > find_score("計画:を", "行う"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merges_multiple_tsv_files_for_ppmi_and_kn() {
        let dir = std::env::temp_dir().join("sudachi_multi_tsv_merge_test");
        let _ = std::fs::create_dir_all(&dir);
        let p1 = dir.join("part1.tsv");
        let p2 = dir.join("part2.tsv");
        let combined = dir.join("combined.tsv");

        std::fs::write(&p1, "歯\t歯医者\t6\n車\t廃車\t5\n").unwrap();
        std::fs::write(&p2, "歯\t歯医者\t4\n犬\t散歩\t8\n").unwrap();
        std::fs::write(&combined, "歯\t歯医者\t10\n車\t廃車\t5\n犬\t散歩\t8\n").unwrap();

        let multi_ppmi = compute_ppmi_from_cooc_tsvs_with_options(
            &[&p1, &p2],
            1,
            100.0,
            PpmiFilterOptions::default(),
        )
        .unwrap();
        let single_ppmi = compute_ppmi_from_cooc_tsv_with_options(
            &combined,
            1,
            100.0,
            PpmiFilterOptions::default(),
        )
        .unwrap();
        assert_eq!(multi_ppmi, single_ppmi);

        let multi_kn = compute_kneser_ney_bigram_from_tsvs_with_options(
            &[&p1, &p2],
            1,
            100.0,
            DEFAULT_KN_DISCOUNT,
            PpmiFilterOptions::default(),
        )
        .unwrap();
        let single_kn = compute_kneser_ney_bigram_from_tsv_with_options(
            &combined,
            1,
            100.0,
            DEFAULT_KN_DISCOUNT,
            PpmiFilterOptions::default(),
        )
        .unwrap();
        assert_eq!(multi_kn, single_kn);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
