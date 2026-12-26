//! SQLite IME 辞書 DB（`output/system_dict.db`）から SKK 形式の辞書ファイル
//! （UTF-8、`;; okuri-ari entries.` / `;; okuri-nasi entries.`）を生成するモジュール。
//!
//! ## SKK 辞書フォーマット規約
//! - `;; okuri-ari entries.` セクション: 見出し語の **降順**
//! - `;; okuri-nasi entries.` セクション: 見出し語の **昇順**
//! - 各行: `<見出し語> /<候補1>/<候補2>/.../`
//! - 候補文字列に `/`・`;` 等が含まれる場合は `(concat "...")` 形式でエスケープ

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OpenFlags, params};

use crate::sqlite_dict::{gzip_path_for_db, hash_and_optionally_gzip, sha256_path_for_db};

const IO_BUF_SIZE: usize = 256 * 1024;
pub const DEFAULT_RANK_PENALTY: i64 = 300;
pub const SKK_DB_SCHEMA_VERSION: u32 = 1;

/// SKK 辞書生成オプション。
#[derive(Debug, Clone)]
pub struct SkkBuildOptions {
    /// 入力 SQLite IME 辞書 DB（例: `output/system_dict.db`）
    pub db_path: PathBuf,
    /// 出力 SKK テキスト辞書ファイルパス（例: `SKK-JISYO.sudachi.utf8`、`None` でテキスト出力なし）
    pub out_path: Option<PathBuf>,
    /// 出力 SKK SQLite DB ファイルパス（例: `output/skk_dict.db`、`None` で DB 出力なし）
    pub out_db_path: Option<PathBuf>,
    /// SQLite DB 生成時に `VACUUM` を実行するか
    pub vacuum: bool,
    /// SQLite DB 出力時に SHA-256 ハッシュファイル（`<stem>.sha256.txt`）を同時出力するか
    pub write_sha256: bool,
    /// SQLite DB 出力時に gzip 圧縮ファイル（`<out_db>.gz`）を同時出力するか
    pub write_gzip: bool,
    /// この生起コストを超えるノードを除外（`None` で無制限）
    pub max_cost: Option<i64>,
    /// 1 見出し語あたりの最大候補数（`None` で無制限）
    pub max_candidates: Option<usize>,
    /// 候補並び順スコア算出時の順位ペナルティ（`score = cost + rank * rank_penalty`）
    pub rank_penalty: i64,
    /// 記号・補助記号（絵文字等）を含めるか
    pub include_symbols: bool,
    /// 固有名詞を含めるか
    pub include_proper_nouns: bool,
    /// 助詞・助動詞・文語助動詞を含めるか
    pub include_aux: bool,
    /// 接頭辞に `読み>`、接尾辞（名詞的・形状詞的）に `>読み` マーカーを付与するか
    pub affix_markers: bool,
    /// 数詞・助数詞・数値接頭辞（第・約）から SKK 数値変換（`#`）エントリを生成するか
    pub generate_num_entries: bool,
    /// 読みと同一のかな（ひらがな・カタカナ）のみの候補も残すか
    pub include_same_kana: bool,
    /// 各候補に `;品詞` アノテーションを付与するか
    pub annotate_pos: bool,
    /// 品詞文字列にこの部分文字列を含む品詞のみ対象（`None` で全対象品詞）
    pub pos_filter: Option<String>,
}

impl Default for SkkBuildOptions {
    fn default() -> Self {
        Self {
            db_path: PathBuf::from("output/system_dict.db"),
            out_path: Some(PathBuf::from("SKK-JISYO.sudachi.utf8")),
            out_db_path: Some(PathBuf::from("output/skk_dict.db")),
            vacuum: true,
            write_sha256: true,
            write_gzip: true,
            max_cost: None,
            max_candidates: None,
            rank_penalty: DEFAULT_RANK_PENALTY,
            include_symbols: true,
            include_proper_nouns: true,
            include_aux: false,
            affix_markers: true,
            generate_num_entries: true,
            include_same_kana: false,
            annotate_pos: false,
            pos_filter: None,
        }
    }
}

/// SKK 辞書生成の統計情報。
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SkkBuildStats {
    pub rows_read: u64,
    pub rows_skipped: u64,
    pub okuri_ari_entries: usize,
    pub okuri_ari_candidates: usize,
    pub okuri_nasi_entries: usize,
    pub okuri_nasi_candidates: usize,
    pub db_sha256: Option<String>,
    pub sha256_path: Option<PathBuf>,
    pub gz_path: Option<PathBuf>,
    pub gz_bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PosKind {
    Skip,
    OkuriNasi,
    Inflected,
    Prefix,
    Suffix,
}

#[derive(Debug, Clone)]
struct CandidateScore {
    score: i64,
    pos_tag: String,
}

/// 品詞タグから SKK 辞書での扱いを分類する。
fn classify_pos(pos_tag: &str, options: &SkkBuildOptions) -> PosKind {
    if pos_tag == "BOS/EOS" || pos_tag.is_empty() {
        return PosKind::Skip;
    }
    if pos_tag.starts_with("助詞")
        || pos_tag.starts_with("助動詞")
        || pos_tag.starts_with("文語助動詞")
    {
        return if options.include_aux {
            PosKind::OkuriNasi
        } else {
            PosKind::Skip
        };
    }
    if pos_tag.starts_with("固有名詞") || pos_tag.starts_with("名詞-固有名詞") {
        return if options.include_proper_nouns {
            PosKind::OkuriNasi
        } else {
            PosKind::Skip
        };
    }
    if pos_tag.starts_with("記号") || pos_tag.starts_with("補助記号") {
        return if options.include_symbols {
            PosKind::OkuriNasi
        } else {
            PosKind::Skip
        };
    }
    if pos_tag.starts_with("動詞-") {
        return PosKind::Inflected;
    }
    if pos_tag.starts_with("形容詞-") {
        if pos_tag.ends_with("-語幹") {
            return PosKind::OkuriNasi;
        }
        return PosKind::Inflected;
    }
    if pos_tag.starts_with("接頭辞") {
        return PosKind::Prefix;
    }
    if pos_tag.starts_with("接尾辞-") {
        if pos_tag.starts_with("接尾辞-動詞的-")
            || (pos_tag.starts_with("接尾辞-形容詞的-") && !pos_tag.ends_with("-語幹"))
            || (pos_tag.starts_with("接尾辞-文語-") && !pos_tag.ends_with("-語幹"))
        {
            return PosKind::Inflected;
        }
        return PosKind::Suffix;
    }
    PosKind::OkuriNasi
}

/// ひらがな（`ぁ`〜`ゖ`）か判定する。
fn is_hiragana(ch: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&ch)
}

/// カタカナ（`ァ`〜`ヶ`）を対応するひらがな（`ぁ`〜`ゖ`）へ変換する。
fn katakana_to_hiragana(s: &str) -> String {
    s.chars()
        .map(|ch| {
            if ('\u{30A1}'..='\u{30F6}').contains(&ch) {
                char::from_u32(ch as u32 - 0x60).unwrap_or(ch)
            } else {
                ch
            }
        })
        .collect()
}

/// `surface` が `reading` と同一（ひらがな完全一致、または読みをそのままカタカナにしただけ）か判定する。
pub fn is_same_kana(reading: &str, surface: &str) -> bool {
    surface == reading || katakana_to_hiragana(surface) == reading
}

/// カタカナまたは長音記号だけで構成されているか判定する。
fn is_katakana_only(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| ('\u{30A1}'..='\u{30F6}').contains(&c) || c == 'ー')
}

/// 数値変換（`#`）エントリの対象となる位取り数詞か判定する。
fn is_numeral_unit_surface(surface: &str) -> bool {
    matches!(
        surface,
        "十" | "百" | "千" | "万" | "萬" | "億" | "兆" | "京" | "垓" | "杼" | "穣" | "溝" | "澗" | "正" | "載" | "極"
    )
}

/// 助数詞・位取り数詞・数値接頭辞（第・約）に対して SKK 数値変換（`#`）候補を登録する。
fn insert_numeric_candidates(
    okuri_nasi: &mut BTreeMap<String, HashMap<String, CandidateScore>>,
    pos_tag: &str,
    reading: &str,
    surface: &str,
    score: i64,
    rank: i64,
) {
    // ひらがなそのまま、促音終わり（音便形）、および非最優先のカタカナ化のみの表記（例: ねん->ネン）は除外
    if surface == reading || reading.ends_with('っ') || (rank > 0 && is_same_kana(reading, surface))
    {
        return;
    }

    if pos_tag == "接頭辞-第"
        || pos_tag == "接頭辞-約"
        || (pos_tag == "接頭辞" && matches!(surface, "第" | "約"))
    {
        let key = format!("{reading}#");
        for (fmt, penalty) in [("#0", 0), ("#3", 400), ("#1", 800)] {
            let cand = format!("{surface}{fmt}");
            insert_candidate(
                okuri_nasi,
                key.clone(),
                cand,
                score.saturating_add(penalty),
                pos_tag,
            );
        }
        return;
    }

    let is_counter = pos_tag == "接尾辞-名詞的-助数詞" || pos_tag == "名詞-普通名詞-助数詞可能";
    let is_num_unit = pos_tag == "名詞-数詞" && is_numeral_unit_surface(surface);
    if !is_counter && !is_num_unit {
        return;
    }

    let key = format!("#{reading}");
    let formats: &[(&str, i64)] = if surface.chars().any(|c| c.is_ascii_alphanumeric()) {
        // ASCII 英字・数字を含む単位（fps, A, cm, Wb/m2 等）は半角数字 #0 のみ
        &[("#0", 0)]
    } else if is_katakana_only(surface) {
        // カタカナ単位（インチ、メートル、ドル等）は半角 #0 と全角 #1
        &[("#0", 0), ("#1", 800)]
    } else {
        // 漢字・和語系助数詞・位取り数詞は半角 #0・漢数字 #3・全角 #1
        &[("#0", 0), ("#3", 400), ("#1", 800)]
    };

    for &(fmt, penalty) in formats {
        let cand = format!("{fmt}{surface}");
        insert_candidate(
            okuri_nasi,
            key.clone(),
            cand,
            score.saturating_add(penalty),
            pos_tag,
        );
    }
}

/// 送り仮名の先頭ひらがな 1 文字を SKK 送りキー（ASCII 小文字）へ変換する。
pub fn hiragana_to_okuri_char(ch: char) -> Option<char> {
    match ch {
        'あ' => Some('a'),
        'い' => Some('i'),
        'う' => Some('u'),
        'え' => Some('e'),
        'お' => Some('o'),
        'か' | 'き' | 'く' | 'け' | 'こ' => Some('k'),
        'が' | 'ぎ' | 'ぐ' | 'げ' | 'ご' => Some('g'),
        'さ' | 'し' | 'す' | 'せ' | 'そ' => Some('s'),
        'ざ' | 'じ' | 'ず' | 'ぜ' | 'ぞ' => Some('z'),
        'た' | 'ち' | 'つ' | 'て' | 'と' | 'っ' => Some('t'),
        'だ' | 'ぢ' | 'づ' | 'で' | 'ど' => Some('d'),
        'な' | 'に' | 'ぬ' | 'ね' | 'の' | 'ん' => Some('n'),
        'は' | 'ひ' | 'ふ' | 'へ' | 'ほ' => Some('h'),
        'ば' | 'び' | 'ぶ' | 'べ' | 'ぼ' => Some('b'),
        'ぱ' | 'ぴ' | 'ぷ' | 'ぺ' | 'ぽ' => Some('p'),
        'ま' | 'み' | 'む' | 'め' | 'も' => Some('m'),
        'や' | 'ゆ' | 'よ' => Some('y'),
        'ら' | 'り' | 'る' | 'れ' | 'ろ' => Some('r'),
        'わ' | 'ゐ' | 'ゑ' | 'を' => Some('w'),
        _ => None,
    }
}

/// 活用語の `(reading, surface)` から SKK 送りありエントリ `(okuri_key, stem_surface)` を抽出する。
///
/// `surface` の末尾に連続するひらがな部分を送り仮名とみなし、`reading` の末尾と一致する場合に
/// `(語幹読み + 送りキー, 語幹表記)` を返す。
/// 送り仮名が 0 文字の場合や、語幹が空になる場合、読みと送り仮名が一致しない場合は `None` を返す。
pub fn extract_okuri_ari(reading: &str, surface: &str) -> Option<(String, String)> {
    // surface の末尾から連続するひらがなの開始バイト位置を求める
    let mut okuri_start = surface.len();
    for (idx, ch) in surface.char_indices().rev() {
        if is_hiragana(ch) {
            okuri_start = idx;
        } else {
            break;
        }
    }

    // 送り仮名が無い、または全体がひらがな（語幹が空）
    if okuri_start == surface.len() || okuri_start == 0 {
        return None;
    }

    let stem_surface = &surface[..okuri_start];
    let okuri = &surface[okuri_start..];
    let stem_reading = reading.strip_suffix(okuri)?;
    if stem_reading.is_empty() {
        return None;
    }

    let first_okuri = okuri.chars().next()?;
    let okuri_char = hiragana_to_okuri_char(first_okuri)?;

    let mut key = String::with_capacity(stem_reading.len() + 1);
    key.push_str(stem_reading);
    key.push(okuri_char);
    Some((key, stem_surface.to_string()))
}

/// SKK 見出し語として安全な文字列か検証する。
fn is_valid_skk_key(key: &str) -> bool {
    !key.is_empty()
        && !key
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || c == '/')
}

/// SKK 候補文字列を必要に応じて `(concat "...")` 形式でエスケープする。
pub fn escape_skk_candidate(surface: &str) -> String {
    let needs_escape = surface.contains('/')
        || surface.contains(';')
        || (surface.starts_with('(') && surface.ends_with(')'));
    if !needs_escape {
        return surface.to_string();
    }

    let mut out = String::with_capacity(surface.len() + 16);
    out.push_str("(concat \"");
    for ch in surface.chars() {
        match ch {
            '/' => out.push_str("\\057"),
            ';' => out.push_str("\\073"),
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c => out.push(c),
        }
    }
    out.push_str("\")");
    out
}

/// アノテーション付き候補文字列をフォーマットする。
fn format_skk_candidate(surface: &str, annotation: Option<&str>) -> String {
    let escaped = escape_skk_candidate(surface);
    match annotation {
        Some(ann) if !ann.is_empty() => {
            let safe_ann = ann.replace(['/', '\r', '\n'], "_");
            format!("{escaped};{safe_ann}")
        }
        _ => escaped,
    }
}

fn insert_candidate(
    map: &mut BTreeMap<String, HashMap<String, CandidateScore>>,
    key: String,
    surface: String,
    score: i64,
    pos_tag: &str,
) {
    if !is_valid_skk_key(&key) || surface.is_empty() || surface.chars().any(char::is_control) {
        return;
    }
    let entry = map.entry(key).or_default();
    match entry.get_mut(&surface) {
        Some(existing) => {
            if score < existing.score {
                existing.score = score;
                existing.pos_tag.clear();
                existing.pos_tag.push_str(pos_tag);
            }
        }
        None => {
            entry.insert(
                surface,
                CandidateScore {
                    score,
                    pos_tag: pos_tag.to_string(),
                },
            );
        }
    }
}

/// SQLite IME 辞書 DB から SKK 辞書ファイル（テキストおよび/または SQLite DB）を生成する。
pub fn build_skk_dict(options: &SkkBuildOptions) -> Result<SkkBuildStats> {
    if options.out_path.is_none() && options.out_db_path.is_none() {
        bail!("出力先（out_path または out_db_path）が指定されていません");
    }

    let conn = Connection::open_with_flags(
        &options.db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| {
        format!(
            "SQLite IME 辞書 DB を開けません: {}",
            options.db_path.display()
        )
    })?;

    // span_dict.db (`span_candidates` テーブル) か旧 system_dict.db (`pos_tags` / `dict_nodes`) かを自動判別
    let is_span_dict: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='span_candidates')",
            [],
            |row| row.get(0),
        )
        .unwrap_or(false);

    let mut okuri_ari: BTreeMap<String, HashMap<String, CandidateScore>> = BTreeMap::new();
    let mut okuri_nasi: BTreeMap<String, HashMap<String, CandidateScore>> = BTreeMap::new();
    let mut stats = SkkBuildStats::default();
    let mut saw_numeral = false;

    let mut process_entry = |pos_tag: &str,
                             reading: String,
                             surface: String,
                             cost: i64,
                             score: i64,
                             rank: i64| {
        if let Some(max_cost) = options.max_cost
            && cost > max_cost
        {
            stats.rows_skipped += 1;
            return;
        }

        if let Some(ref filter) = options.pos_filter
            && !pos_tag.contains(filter.as_str())
        {
            stats.rows_skipped += 1;
            return;
        }

        let kind = classify_pos(pos_tag, options);
        if kind == PosKind::Skip {
            stats.rows_skipped += 1;
            return;
        }

        if options.generate_num_entries {
            if pos_tag == "名詞-数詞" {
                saw_numeral = true;
            }
            insert_numeric_candidates(&mut okuri_nasi, pos_tag, &reading, &surface, score, rank);
        }

        match kind {
            PosKind::Skip => unreachable!(),
            PosKind::Inflected => {
                if let Some((okuri_key, stem_surface)) = extract_okuri_ari(&reading, &surface) {
                    // 語幹表記が語幹読みと同一のかな（ひらがな・カタカナ）のみなら既定で除外
                    let stem_reading = &okuri_key[..okuri_key.len() - 1];
                    if !options.include_same_kana && is_same_kana(stem_reading, &stem_surface) {
                        stats.rows_skipped += 1;
                        return;
                    }
                    insert_candidate(&mut okuri_ari, okuri_key, stem_surface, score, pos_tag);
                } else {
                    // 送り仮名が 0 文字の活用形（例: 一段動詞連用形「見」）で、読みと異なる表記なら送りなしへ
                    let all_hiragana = surface.chars().all(is_hiragana);
                    if all_hiragana || (!options.include_same_kana && is_same_kana(&reading, &surface))
                    {
                        stats.rows_skipped += 1;
                        return;
                    }
                    // 末尾がひらがななのに抽出できなかったケース（読み不一致等）はスキップ
                    if surface.chars().last().is_some_and(is_hiragana) {
                        stats.rows_skipped += 1;
                        return;
                    }
                    insert_candidate(&mut okuri_nasi, reading, surface, score, pos_tag);
                }
            }
            PosKind::Prefix => {
                if !options.include_same_kana && is_same_kana(&reading, &surface) {
                    stats.rows_skipped += 1;
                    return;
                }
                let key = if options.affix_markers {
                    format!("{reading}>")
                } else {
                    reading
                };
                insert_candidate(&mut okuri_nasi, key, surface, score, pos_tag);
            }
            PosKind::Suffix => {
                if !options.include_same_kana && is_same_kana(&reading, &surface) {
                    stats.rows_skipped += 1;
                    return;
                }
                let key = if options.affix_markers {
                    format!(">{reading}")
                } else {
                    reading
                };
                insert_candidate(&mut okuri_nasi, key, surface, score, pos_tag);
            }
            PosKind::OkuriNasi => {
                if !options.include_same_kana && is_same_kana(&reading, &surface) {
                    stats.rows_skipped += 1;
                    return;
                }
                insert_candidate(&mut okuri_nasi, reading, surface, score, pos_tag);
            }
        }
    };

    if is_span_dict {
        // span_dict.db: span_candidates + span_readings から直接構築（品詞集約なし）
        let has_readings_table: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='span_readings')",
                [],
                |row| row.get(0),
            )
            .unwrap_or(false);
        let sql = if has_readings_table {
            "SELECT sc.reading, sc.surface, sc.priority, sc.role_flag, COALESCE(sr.unigram_lp, -18.0) \
             FROM span_candidates sc \
             LEFT JOIN span_readings sr ON sr.reading = sc.reading \
             ORDER BY sc.reading, sc.priority DESC"
        } else {
            "SELECT sc.reading, sc.surface, sc.priority, sc.role_flag, -10.0 \
             FROM span_candidates sc \
             ORDER BY sc.reading, sc.priority DESC"
        };
        let mut stmt = conn.prepare(sql)?;
        let mut rows = stmt.query([])?;
        let mut prev_reading = String::new();
        let mut rank: i64 = 0;

        while let Some(row) = rows.next()? {
            stats.rows_read += 1;
            let reading: String = row.get(0)?;
            let surface: String = row.get(1)?;
            let priority: i64 = row.get(2)?;
            let role_flag: u8 = row.get::<_, i64>(3)?.clamp(0, 255) as u8;
            let unigram_lp: f64 = row.get(4)?;

            if reading != prev_reading {
                prev_reading.clone_from(&reading);
                rank = 0;
            } else {
                rank += 1;
            }

            let role = crate::span_dict::RoleFlag::from_u8(role_flag);
            let pos_tag = match role.base() {
                crate::span_dict::BaseRole::Verb | crate::span_dict::BaseRole::VerbRenyou => "動詞-一般",
                crate::span_dict::BaseRole::Adj => "形容詞-一般",
                crate::span_dict::BaseRole::Adv => "副詞",
                crate::span_dict::BaseRole::Noun
                | crate::span_dict::BaseRole::SahenNoun
                | crate::span_dict::BaseRole::FormalNoun
                | crate::span_dict::BaseRole::TempNoun => "名詞-普通名詞-一般",
                crate::span_dict::BaseRole::Place => "名詞-固有名詞-地名-一般",
                crate::span_dict::BaseRole::Country => "名詞-固有名詞-地名-国",
                crate::span_dict::BaseRole::Person => "名詞-固有名詞-人名-一般",
                crate::span_dict::BaseRole::Proper => "名詞-固有名詞-一般",
                crate::span_dict::BaseRole::Numeral => "名詞-数詞",
                crate::span_dict::BaseRole::Prefix => "接頭辞",
                crate::span_dict::BaseRole::Suffix => "接尾辞-名詞的-一般",
                crate::span_dict::BaseRole::Counter => "接尾辞-名詞的-助数詞",
                crate::span_dict::BaseRole::Symbol => "補助記号-一般",
                _ => "助詞-係助詞",
            };
            let cost = (-unigram_lp * 1000.0).round() as i64;
            let prio_gap = (crate::span_dict::MAX_SPAN_PRIORITY as i64 - priority).max(0);
            let score = cost.saturating_add(prio_gap);
            process_entry(pos_tag, reading, surface, cost, score, rank);
        }
    } else {
        // 1. pos_tags を読み込み
        let mut pos_map: HashMap<i64, String> = HashMap::new();
        {
            let mut stmt = conn.prepare("SELECT pos_id, tag FROM pos_tags ORDER BY pos_id")?;
            let rows =
                stmt.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))?;
            for row in rows {
                let (pos_id, tag) = row?;
                pos_map.insert(pos_id, tag);
            }
        }

        // 2. dict_nodes + dict_candidates を走査して okuri_ari / okuri_nasi へ集約
        let sql = "SELECT dn.pos_id, dn.reading, dc.surface, dn.cost, dc.rank \
                   FROM dict_nodes dn \
                   JOIN dict_candidates dc ON dn.reading = dc.reading AND dn.pos_id = dc.pos_id";

        let mut stmt = conn.prepare(sql)?;
        let mut rows = stmt.query([])?;

        while let Some(row) = rows.next()? {
            stats.rows_read += 1;

            let pos_id: i64 = row.get(0)?;
            let reading: String = row.get(1)?;
            let surface: String = row.get(2)?;
            let cost: i64 = row.get(3)?;
            let rank: i64 = row.get(4)?;

            let pos_tag = pos_map.get(&pos_id).map(String::as_str).unwrap_or("");
            let score = cost.saturating_add(rank.saturating_mul(options.rank_penalty));
            process_entry(pos_tag, reading, surface, cost, score, rank);
        }
    }

    if options.generate_num_entries && saw_numeral {
        for (idx, fmt) in ["#1", "#3", "#2", "#8", "#5"].iter().enumerate() {
            insert_candidate(
                &mut okuri_nasi,
                "#".to_string(),
                (*fmt).to_string(),
                idx as i64 * 100,
                "名詞-数詞",
            );
        }
    }

    // 3. 見出し語ごとにフォーマット済み value ("/cand1/cand2/.../") を確定
    let mut ari_formatted: Vec<(&str, String)> = Vec::with_capacity(okuri_ari.len());
    for (key, cands_map) in okuri_ari.iter().rev() {
        if let Some((value, count)) =
            format_skk_value(cands_map, options.max_candidates, options.annotate_pos)
        {
            stats.okuri_ari_entries += 1;
            stats.okuri_ari_candidates += count;
            ari_formatted.push((key.as_str(), value));
        }
    }

    let mut nasi_formatted: Vec<(&str, String)> = Vec::with_capacity(okuri_nasi.len());
    for (key, cands_map) in &okuri_nasi {
        if let Some((value, count)) =
            format_skk_value(cands_map, options.max_candidates, options.annotate_pos)
        {
            stats.okuri_nasi_entries += 1;
            stats.okuri_nasi_candidates += count;
            nasi_formatted.push((key.as_str(), value));
        }
    }

    // 4. テキスト SKK 辞書ファイル書き出し（LF 改行・UTF-8）
    if let Some(ref out_path) = options.out_path {
        write_skk_text_file(out_path, &options.db_path, &ari_formatted, &nasi_formatted)?;
    }

    // 5. SQLite SKK 辞書 DB 書き出し（および任意の .gz / .sha256.txt 生成）
    if let Some(ref out_db_path) = options.out_db_path {
        write_skk_sqlite_db(
            out_db_path,
            &ari_formatted,
            &nasi_formatted,
            &stats,
            options.vacuum,
        )?;

        if options.write_sha256 || options.write_gzip {
            let gz_target = options.write_gzip.then(|| gzip_path_for_db(out_db_path));
            let (hex, gz_bytes) = hash_and_optionally_gzip(out_db_path, gz_target.as_deref())?;
            stats.db_sha256 = Some(hex.clone());
            if options.write_sha256 {
                let sha_target = sha256_path_for_db(out_db_path);
                fs::write(&sha_target, format!("{hex}\n")).with_context(|| {
                    format!(
                        "SHA-256 ファイルを書き込めませんでした: {}",
                        sha_target.display()
                    )
                })?;
                stats.sha256_path = Some(sha_target);
            }
            if let Some(p) = gz_target {
                stats.gz_path = Some(p);
                stats.gz_bytes = gz_bytes;
            }
        }
    }

    Ok(stats)
}

fn db_file_name(path: &Path) -> &str {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("system_dict.db")
}

fn format_skk_value(
    cands_map: &HashMap<String, CandidateScore>,
    max_candidates: Option<usize>,
    annotate_pos: bool,
) -> Option<(String, usize)> {
    if cands_map.is_empty() {
        return None;
    }

    let mut cands: Vec<(&str, &CandidateScore)> = cands_map
        .iter()
        .map(|(surf, sc)| (surf.as_str(), sc))
        .collect();
    cands.sort_unstable_by(|a, b| a.1.score.cmp(&b.1.score).then_with(|| a.0.cmp(b.0)));

    if let Some(limit) = max_candidates {
        cands.truncate(limit);
    }
    if cands.is_empty() {
        return None;
    }

    let mut value = String::from("/");
    for (surf, sc) in &cands {
        let ann = annotate_pos.then_some(sc.pos_tag.as_str());
        let formatted = format_skk_candidate(surf, ann);
        value.push_str(&formatted);
        value.push('/');
    }
    Some((value, cands.len()))
}

fn write_skk_text_file(
    out_path: &Path,
    src_db_path: &Path,
    ari_formatted: &[(&str, String)],
    nasi_formatted: &[(&str, String)],
) -> Result<()> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!("出力ディレクトリを作成できません: {}", parent.display())
        })?;
    }

    let file = File::create(out_path).with_context(|| {
        format!(
            "出力 SKK 辞書ファイルを作成できません: {}",
            out_path.display()
        )
    })?;
    let mut writer = BufWriter::with_capacity(IO_BUF_SIZE, file);

    writeln!(writer, ";; -*- mode: fundamental; coding: utf-8 -*-")?;
    writeln!(
        writer,
        ";; Generated by skk-dict-builder from {}",
        db_file_name(src_db_path)
    )?;

    writeln!(writer, ";; okuri-ari entries.")?;
    for (key, value) in ari_formatted {
        writer.write_all(key.as_bytes())?;
        writer.write_all(b" ")?;
        writer.write_all(value.as_bytes())?;
        writer.write_all(b"\n")?;
    }

    writeln!(writer, ";; okuri-nasi entries.")?;
    for (key, value) in nasi_formatted {
        writer.write_all(key.as_bytes())?;
        writer.write_all(b" ")?;
        writer.write_all(value.as_bytes())?;
        writer.write_all(b"\n")?;
    }

    writer.flush()?;
    Ok(())
}

fn write_skk_sqlite_db(
    out_db_path: &Path,
    ari_formatted: &[(&str, String)],
    nasi_formatted: &[(&str, String)],
    stats: &SkkBuildStats,
    vacuum: bool,
) -> Result<()> {
    if let Some(parent) = out_db_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!("出力ディレクトリを作成できません: {}", parent.display())
        })?;
    }
    if out_db_path.exists() {
        fs::remove_file(out_db_path).with_context(|| {
            format!(
                "既存の出力 DB ファイルを削除できません: {}",
                out_db_path.display()
            )
        })?;
    }

    let mut db = Connection::open(out_db_path).with_context(|| {
        format!(
            "SKK SQLite DB を作成できません: {}",
            out_db_path.display()
        )
    })?;

    db.execute_batch(&format!(
        "PRAGMA page_size = 4096;
         PRAGMA synchronous = OFF;
         PRAGMA journal_mode = MEMORY;
         PRAGMA temp_store = MEMORY;
         PRAGMA cache_size = -65536;
         PRAGMA user_version = {SKK_DB_SCHEMA_VERSION};

         CREATE TABLE meta (
             key   TEXT PRIMARY KEY,
             value TEXT NOT NULL
         ) WITHOUT ROWID;

         CREATE TABLE skk_entries (
             key   TEXT PRIMARY KEY,
             value TEXT NOT NULL
         ) WITHOUT ROWID;"
    ))?;

    {
        let tx = db.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO skk_entries (key, value) VALUES (?1, ?2)",
            )?;
            // 昇順で挿入すると WITHOUT ROWID B-Tree 構築が効率的
            for (key, value) in nasi_formatted {
                stmt.execute(params![key, value])?;
            }
            for (key, value) in ari_formatted.iter().rev() {
                stmt.execute(params![key, value])?;
            }
        }
        {
            let mut meta_stmt = tx.prepare("INSERT INTO meta (key, value) VALUES (?1, ?2)")?;
            let total_entries = stats.okuri_ari_entries + stats.okuri_nasi_entries;
            let entries = [
                ("schema_version", SKK_DB_SCHEMA_VERSION.to_string()),
                ("okuri_ari_entries", stats.okuri_ari_entries.to_string()),
                ("okuri_ari_candidates", stats.okuri_ari_candidates.to_string()),
                ("okuri_nasi_entries", stats.okuri_nasi_entries.to_string()),
                (
                    "okuri_nasi_candidates",
                    stats.okuri_nasi_candidates.to_string(),
                ),
                ("total_entries", total_entries.to_string()),
            ];
            for (k, v) in entries {
                meta_stmt.execute(params![k, v])?;
            }
        }
        tx.commit()?;
    }

    db.execute_batch("ANALYZE;")?;
    if vacuum {
        db.execute_batch("VACUUM;")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn extract_okuri_ari_handles_verbs_and_adjectives() {
        assert_eq!(
            extract_okuri_ari("かく", "書く"),
            Some(("かk".to_string(), "書".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("かい", "書い"),
            Some(("かi".to_string(), "書".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("よん", "読ん"),
            Some(("よn".to_string(), "読".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("いっ", "行っ"),
            Some(("いt".to_string(), "行".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("たべる", "食べる"),
            Some(("たb".to_string(), "食".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("おきる", "起きる"),
            Some(("おk".to_string(), "起".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("みる", "見る"),
            Some(("みr".to_string(), "見".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("うつくしい", "美しい"),
            Some(("うつくs".to_string(), "美".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("あおい", "青い"),
            Some(("あおi".to_string(), "青".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("あおく", "青く"),
            Some(("あおk".to_string(), "青".to_string()))
        );
        assert_eq!(
            extract_okuri_ari("おちつく", "落ちつく"),
            Some(("おt".to_string(), "落".to_string()))
        );
        // 全部ひらがな・送りなし・読み不一致は None
        assert_eq!(extract_okuri_ari("たべる", "たべる"), None);
        assert_eq!(extract_okuri_ari("み", "見"), None);
        assert_eq!(extract_okuri_ari("いっ", "行く"), None);
    }

    #[test]
    fn is_same_kana_detects_hiragana_and_katakana_only_variants() {
        assert!(is_same_kana("かんじ", "かんじ"));
        assert!(is_same_kana("かんじ", "カンジ"));
        assert!(is_same_kana("わーる", "ワール"));
        assert!(!is_same_kana("かんじ", "漢字"));
        assert!(!is_same_kana("かんじ", "感ジ"));
        assert!(!is_same_kana("てぃーしゃつ", "Tシャツ"));
    }

    #[test]
    fn escape_skk_candidate_escapes_special_chars() {
        assert_eq!(escape_skk_candidate("漢字"), "漢字");
        assert_eq!(escape_skk_candidate("A/B"), "(concat \"A\\057B\")");
        assert_eq!(escape_skk_candidate("a;b"), "(concat \"a\\073b\")");
        assert_eq!(escape_skk_candidate("(笑)"), "(concat \"(笑)\")");
        assert_eq!(escape_skk_candidate("x\"y\\z/"), "(concat \"x\\\"y\\\\z\\057\")");
    }

    #[test]
    fn build_skk_dict_generates_sorted_sections() -> Result<()> {
        let dir = tempdir()?;
        let db_path = dir.path().join("test.db");
        let out_path = dir.path().join("SKK-JISYO.utf8");

        let conn = Connection::open(&db_path)?;
        conn.execute_batch(
            "CREATE TABLE pos_tags (pos_id INTEGER PRIMARY KEY, tag TEXT NOT NULL);
             CREATE TABLE dict_nodes (reading TEXT NOT NULL, pos_id INTEGER NOT NULL, cost INTEGER NOT NULL, PRIMARY KEY (reading, pos_id));
             CREATE TABLE dict_candidates (reading TEXT NOT NULL, pos_id INTEGER NOT NULL, rank INTEGER NOT NULL, surface TEXT NOT NULL, priority INTEGER NOT NULL, base_form TEXT NOT NULL DEFAULT '', PRIMARY KEY (reading, pos_id, rank));

             INSERT INTO pos_tags VALUES
               (0, 'BOS/EOS'),
               (1, '名詞-普通名詞-一般'),
               (2, '動詞-一般-五段-終止形'),
               (3, '動詞-一般-五段-連用形音便'),
               (4, '形容詞-終止形'),
               (5, '接頭辞'),
               (6, '接尾辞-名詞的-一般'),
               (7, '助詞-格助詞-ガ');

             INSERT INTO dict_nodes VALUES
               ('かんじ', 1, 2000),
               ('あめ', 1, 3000),
               ('かく', 2, 2500),
               ('かい', 3, 2800),
               ('うつくしい', 4, 2200),
               ('だい', 5, 4000),
               ('しゃ', 6, 4500),
               ('が', 7, 100);

             INSERT INTO dict_candidates VALUES
               ('かんじ', 1, 0, '漢字', 999, ''),
               ('かんじ', 1, 1, '感じ', 998, ''),
               ('かんじ', 1, 2, 'かんじ', 997, ''),
               ('かんじ', 1, 3, 'カンジ', 996, ''),
               ('あめ', 1, 0, '雨', 999, ''),
               ('あめ', 1, 1, '飴', 998, ''),
               ('あめ', 1, 2, 'アメ', 997, ''),
               ('かく', 2, 0, '書く', 999, ''),
               ('かく', 2, 1, '欠く', 998, ''),
               ('かく', 2, 2, 'かく', 997, ''),
               ('かい', 3, 0, '書い', 999, '書く'),
               ('うつくしい', 4, 0, '美しい', 999, ''),
               ('だい', 5, 0, '大', 999, ''),
               ('しゃ', 6, 0, '社', 999, ''),
               ('が', 7, 0, 'が', 999, '');",
        )?;
        drop(conn);

        let options = SkkBuildOptions {
            db_path,
            out_path: Some(out_path.clone()),
            out_db_path: None,
            ..Default::default()
        };
        let stats = build_skk_dict(&options)?;
        assert_eq!(stats.okuri_ari_entries, 3);
        assert_eq!(stats.okuri_nasi_entries, 4);

        let text = fs::read_to_string(&out_path)?;
        let lines: Vec<&str> = text.lines().collect();

        let ari_idx = lines
            .iter()
            .position(|&l| l == ";; okuri-ari entries.")
            .expect("okuri-ari header");
        let nasi_idx = lines
            .iter()
            .position(|&l| l == ";; okuri-nasi entries.")
            .expect("okuri-nasi header");

        let ari_lines = &lines[ari_idx + 1..nasi_idx];
        // 降順: かk > かi > うつくs
        assert_eq!(ari_lines, &["かk /書/欠/", "かi /書/", "うつくs /美/"]);

        let nasi_lines = &lines[nasi_idx + 1..];
        // 昇順: >しゃ < あめ < かんじ < だい>
        assert_eq!(
            nasi_lines,
            &[">しゃ /社/", "あめ /雨/飴/", "かんじ /漢字/感じ/", "だい> /大/"]
        );

        Ok(())
    }

    #[test]
    fn build_skk_dict_generates_numeric_hash_entries() -> Result<()> {
        let dir = tempdir()?;
        let db_path = dir.path().join("num_test.db");
        let out_path = dir.path().join("SKK-JISYO.num.utf8");

        let conn = Connection::open(&db_path)?;
        conn.execute_batch(
            "CREATE TABLE pos_tags (pos_id INTEGER PRIMARY KEY, tag TEXT NOT NULL);
             CREATE TABLE dict_nodes (reading TEXT NOT NULL, pos_id INTEGER NOT NULL, cost INTEGER NOT NULL, PRIMARY KEY (reading, pos_id));
             CREATE TABLE dict_candidates (reading TEXT NOT NULL, pos_id INTEGER NOT NULL, rank INTEGER NOT NULL, surface TEXT NOT NULL, priority INTEGER NOT NULL, base_form TEXT NOT NULL DEFAULT '', PRIMARY KEY (reading, pos_id, rank));

             INSERT INTO pos_tags VALUES
               (1, '名詞-数詞'),
               (2, '接尾辞-名詞的-助数詞'),
               (3, '名詞-普通名詞-助数詞可能'),
               (4, '接頭辞-第');

             INSERT INTO dict_nodes VALUES
               ('まん', 1, 2000),
               ('いち', 1, 1500),
               ('こ', 2, 3000),
               ('いんち', 3, 5000),
               ('えふぴーえす', 3, 6000),
               ('だい', 4, 100);

             INSERT INTO dict_candidates VALUES
               ('まん', 1, 0, '万', 999, ''),
               ('いち', 1, 0, '1', 999, ''),
               ('いち', 1, 1, '一', 998, ''),
               ('こ', 2, 0, '個', 999, ''),
               ('いんち', 3, 0, 'インチ', 999, ''),
               ('えふぴーえす', 3, 0, 'fps', 999, ''),
               ('だい', 4, 0, '第', 999, '');",
        )?;
        drop(conn);

        let out_db_path = dir.path().join("skk.db");
        let options = SkkBuildOptions {
            db_path,
            out_path: Some(out_path.clone()),
            out_db_path: Some(out_db_path.clone()),
            ..Default::default()
        };
        let stats = build_skk_dict(&options)?;

        let text = fs::read_to_string(&out_path)?;
        assert!(text.contains("# /#1/#3/#2/#8/#5/\n"));
        assert!(text.contains("#いんち /#0インチ/#1インチ/\n"));
        assert!(text.contains("#えふぴーえす /#0fps/\n"));
        assert!(text.contains("#こ /#0個/#3個/#1個/\n"));
        assert!(text.contains("#まん /#0万/#3万/#1万/\n"));
        assert!(text.contains("だい# /第#0/第#3/第#1/\n"));
        // 0-9 の数字そのものには #いち は作られない
        assert!(!text.contains("#いち "));

        // SQLite DB と .gz / .sha256.txt の生成を確認
        assert!(stats.db_sha256.as_ref().is_some_and(|h| h.len() == 64));
        assert!(stats.sha256_path.as_ref().is_some_and(|p| p.exists()));
        assert!(stats.gz_path.as_ref().is_some_and(|p| p.exists()));
        assert!(stats.gz_bytes.is_some_and(|n| n > 0));

        // SQLite DB も同じ key -> value ("/cand1/cand2/") で引けることを確認
        let db = Connection::open(&out_db_path)?;
        let query = |k: &str| -> Result<String> {
            Ok(db.query_row(
                "SELECT value FROM skk_entries WHERE key = ?1",
                params![k],
                |r| r.get(0),
            )?)
        };
        assert_eq!(query("#")?, "/#1/#3/#2/#8/#5/");
        assert_eq!(query("#こ")?, "/#0個/#3個/#1個/");
        assert_eq!(query("だい#")?, "/第#0/第#3/第#1/");

        Ok(())
    }

    #[test]
    fn build_skk_dict_supports_span_dict_db() -> Result<()> {
        use crate::span_dict::{BaseRole, RoleFlag, SpanCandidateRow, write_span_dict_db};

        let dir = tempdir()?;
        let db_path = dir.path().join("span_dict.db");
        let out_path = dir.path().join("SKK-JISYO.span.utf8");

        let mut map: HashMap<String, (f64, Vec<SpanCandidateRow>)> = HashMap::new();
        map.insert(
            "かんじ".to_string(),
            (
                -6.0,
                vec![
                    SpanCandidateRow {
                        surface: "漢字".to_string(),
                        priority: 10_000,
                        role_flag: RoleFlag::from_base(BaseRole::Noun),
                        role_mask: BaseRole::Noun.bit(),
                        base_form: String::new(),
                    },
                    SpanCandidateRow {
                        surface: "感じ".to_string(),
                        priority: 9_800,
                        role_flag: RoleFlag::from_base(BaseRole::Noun),
                        role_mask: BaseRole::Noun.bit(),
                        base_form: String::new(),
                    },
                ],
            ),
        );
        map.insert(
            "たべる".to_string(),
            (
                -6.5,
                vec![SpanCandidateRow {
                    surface: "食べる".to_string(),
                    priority: 10_000,
                    role_flag: RoleFlag::from_base(BaseRole::Verb),
                    role_mask: BaseRole::Verb.bit(),
                    base_form: "食べる".to_string(),
                }],
            ),
        );
        map.insert(
            "だい".to_string(),
            (
                -5.0,
                vec![SpanCandidateRow {
                    surface: "第".to_string(),
                    priority: 10_000,
                    role_flag: RoleFlag::from_base(BaseRole::Prefix),
                    role_mask: BaseRole::Prefix.bit(),
                    base_form: String::new(),
                }],
            ),
        );
        map.insert(
            "こ".to_string(),
            (
                -5.5,
                vec![SpanCandidateRow {
                    surface: "個".to_string(),
                    priority: 10_000,
                    role_flag: RoleFlag::from_base(BaseRole::Counter),
                    role_mask: BaseRole::Counter.bit(),
                    base_form: String::new(),
                }],
            ),
        );

        write_span_dict_db(&db_path, &map)?;

        let options = SkkBuildOptions {
            db_path,
            out_path: Some(out_path.clone()),
            out_db_path: None,
            ..Default::default()
        };
        let stats = build_skk_dict(&options)?;
        assert_eq!(stats.okuri_ari_entries, 1);
        assert!(stats.okuri_nasi_entries >= 4);

        let text = fs::read_to_string(&out_path)?;
        assert!(text.contains("たb /食/\n"));
        assert!(text.contains("かんじ /漢字/感じ/\n"));
        assert!(text.contains("だい> /第/\n"));
        assert!(text.contains("だい# /第#0/第#3/第#1/\n"));
        assert!(text.contains("#こ /#0個/#3個/#1個/\n"));

        Ok(())
    }
}
