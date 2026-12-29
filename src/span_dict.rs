//! Stage (2) 表記ゆれグループ辞書（`span_dict.db`）
//! および 3 段階変換エンジン（スパン展開 ＋ PPMI リランキング方式）のコアモジュール。
//!
//! ## スキーマ概要（`SPAN_SCHEMA_VERSION = 5`）
//! - `meta`: メタ情報（`max_reading_chars`, `num_readings`, `num_candidates`, `num_roles` 等）
//! - `span_readings`: `PRIMARY KEY (reading) WITHOUT ROWID`（読みユニグラム対数確率）
//! - `span_candidates`: `PRIMARY KEY (reading, rank) WITHOUT ROWID`
//!   - 327 品詞 ID・`pos_tags`・`conn_costs`・`dict_nodes` はすべて廃止
//!   - `role_flag`（1 バイト）: 下位 6 bit = `BaseRole`（最大 64 クラス、現在 25 クラス使用）
//!     ＋ bit 6 = `ATTR_PREFER_KANA` ＋ bit 7 = `ATTR_USER_LEARNED`
//!   - `role_mask`（64-bit 整数）: 当該表記が取り得る全 `BaseRole` のビットマスク

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::types::Value;
use rusqlite::{Connection, OpenFlags, params, params_from_iter};

use crate::kana_seg::KanaSegmenter;
use crate::models::{ConversionResult, ConversionSegment};
use crate::ppmi::{
    CLASS_COUNTRY, CLASS_NUMERAL, CLASS_PERSON, CLASS_PLACE, CLASS_PROPER, CoocPosClass,
    classify_sudachi_pos, is_sudachi_case_particle, is_sudachi_sahen_noun_pos,
};
use crate::sqlite_dict::{DecoderStyleRules, PpmiReranker};

pub const SPAN_SCHEMA_VERSION: u32 = 5;
pub const MAX_SPAN_PRIORITY: u64 = 10_000;
pub const NUM_ACTIVE_ROLES: usize = 27;
pub const MAX_ROLES_6BIT: usize = 64;
const SQLITE_IN_CHUNK_SIZE: usize = 500;
const MAX_LOOKUP_SPAN_CHARS: usize = 16;

/// `RoleFlag` の下位 6 bit（`0x3F`）に格納する基本ロール（最大 64 枠・現在 27 クラス定義）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BaseRole {
    /// 終助詞・準体助詞等（`ね`, `よ`, `の`）
    OtherParticle = 0,
    /// 主要格助詞（`を`, `が`, `に`, `で`, `へ`, `と`, `から`）
    CaseParticle = 1,
    /// 係助詞・副助詞（`は`, `も`, `だけ`, `さえ`, `こそ`）
    TopicParticle = 2,
    /// 接続助詞（`て`, `ば`, `けど`, `ので`, `ながら`, 接続助詞`が`）
    ConjParticle = 3,
    /// 助動詞・補助用言（`た`, `だ`, `ない`, `ます`, `です`, `いる`, `ある`）
    Aux = 4,
    /// 一般普通名詞（`卵`, `版画`, `土蔵`）
    Noun = 5,
    /// サ変可能名詞（`依頼`, `専攻`, `盗難`, `選択`）
    SahenNoun = 6,
    /// 形式・非自立名詞（`こと`, `もの`, `ため`, `よう`, `ところ`）
    FormalNoun = 7,
    /// 副詞可能・時間名詞（`今日`, `当時`, `現在`, `すべて`）
    TempNoun = 8,
    /// 代名詞（`これ`, `それ`, `彼`, `私`, `どれ`）
    Pronoun = 9,
    /// 自立動詞（連用形以外: 終止・連体・未然等）
    Verb = 10,
    /// 自立動詞・連用形（`描き`, `残し`, `行い`）
    VerbRenyou = 11,
    /// 形容詞・形状詞（`痛い`, `固い`, `重要`, `高い`）
    Adj = 12,
    /// 副詞（`例えば`, `もっとも`, `そのまま`）
    Adv = 13,
    /// 連体詞（`この`, `その`, `ある`, `大きな`, `あらゆる`）
    Adnominal = 14,
    /// 接続詞（`しかし`, `あるいは`, `また`, `および`）
    Conjunction = 15,
    /// 接頭辞（`多`, `不`, `再`, `最`, `非`, `お`, `ご`）
    Prefix = 16,
    /// 接尾辞（助数詞以外: `上`, `的`, `さん`, `化`）
    Suffix = 17,
    /// 助数詞・単位（`点`, `円`, `年`, `人`, `回`, `個`）
    Counter = 18,
    /// 数詞（`<数詞>`）
    Numeral = 19,
    /// 固有名詞-地名（`<地名>`）
    Place = 20,
    /// 固有名詞-国名（`<国名>`）
    Country = 21,
    /// 固有名詞-人名（`<人名>`）
    Person = 22,
    /// その他固有名詞（`<固有>`）
    Proper = 23,
    /// 句読点・括弧・補助記号（`、`, `。`, `「`）
    Symbol = 24,
    /// 補助動詞・非自立用言（`いる`, `いく`, `くる`, `みる`, `おく`, `しまう`）
    AuxVerb = 25,
    /// 感動詞（`こんにちは`, `はい`, `えっ`, `ありがとう`）
    Interjection = 26,
    /// 格助詞「が」
    CaseParticleGa = 27,
    /// 格助詞「を」
    CaseParticleWo = 28,
    /// 格助詞「に」
    CaseParticleNi = 29,
    /// 打ち消し助動詞（`ない`, `ぬ`, `ん`, `なく`, `なかっ`）
    AuxNeg = 30,
    /// 過去・完了助動詞（`た`, `だ`）
    AuxPast = 31,
}

impl BaseRole {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v & 0x3F {
            1 => Self::CaseParticle,
            2 => Self::TopicParticle,
            3 => Self::ConjParticle,
            4 => Self::Aux,
            5 => Self::Noun,
            6 => Self::SahenNoun,
            7 => Self::FormalNoun,
            8 => Self::TempNoun,
            9 => Self::Pronoun,
            10 => Self::Verb,
            11 => Self::VerbRenyou,
            12 => Self::Adj,
            13 => Self::Adv,
            14 => Self::Adnominal,
            15 => Self::Conjunction,
            16 => Self::Prefix,
            17 => Self::Suffix,
            18 => Self::Counter,
            19 => Self::Numeral,
            20 => Self::Place,
            21 => Self::Country,
            22 => Self::Person,
            23 => Self::Proper,
            24 => Self::Symbol,
            25 => Self::AuxVerb,
            26 => Self::Interjection,
            27 => Self::CaseParticleGa,
            28 => Self::CaseParticleWo,
            29 => Self::CaseParticleNi,
            30 => Self::AuxNeg,
            31 => Self::AuxPast,
            _ => Self::OtherParticle,
        }
    }

    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << (self as u8)
    }

    #[inline]
    pub const fn can_pred(self) -> bool {
        matches!(
            self,
            Self::SahenNoun | Self::Verb | Self::VerbRenyou | Self::Adj
        )
    }

    #[inline]
    pub const fn is_surface_content(self) -> bool {
        matches!(
            self,
            Self::Noun
                | Self::SahenNoun
                | Self::FormalNoun
                | Self::TempNoun
                | Self::Verb
                | Self::VerbRenyou
                | Self::Adj
                | Self::Adv
                | Self::Prefix
                | Self::Suffix
                | Self::Counter
        )
    }

    /// 助詞系ロール（格助詞・係助詞・接続助詞・その他助詞）かどうか。
    #[inline]
    pub const fn is_particle(self) -> bool {
        matches!(
            self,
            Self::OtherParticle | Self::CaseParticle | Self::TopicParticle | Self::ConjParticle
        )
    }

    /// バイグラム・トライグラムで機能語トークンとして接続するロールかどうか。
    #[inline]
    pub const fn is_bigram_particle(self) -> bool {
        matches!(
            self,
            Self::CaseParticle
                | Self::TopicParticle
                | Self::OtherParticle
                | Self::ConjParticle
                | Self::Pronoun
                | Self::Adnominal
                | Self::Conjunction
                | Self::Aux
                | Self::AuxVerb
        )
    }

    /// 固有名詞ロール（地名・国名・人名・その他固有名詞）かどうか。
    #[inline]
    pub const fn is_proper_noun(self) -> bool {
        matches!(self, Self::Place | Self::Country | Self::Person | Self::Proper)
    }

    /// 普通名詞系ロール（一般・サ変・形式・副詞可能）かどうか。
    #[inline]
    pub const fn is_common_noun(self) -> bool {
        matches!(
            self,
            Self::Noun | Self::SahenNoun | Self::FormalNoun | Self::TempNoun
        )
    }

    /// 格フレーム探索を打ち切る文節境界（記号・接続詞）かどうか。
    #[inline]
    pub const fn is_clause_boundary(self) -> bool {
        matches!(self, Self::Symbol | Self::Conjunction)
    }

    /// サ変名詞を除いた純粋な用言（動詞・形容詞・形状詞）かどうか。
    #[inline]
    pub const fn is_strict_predicate(self) -> bool {
        matches!(self, Self::Verb | Self::VerbRenyou | Self::Adj)
    }

    /// 動詞または助動詞・補助用言かどうか（文脈依存の表記切替用）。
    #[inline]
    pub const fn is_verb_or_aux(self) -> bool {
        matches!(self, Self::Verb | Self::VerbRenyou | Self::Aux | Self::AuxVerb)
    }

    /// 共起・PPMI リランキング上の品詞クラスを返す。
    #[inline]
    pub const fn cooc_class(self) -> CoocPosClass {
        match self {
            Self::Place => CoocPosClass::Class(CLASS_PLACE),
            Self::Country => CoocPosClass::Class(CLASS_COUNTRY),
            Self::Person => CoocPosClass::Class(CLASS_PERSON),
            Self::Proper => CoocPosClass::Class(CLASS_PROPER),
            Self::Numeral => CoocPosClass::Class(CLASS_NUMERAL),
            _ if self.is_surface_content() => CoocPosClass::Surface,
            _ => CoocPosClass::Exclude,
        }
    }

    /// 固有名詞・数詞のクラス代表トークンを返す（該当しない場合は `None`）。
    #[inline]
    pub const fn class_token(self) -> Option<&'static str> {
        match self.cooc_class() {
            CoocPosClass::Class(cls) => Some(cls),
            _ => None,
        }
    }
}

/// 1 バイト役割フラグ: 下位 6 bit = [`BaseRole`]（0..=63）、bit 6 = `PREFER_KANA`、bit 7 = `USER_LEARNED`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RoleFlag(pub u8);

impl RoleFlag {
    /// ひらがな優先（機能語・形式名詞・補助動詞）
    pub const ATTR_PREFER_KANA: u8 = 1 << 6; // 0x40
    /// ユーザー辞書・確定履歴由来（ランタイム用、静的 DB では常に 0）
    pub const ATTR_USER_LEARNED: u8 = 1 << 7; // 0x80

    #[inline]
    pub const fn new(base: BaseRole, attrs: u8) -> Self {
        Self((base as u8) | (attrs & 0xC0))
    }

    #[inline]
    pub const fn from_base(base: BaseRole) -> Self {
        Self(base as u8)
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        Self(v)
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    #[inline]
    pub fn base(self) -> BaseRole {
        BaseRole::from_u8(self.0)
    }

    #[inline]
    pub fn can_pred(self) -> bool {
        self.base().can_pred()
    }

    #[inline]
    pub fn is_counter(self) -> bool {
        self.base() == BaseRole::Counter
    }

    #[inline]
    pub const fn prefer_kana(self) -> bool {
        (self.0 & Self::ATTR_PREFER_KANA) != 0
    }

    #[inline]
    pub const fn is_user_learned(self) -> bool {
        (self.0 & Self::ATTR_USER_LEARNED) != 0
    }

    /// Sudachi の 6 階層品詞スライスと表層形から直接 1 バイト `RoleFlag`（6bit + 2bit）を判定する。
    pub fn from_sudachi_pos(pos: &[String], surface: &str) -> Self {
        let p0 = pos.first().map(String::as_str).unwrap_or("");
        let p1 = pos.get(1).map(String::as_str).unwrap_or("");
        let p2 = pos.get(2).map(String::as_str).unwrap_or("");
        let p5 = pos.get(5).map(String::as_str).unwrap_or("");

        if p0 == "補助記号" || p0 == "記号" {
            return Self::from_base(BaseRole::Symbol);
        }
        // 表層がひらがな（および長音符）のみの場合にのみ ATTR_PREFER_KANA を付与する
        // （漢字表記「過ぎる」「行き」「無い」「事」等への誤付与を防ぎ、Stage (3) 保護の相殺を解消）
        let prefer_kana_attr = if !surface.is_empty()
            && surface
                .chars()
                .all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
        {
            Self::ATTR_PREFER_KANA
        } else {
            0
        };
        if is_sudachi_case_particle(pos, surface) {
            return Self::new(BaseRole::CaseParticle, prefer_kana_attr);
        }

        // 固有名詞・数詞クラス
        match classify_sudachi_pos(pos) {
            CoocPosClass::Class(CLASS_PLACE) => return Self::from_base(BaseRole::Place),
            CoocPosClass::Class(CLASS_COUNTRY) => return Self::from_base(BaseRole::Country),
            CoocPosClass::Class(CLASS_PERSON) => return Self::from_base(BaseRole::Person),
            CoocPosClass::Class(CLASS_PROPER) => return Self::from_base(BaseRole::Proper),
            CoocPosClass::Class(CLASS_NUMERAL) => return Self::from_base(BaseRole::Numeral),
            _ => {}
        }

        match p0 {
            "助詞" => match p1 {
                "格助詞" => match surface {
                    "が" => Self::new(BaseRole::CaseParticleGa, prefer_kana_attr),
                    "を" => Self::new(BaseRole::CaseParticleWo, prefer_kana_attr),
                    "に" => Self::new(BaseRole::CaseParticleNi, prefer_kana_attr),
                    _ => Self::new(BaseRole::CaseParticle, prefer_kana_attr),
                },
                "係助詞" | "副助詞" => Self::new(BaseRole::TopicParticle, prefer_kana_attr),
                "接続助詞" => Self::new(BaseRole::ConjParticle, prefer_kana_attr),
                _ => Self::new(BaseRole::OtherParticle, prefer_kana_attr),
            },
            "助動詞" => match surface {
                "ない" | "ぬ" | "ん" | "なく" | "なかっ" | "ナイ" | "ヌ" => {
                    Self::new(BaseRole::AuxNeg, prefer_kana_attr)
                }
                "た" | "だ" | "タ" | "ダ" => Self::new(BaseRole::AuxPast, prefer_kana_attr),
                _ => Self::new(BaseRole::Aux, prefer_kana_attr),
            },
            "接頭辞" => Self::from_base(BaseRole::Prefix),
            "接尾辞" => {
                if p2 == "助数詞"
                    || p2 == "助数詞可能"
                    || p1 == "助数詞"
                    || matches!(
                        surface,
                        "冊" | "人" | "位" | "発" | "級" | "話" | "軒" | "品" | "番" | "号"
                            | "章" | "巻" | "条" | "期" | "段" | "種" | "戦" | "色" | "校" | "型"
                            | "選"
                    )
                {
                    Self::from_base(BaseRole::Counter)
                } else {
                    Self::from_base(BaseRole::Suffix)
                }
            }
            "代名詞" => Self::from_base(BaseRole::Pronoun),
            "接続詞" => Self::from_base(BaseRole::Conjunction),
            "連体詞" => Self::from_base(BaseRole::Adnominal),
            "副詞" => Self::from_base(BaseRole::Adv),
            "名詞" => {
                if is_sudachi_sahen_noun_pos(pos) {
                    Self::from_base(BaseRole::SahenNoun)
                } else if p2 == "助数詞可能" {
                    Self::from_base(BaseRole::Counter)
                } else if p1 == "非自立可能"
                    || p2 == "形式名詞"
                    || matches!(surface, "こと" | "もの" | "ため" | "よう" | "ところ")
                {
                    Self::new(BaseRole::FormalNoun, prefer_kana_attr)
                } else if p2 == "副詞可能" {
                    Self::from_base(BaseRole::TempNoun)
                } else {
                    Self::from_base(BaseRole::Noun)
                }
            }
            "動詞" => {
                if p1 == "非自立可能" {
                    Self::new(BaseRole::AuxVerb, prefer_kana_attr)
                } else if p5.starts_with("連用形") {
                    Self::from_base(BaseRole::VerbRenyou)
                } else {
                    Self::from_base(BaseRole::Verb)
                }
            }
            "形容詞" | "形状詞" => {
                if p1 == "非自立可能" {
                    Self::new(BaseRole::AuxVerb, prefer_kana_attr)
                } else {
                    Self::from_base(BaseRole::Adj)
                }
            }
            "感動詞" => Self::new(BaseRole::Interjection, prefer_kana_attr),
            _ => Self::new(BaseRole::OtherParticle, prefer_kana_attr),
        }
    }

    /// 格フレーム共起の対象格助詞かどうかを `RoleFlag` と表層形から判定する。
    #[inline]
    pub fn is_case_particle(self, surface: &str) -> bool {
        self.base() == BaseRole::CaseParticle && crate::ppmi::is_case_particle_surface(surface)
    }
}

/// 1 つの表記候補の構築用エントリ。
#[derive(Debug, Clone)]
pub struct SpanCandidateRow {
    pub surface: String,
    pub priority: u64,
    pub role_flag: RoleFlag,
    /// この表記が取り得る全 `BaseRole`（0..=63）の 64-bit ビットマスク
    pub role_mask: u64,
    pub base_form: String,
}

/// `counts`（同一読み内の表記出現回数リスト）から読み全体ベースの単調減少 `priority` を算出する。
pub fn compute_reading_priorities(counts: &[u64], log_scale: f64) -> Vec<u64> {
    if counts.is_empty() {
        return Vec::new();
    }
    let top_c = counts[0] as f64;
    let mut out = Vec::with_capacity(counts.len());
    let mut prev_pri: Option<u64> = None;
    for &c in counts {
        let raw = if top_c <= 0.0 {
            MAX_SPAN_PRIORITY
        } else {
            let gap = (log_scale * ((top_c + 0.5) / ((c as f64) + 0.5)).ln()).round();
            let gap_u64 = gap.max(0.0) as u64;
            MAX_SPAN_PRIORITY.saturating_sub(gap_u64)
        };
        let pri = match prev_pri {
            Some(p) if raw >= p => p.saturating_sub(1),
            _ => raw,
        };
        prev_pri = Some(pri);
        out.push(pri);
    }
    out
}

/// `reading -> (unigram_lp, Vec<SpanCandidateRow>)` から全 32 クラス BaseRole 対応の `span_dict.db` を生成する。
pub fn write_span_dict_db(
    out_path: &Path,
    readings: &HashMap<String, (f64, Vec<SpanCandidateRow>)>,
) -> Result<(usize, usize, usize)> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    if out_path.exists() {
        fs::remove_file(out_path)?;
    }

    let mut db = Connection::open(out_path)
        .with_context(|| format!("span_dict.db を作成できませんでした: {}", out_path.display()))?;

    db.execute_batch(&format!(
        "PRAGMA page_size = 4096;
         PRAGMA synchronous = OFF;
         PRAGMA journal_mode = MEMORY;
         PRAGMA temp_store = MEMORY;
         PRAGMA cache_size = -131072;
         PRAGMA user_version = {SPAN_SCHEMA_VERSION};

         CREATE TABLE meta (
             key   TEXT PRIMARY KEY,
             value TEXT NOT NULL
         ) WITHOUT ROWID;

         CREATE TABLE span_readings (
             reading    TEXT PRIMARY KEY,
             unigram_lp REAL NOT NULL
         ) WITHOUT ROWID;

         CREATE TABLE span_candidates (
             reading   TEXT    NOT NULL,
             rank      INTEGER NOT NULL,
             surface   TEXT    NOT NULL,
             priority  INTEGER NOT NULL,
             role_flag INTEGER NOT NULL,
             role_mask INTEGER NOT NULL DEFAULT 0,
             base_form TEXT    NOT NULL DEFAULT '',
             PRIMARY KEY (reading, rank)
         ) WITHOUT ROWID;"
    ))?;

    let mut sorted_readings: Vec<&String> = readings.keys().collect();
    sorted_readings.sort();

    let mut max_reading_chars = 0usize;
    let mut num_candidates = 0usize;

    {
        let tx = db.transaction()?;
        {
            let mut r_stmt =
                tx.prepare("INSERT INTO span_readings (reading, unigram_lp) VALUES (?1, ?2)")?;
            let mut stmt = tx.prepare(
                "INSERT INTO span_candidates (reading, rank, surface, priority, role_flag, role_mask, base_form)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for reading in &sorted_readings {
                let (unigram_lp, cands) = &readings[*reading];
                if cands.is_empty() {
                    continue;
                }
                max_reading_chars = max_reading_chars.max(reading.chars().count());
                r_stmt.execute(params![reading.as_str(), *unigram_lp])?;
                for (rank, cand) in cands.iter().enumerate() {
                    let mask = if cand.role_mask != 0 {
                        cand.role_mask
                    } else {
                        cand.role_flag.base().bit()
                    };
                    stmt.execute(params![
                        reading.as_str(),
                        rank as i64,
                        cand.surface.as_str(),
                        cand.priority as i64,
                        cand.role_flag.as_u8() as i64,
                        mask as i64,
                        cand.base_form.as_str(),
                    ])?;
                    num_candidates += 1;
                }
            }
        }
        {
            let mut meta_stmt = tx.prepare("INSERT INTO meta (key, value) VALUES (?1, ?2)")?;
            meta_stmt.execute(params!["schema_version", SPAN_SCHEMA_VERSION.to_string()])?;
            meta_stmt.execute(params!["num_roles", NUM_ACTIVE_ROLES.to_string()])?;
            meta_stmt.execute(params!["max_reading_chars", max_reading_chars.to_string()])?;
            meta_stmt.execute(params!["num_readings", sorted_readings.len().to_string()])?;
            meta_stmt.execute(params!["num_candidates", num_candidates.to_string()])?;
        }
        tx.commit()?;
    }

    db.execute_batch("ANALYZE;")?;
    Ok((sorted_readings.len(), num_candidates, max_reading_chars))
}

/// 3 段階変換エンジン（Char-BiLSTM かな分割 ＋ スパン展開 ＋ PPMI リランキング）。
pub struct SpanExpandEngine {
    db: Connection,
    pub max_reading_chars: usize,
    pub num_readings: usize,
    pub num_candidates: usize,
    pub style_rules: DecoderStyleRules,
    pub bilstm_weight: f64,
    pub unigram_weight: f64,
    pub span_penalty: f64,
    pub cost_scale: f64,
    pub role_weight: f64,
    ppmi_reranker: Option<PpmiReranker>,
}

impl SpanExpandEngine {
    pub fn open(path: &Path) -> Result<Self> {
        let db = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("span_dict.db を開けませんでした: {}", path.display()))?;

        let mut meta: HashMap<String, String> = HashMap::new();
        {
            let mut stmt = db.prepare("SELECT key, value FROM meta")?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            for r in rows {
                let (k, v) = r?;
                meta.insert(k, v);
            }
        }

        let max_reading_chars = meta
            .get("max_reading_chars")
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let num_readings = meta
            .get("num_readings")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let num_candidates = meta
            .get("num_candidates")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);

        Ok(Self {
            db,
            max_reading_chars,
            num_readings,
            num_candidates,
            style_rules: DecoderStyleRules::load_or_default(None),
            bilstm_weight: 1.0,
            unigram_weight: 0.65,
            span_penalty: -1.2,
            cost_scale: 1000.0,
            role_weight: 150.0,
            ppmi_reranker: None,
        })
    }

    pub fn with_stage1_weights(
        mut self,
        bilstm_weight: f64,
        unigram_weight: f64,
        span_penalty: f64,
        cost_scale: f64,
    ) -> Self {
        self.bilstm_weight = bilstm_weight;
        self.unigram_weight = unigram_weight;
        self.span_penalty = span_penalty;
        self.cost_scale = cost_scale;
        self
    }

    pub fn with_role_weight(mut self, role_weight: f64) -> Self {
        self.role_weight = role_weight;
        self
    }

    pub fn attach_ppmi_reranker(&mut self, reranker: PpmiReranker) {
        self.ppmi_reranker = Some(reranker);
    }

    pub fn ppmi_reranker_mut(&mut self) -> Option<&mut PpmiReranker> {
        self.ppmi_reranker.as_mut()
    }

    pub fn extract_left_context(&self, text_before_cursor: &str, max_tokens: usize) -> Vec<String> {
        if let Some(ref r) = self.ppmi_reranker {
            r.extract_left_context(text_before_cursor, max_tokens)
        } else {
            Vec::new()
        }
    }

    /// Stage (1) 1D-CNN かな分割 → Stage (2) 表記ゆれグループ展開 → Stage (3) PPMI リランキング。
    pub fn decode(
        &self,
        seg: &KanaSegmenter,
        input: &str,
        n_best: usize,
        left_context: &[String],
    ) -> Result<Vec<ConversionResult>> {
        if n_best == 0 {
            return Ok(Vec::new());
        }
        let char_offsets: Vec<usize> = input
            .char_indices()
            .map(|(b, _)| b)
            .chain(std::iter::once(input.len()))
            .collect();
        let n_chars = char_offsets.len().saturating_sub(1);
        if n_chars == 0 {
            return Ok(vec![ConversionResult {
                segments: Vec::new(),
                eos_conn_cost: 0,
                total_cost: 0,
            }]);
        }

        let max_len = self.max_reading_chars.clamp(1, MAX_LOOKUP_SPAN_CHARS);
        let mut unique_subs: HashSet<&str> = HashSet::new();
        for start in 0..n_chars {
            let max_end = (start + max_len).min(n_chars);
            for end in (start + 1)..=max_end {
                unique_subs.insert(&input[char_offsets[start]..char_offsets[end]]);
            }
        }
        let subs_vec: Vec<&str> = unique_subs.into_iter().collect();

        // 辞書に存在する読みと読みユニグラム対数確率を取得
        let mut reading_unigram: HashMap<String, f64> = HashMap::new();
        for chunk in subs_vec.chunks(SQLITE_IN_CHUNK_SIZE) {
            let placeholders = std::iter::repeat_n("?", chunk.len())
                .collect::<Vec<_>>()
                .join(",");
            let sql = format!(
                "SELECT reading, unigram_lp FROM span_readings WHERE reading IN ({placeholders})"
            );
            let mut stmt = self.db.prepare(&sql)?;
            let params: Vec<Value> = chunk.iter().map(|s| Value::Text((*s).to_string())).collect();
            let rows = stmt.query_map(params_from_iter(params), |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
            })?;
            for r in rows {
                let (rd, lp) = r?;
                reading_unigram.insert(rd, lp);
            }
        }

        // 動的複合数詞（例: さんびゃく -> 300）および動的「数詞＋助数詞」（例: さんじゅっぷん -> 30分）を登録
        let mut dynamic_numerals: HashMap<String, Vec<(String, u64)>> = HashMap::new();
        let mut dynamic_numeral_counters: HashMap<String, (Vec<(String, u64)>, bool)> =
            HashMap::new();
        for &sub in &subs_vec {
            if let Some(val) = crate::numeral::parse_kana_compound_numeral(sub) {
                reading_unigram.entry(sub.to_string()).or_insert(-9.0);
                dynamic_numerals.insert(
                    sub.to_string(),
                    crate::numeral::format_numeral_candidates(val),
                );
            } else if let Some(nc_cands) = crate::numeral::parse_kana_numeral_counter(sub) {
                let existing_lp = reading_unigram.get(sub).copied();
                // 既存辞書に高頻度一般語（unigram_lp > -13.0: 日本/いっぱい/散歩/一切 等）がある場合は
                // 辞書候補を 1 位に残しつつ動的候補を添え、未登録または稀語（<= -13.0）なら動的候補を優先する
                let prefer_over_dict = existing_lp.is_none_or(|lp| lp <= -13.0);
                if prefer_over_dict {
                    // 長い複合数詞＋助数詞（にじゅっぷん/さんじゅっぷん/にじゅっかい 等）が
                    // `に` + `じゅっぷん` に過分割されないよう -7.0 へ底上げ
                    let floor_lp = if sub.chars().count() >= 5 { -7.0 } else { -9.0 };
                    let entry = reading_unigram.entry(sub.to_string()).or_insert(floor_lp);
                    if *entry < floor_lp {
                        *entry = floor_lp;
                    }
                }
                dynamic_numeral_counters.insert(sub.to_string(), (nc_cands, prefer_over_dict));
            }
        }

        // 句読点・括弧・ASCII 記号等の 1 文字記号、連続 ASCII 数字、および連続 ASCII 英字をそのまま許容
        let mut symbol_chars: HashSet<String> = HashSet::new();
        let mut ascii_numerals: HashSet<String> = HashSet::new();
        let mut ascii_words: HashSet<String> = HashSet::new();
        let chars_vec: Vec<char> = input.chars().collect();
        let mut ci = 0usize;
        while ci < chars_vec.len() {
            let ch = chars_vec[ci];
            if ch.is_ascii_digit() {
                let start_ci = ci;
                while ci < chars_vec.len() && chars_vec[ci].is_ascii_digit() {
                    ci += 1;
                }
                let s = input[char_offsets[start_ci]..char_offsets[ci]].to_string();
                reading_unigram.entry(s.clone()).or_insert(-3.5);
                ascii_numerals.insert(s);
                continue;
            }
            if ch.is_ascii_alphabetic() {
                let start_ci = ci;
                while ci < chars_vec.len() && chars_vec[ci].is_ascii_alphabetic() {
                    ci += 1;
                }
                let s = input[char_offsets[start_ci]..char_offsets[ci]].to_string();
                reading_unigram.entry(s.clone()).or_insert(-3.5);
                ascii_words.insert(s);
                continue;
            }
            if matches!(
                ch,
                '、' | '。' | '！' | '？' | '「' | '」' | '『' | '』' | '（' | '）' | '・'
                    | '【' | '】' | '〔' | '〕' | '［' | '］' | '〜' | '：' | '；' | '／' | '＋' | '－' | '％' | '＆' | '．' | '　'
                    | ',' | '.' | '!' | '?' | '(' | ')' | '-' | '/' | ':' | ';' | '+' | '='
                    | '%' | '&' | '#' | '@' | '_' | '~' | '[' | ']' | '{' | '}' | '<' | '>'
                    | '*' | '|' | '"' | '\'' | ' '
            ) {
                let s = ch.to_string();
                reading_unigram.entry(s.clone()).or_insert(-4.0);
                symbol_chars.insert(s);
            }
            ci += 1;
        }

        // Stage (1): 1D-CNN 1 パスで BMES 対数確率と BaseRole 対数確率を同時算出
        let (bmes_lps, role_lps) = seg.score_chars_with_roles(input);
        let num_model_roles = seg.num_roles();
        let fetch_n_best = (n_best.saturating_mul(2)).max(n_best.saturating_add(8));
        let span_paths = KanaSegmenter::decode_spans_from_log_probs(
            input,
            &bmes_lps,
            max_len,
            fetch_n_best,
            self.bilstm_weight,
            self.unigram_weight,
            self.span_penalty,
            |sub| reading_unigram.get(sub).copied(),
        );

        // Stage (2): 読み全体ベースの表記ゆれグループ展開
        let mut needed_readings: HashSet<String> = HashSet::new();
        for (spans, _) in &span_paths {
            for &(s, e) in spans {
                needed_readings.insert(input[char_offsets[s]..char_offsets[e]].to_string());
            }
        }
        let reading_vec: Vec<String> = needed_readings.into_iter().collect();
        let mut cands_by_reading: HashMap<String, Vec<SpanCandidateRow>> = HashMap::new();

        for chunk in reading_vec.chunks(SQLITE_IN_CHUNK_SIZE) {
            let placeholders = std::iter::repeat_n("?", chunk.len())
                .collect::<Vec<_>>()
                .join(",");
            let sql = format!(
                "SELECT reading, surface, priority, role_flag, role_mask, base_form
                 FROM span_candidates
                 WHERE reading IN ({placeholders})
                 ORDER BY reading, rank"
            );
            let mut stmt = self.db.prepare(&sql)?;
            let params: Vec<Value> = chunk.iter().cloned().map(Value::Text).collect();
            let rows = stmt.query_map(params_from_iter(params), |row| {
                let role_flag = RoleFlag::from_u8(row.get::<_, i64>(3)? as u8);
                let raw_mask = row.get::<_, i64>(4)? as u64;
                let role_mask = if raw_mask != 0 {
                    raw_mask
                } else {
                    role_flag.base().bit()
                };
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)? as u64,
                    role_flag,
                    role_mask,
                    row.get::<_, String>(5)?,
                ))
            })?;
            for r in rows {
                let (reading, surface, priority, role_flag, role_mask, base_form) = r?;
                cands_by_reading
                    .entry(reading)
                    .or_default()
                    .push(SpanCandidateRow {
                        surface,
                        priority,
                        role_flag,
                        role_mask,
                        base_form,
                    });
            }
        }

        let mut results: Vec<ConversionResult> = Vec::with_capacity(span_paths.len());
        for (spans, total_lp) in span_paths {
            let mut segments = Vec::with_capacity(spans.len());
            let mut prev_is_numeral = false;
            let mut prev_is_te = left_context
                .last()
                .is_some_and(|t| matches!(t.as_str(), "て" | "で"));
            let mut prev_is_verb_or_aux = false;
            let mut prev_is_verb_renyou_or_aux = false;
            let mut prev_reading = String::new();
            let mut prev_prev_reading = String::new();

            for (span_idx, &(s, e)) in spans.iter().enumerate() {
                let reading = input[char_offsets[s]..char_offsets[e]].to_string();
                let next_reading_opt = spans
                    .get(span_idx + 1)
                    .map(|&(ns, ne)| &input[char_offsets[ns]..char_offsets[ne]]);
                let next2_reading_opt = spans
                    .get(span_idx + 2)
                    .map(|&(ns, ne)| &input[char_offsets[ns]..char_offsets[ne]]);
                let next3_reading_opt = spans
                    .get(span_idx + 3)
                    .map(|&(ns, ne)| &input[char_offsets[ns]..char_offsets[ne]]);
                let next_is_num_ctx = next_reading_opt.is_some_and(|nr| {
                    ascii_numerals.contains(nr)
                        || dynamic_numerals.contains_key(nr)
                        || matches!(
                            nr,
                            "-" | "/" | ":" | "." | "．" | "," | "・" | "〜" | "～" | "ー" | "%"
                                | "％" | "℃" | "せいき" | "ねんだい"
                        )
                        || cands_by_reading.get(nr).is_some_and(|nlist| {
                            nlist.iter().take(10).any(|nit| {
                                matches!(
                                    nit.role_flag.base(),
                                    BaseRole::Numeral | BaseRole::Counter
                                ) || (nit.role_mask
                                    & (BaseRole::Numeral.bit() | BaseRole::Counter.bit()))
                                    != 0
                            })
                        })
                });
                let next_is_minute_or_half = next_reading_opt.is_some_and(|nr| {
                    nr == "はん"
                        || dynamic_numeral_counters.get(nr).is_some_and(|(nc, _)| {
                            nc.first()
                                .is_some_and(|(s, _)| s.ends_with('分') || s.ends_with("分間"))
                        })
                        || (next2_reading_opt.is_some_and(|n2| {
                            matches!(n2, "ふん" | "ぷん" | "ふんかん" | "ぷんかん")
                        }) && (ascii_numerals.contains(nr)
                            || dynamic_numerals.contains_key(nr)
                            || cands_by_reading
                                .get(nr)
                                .and_then(|nlist| nlist.first())
                                .is_some_and(|top| top.role_flag.base() == BaseRole::Numeral)))
                });
                let next_is_age_range = next_reading_opt.is_some_and(|nr| {
                    matches!(nr, "みまん" | "いじょう" | "いか")
                }) || (next_reading_opt.is_some_and(|nr| {
                    matches!(nr, "から" | "〜" | "～" | "-" | "−" | "ー")
                }) && next2_reading_opt.is_some_and(|n2| {
                    dynamic_numeral_counters.get(n2).is_some_and(|(nc, _)| {
                        nc.first()
                            .is_some_and(|(s, _)| s.ends_with('歳') || s.ends_with('才'))
                    }) || (next3_reading_opt == Some("さい")
                        && (ascii_numerals.contains(n2)
                            || dynamic_numerals.contains_key(n2)
                            || cands_by_reading
                                .get(n2)
                                .and_then(|nl| nl.first())
                                .is_some_and(|top| top.role_flag.base() == BaseRole::Numeral)))
                }));
                let prev_is_num_sep = matches!(
                    prev_reading.as_str(),
                    "-" | "/" | ":" | "." | "．" | "," | "・" | "〜" | "～" | "だい" | "やく"
                );
                let mut candidates = Vec::new();
                let mut base_forms = HashMap::new();
                let mut cand_roles: HashMap<String, u8> = HashMap::new();
                let mut role = RoleFlag::from_base(BaseRole::Noun);
                let mut is_unk = true;

                if symbol_chars.contains(&reading) {
                    role = RoleFlag::from_base(BaseRole::Symbol);
                    is_unk = false;
                    cand_roles.insert(reading.clone(), role.as_u8());
                    candidates.push((reading.clone(), MAX_SPAN_PRIORITY));
                } else if ascii_numerals.contains(&reading) {
                    role = RoleFlag::from_base(BaseRole::Numeral);
                    is_unk = false;
                    cand_roles.insert(reading.clone(), role.as_u8());
                    candidates.push((reading.clone(), MAX_SPAN_PRIORITY));
                } else if ascii_words.contains(&reading) {
                    role = RoleFlag::from_base(BaseRole::Noun);
                    is_unk = false;
                    cand_roles.insert(reading.clone(), role.as_u8());
                    candidates.push((reading.clone(), MAX_SPAN_PRIORITY));
                } else if let Some(num_cands) = dynamic_numerals.get(&reading)
                    && (prev_is_numeral
                        || next_is_num_ctx
                        || cands_by_reading
                            .get(&reading)
                            .and_then(|l| l.first())
                            .is_none_or(|top| {
                                matches!(
                                    top.role_flag.base(),
                                    BaseRole::Numeral
                                        | BaseRole::Proper
                                        | BaseRole::Place
                                        | BaseRole::Person
                                        | BaseRole::Country
                                )
                            }))
                {
                    role = RoleFlag::from_base(BaseRole::Numeral);
                    is_unk = false;
                    for (sf, p) in num_cands {
                        cand_roles.insert(sf.clone(), role.as_u8());
                        candidates.push((sf.clone(), *p));
                    }
                    if let Some(list) = cands_by_reading.get(&reading) {
                        for item in list {
                            if !candidates.iter().any(|(sf, _)| sf == &item.surface) {
                                let pen = if item.role_flag.base() == BaseRole::Person {
                                    600
                                } else {
                                    300
                                };
                                cand_roles.insert(item.surface.clone(), item.role_flag.as_u8());
                                candidates.push((
                                    item.surface.clone(),
                                    item.priority.saturating_sub(pen),
                                ));
                            }
                        }
                    }
                } else if let Some((nc_cands, prefer_over_dict)) =
                    dynamic_numeral_counters.get(&reading)
                    && (*prefer_over_dict
                        || prev_is_num_sep
                        || cands_by_reading
                            .get(&reading)
                            .and_then(|l| l.first())
                            .is_some_and(|top| top.role_flag.base() == BaseRole::Person)
                        || (next_is_minute_or_half
                            && nc_cands.first().is_some_and(|(s, _)| s.ends_with('時')))
                        || (next_is_age_range
                            && nc_cands
                                .first()
                                .is_some_and(|(s, _)| s.ends_with('歳') || s.ends_with('才')))
                        || (next_reading_opt
                            .is_some_and(|nr| matches!(nr, "せっと" | "いり" | "ずつ"))
                            && nc_cands.first().is_some_and(|(s, _)| {
                                s.ends_with('本')
                                    || s.ends_with('個')
                                    || s.ends_with('枚')
                                    || s.ends_with('足')
                                    || s.ends_with('組')
                                    || s.ends_with('冊')
                            })))
                {
                    role = RoleFlag::from_base(BaseRole::Counter);
                    is_unk = false;
                    for (sf, p) in nc_cands {
                        cand_roles.insert(sf.clone(), role.as_u8());
                        candidates.push((sf.clone(), *p));
                    }
                    if let Some(list) = cands_by_reading.get(&reading) {
                        for item in list {
                            if !candidates.iter().any(|(sf, _)| sf == &item.surface) {
                                let pen = if item.role_flag.base() == BaseRole::Person {
                                    600
                                } else {
                                    300
                                };
                                cand_roles.insert(item.surface.clone(), item.role_flag.as_u8());
                                candidates.push((
                                    item.surface.clone(),
                                    item.priority.saturating_sub(pen),
                                ));
                            }
                        }
                    }
                } else if let Some(list) = cands_by_reading.get(&reading) {
                    is_unk = false;
                    let span_role_lp = role_lps.as_deref().map(|rl| {
                        KanaSegmenter::span_role_log_probs(rl, num_model_roles, s, e)
                    });

                    let next_is_particle_like = next_reading_opt.is_some_and(|nr| {
                        matches!(
                            nr,
                            "が" | "は" | "を" | "に" | "の" | "と" | "も" | "で" | "へ" | "から"
                                | "まで" | "より" | "だけ" | "など" | "、" | "。" | "」" | "』"
                                | ")" | "）" | "(" | "（"
                        )
                    });
                    let prefer_kana_ctx_bonus: f64 = if prev_reading == "に"
                        && reading == "よる"
                        && next_reading_opt == Some("と")
                    {
                        1200.0
                    } else if prev_reading == "に" && reading == "あたり" {
                        700.0
                    } else if prev_reading == "に"
                        && reading == "あたっ"
                        && next_reading_opt == Some("て")
                    {
                        900.0
                    } else if prev_is_te && reading == "くださ" {
                        900.0
                    } else if prev_reading == "お" && reading == "すすめ" {
                        700.0
                    } else if prev_reading == "に"
                        && matches!(
                            reading.as_str(),
                            "おいて" | "ついて" | "よる" | "よって" | "おける" | "とって"
                        ) {
                        800.0
                    } else if prev_reading.ends_with('く') && reading == "いたい" {
                        700.0
                    } else if prev_reading == "で"
                        && matches!(
                            reading.as_str(),
                            "あって" | "あり" | "あった"
                        ) {
                        1000.0
                    } else if prev_reading == "に"
                        && matches!(reading.as_str(), "おい" | "つい" | "よっ" | "とっ")
                        && matches!(next_reading_opt, Some("て" | "ても"))
                    {
                        1600.0
                    } else if prev_reading == "に"
                        && reading == "ほか"
                        && next_reading_opt
                            .is_some_and(|nr| nr.starts_with("なら") || nr.starts_with("なり"))
                    {
                        500.0
                    } else if prev_reading == "と"
                        && matches!(
                            reading.as_str(),
                            "いう" | "いい" | "いった" | "いって" | "ともに"
                        )
                    {
                        1500.0
                    } else if (prev_reading == "と"
                        && reading == "いっ"
                        && matches!(next_reading_opt, Some("た" | "て" | "ても")))
                        || (matches!(
                            prev_reading.as_str(),
                            "こう" | "そう" | "ああ" | "どう"
                        ) && reading == "いっ"
                            && next_reading_opt == Some("た"))
                    {
                        2000.0
                    } else if prev_is_numeral && reading == "より" {
                        1200.0
                    } else if prev_reading == "と"
                        && reading == "とも"
                        && next_reading_opt == Some("に")
                    {
                        1200.0
                    } else if reading == "ごと"
                        && next_reading_opt.is_some_and(|nr| matches!(nr, "に" | "の"))
                    {
                        800.0
                    } else if matches!(
                        prev_reading.as_str(),
                        "に" | "と" | "から" | "まで" | "どこ" | "だれ" | "なん" | "なに" | "いつ"
                    ) && reading == "で"
                        && next_reading_opt == Some("も")
                    {
                        1500.0
                    } else if prev_is_verb_renyou_or_aux
                        && reading == "かね"
                        && next_reading_opt.is_some_and(|nr| {
                            matches!(nr, "ない" | "なく" | "なかっ" | "ます" | "ませ")
                        })
                    {
                        1200.0
                    } else if !prev_reading.is_empty()
                        && reading == "で"
                        && next_reading_opt == Some("も")
                    {
                        600.0
                    } else if reading == "し" && next_reading_opt == Some("たり") {
                        1200.0
                    } else if matches!(prev_reading.as_str(), "も" | "は" | "が" | "じゃ" | "で")
                        && reading == "ないし"
                    {
                        700.0
                    } else if reading == "からだ"
                        && (prev_reading == "だ"
                            || ((prev_reading == "た" || prev_is_verb_or_aux)
                                && next_reading_opt.is_none_or(|nr| {
                                    matches!(
                                        nr,
                                        "。" | "、" | "と" | "よ" | "ね" | "な" | "！" | "？"
                                            | "!" | "?"
                                    )
                                })))
                    {
                        900.0
                    } else if prev_is_verb_renyou_or_aux && reading == "た" {
                        1200.0
                    } else if prev_reading == "から"
                        && reading == "で"
                        && next_reading_opt
                            .is_some_and(|nr| matches!(nr, "ない" | "なく" | "なかっ"))
                    {
                        900.0
                    } else if reading == "か"
                        && next_reading_opt == Some("も")
                        && next2_reading_opt
                            .is_some_and(|n2| matches!(n2, "しれない" | "しれ"))
                    {
                        1500.0
                    } else if prev_reading == "ない"
                        && reading == "か"
                        && next_reading_opt.is_none_or(|nr| {
                            matches!(
                                nr,
                                "。" | "、" | "？" | "?" | "！" | "!" | "と" | "な" | "ね" | "も"
                            )
                        })
                    {
                        1200.0
                    } else if (prev_reading == "かも"
                        || (prev_prev_reading == "か" && prev_reading == "も"))
                        && matches!(reading.as_str(), "しれない" | "しれ")
                    {
                        1500.0
                    } else if prev_reading.is_empty()
                        && reading == "しれ"
                        && next_reading_opt
                            .is_some_and(|nr| matches!(nr, "ませ" | "ません" | "ない" | "なく"))
                    {
                        1200.0
                    } else if reading == "なし"
                        && next_reading_opt.is_some_and(|nr| matches!(nr, "です" | "だ" | "で"))
                    {
                        500.0
                    } else if matches!(prev_reading.as_str(), "の" | "その" | "この" | "あの")
                        && reading == "たび"
                        && next_reading_opt.is_some_and(|nr| matches!(nr, "に" | "の" | "は"))
                    {
                        900.0
                    } else if reading == "すみ"
                        && !matches!(prev_reading.as_str(), "に" | "へ" | "で")
                        && next_reading_opt.is_some_and(|nr| matches!(nr, "ませ" | "ません"))
                    {
                        1200.0
                    } else if matches!(prev_reading.as_str(), "の" | "その" | "この" | "あの")
                        && reading == "ため"
                        && next_reading_opt
                            .is_some_and(|nr| matches!(nr, "の" | "に" | "だ" | "です" | "で"))
                    {
                        900.0
                    } else if (prev_is_verb_or_aux || prev_reading == "な")
                        && reading == "よう"
                        && next_reading_opt == Some("に")
                    {
                        1400.0
                    } else if (prev_is_verb_or_aux || prev_reading == "な")
                        && matches!(
                            reading.as_str(),
                            "こと" | "よう" | "ため" | "たび" | "わけ" | "もの"
                        )
                    {
                        900.0
                    } else if prev_reading.is_empty()
                        && reading == "こと"
                        && next_reading_opt.is_some_and(|nr| {
                            matches!(nr, "が" | "を" | "は" | "も" | "に" | "で" | "、" | "。")
                        })
                    {
                        1000.0
                    } else if prev_reading.is_empty()
                        && reading == "よう"
                        && next_reading_opt == Some("に")
                    {
                        900.0
                    } else if (prev_is_verb_or_aux
                        || matches!(prev_reading.as_str(), "の" | "その" | "この" | "あの"))
                        && reading == "せい"
                        && next_reading_opt
                            .is_some_and(|nr| matches!(nr, "で" | "だ" | "に" | "か" | "も" | "な"))
                    {
                        700.0
                    } else if (prev_is_verb_or_aux
                        || matches!(prev_reading.as_str(), "の" | "その" | "この" | "あの"))
                        && reading == "うち"
                        && next_reading_opt == Some("に")
                    {
                        700.0
                    } else if reading == "いない"
                        && next_reading_opt.is_some_and(|nr| {
                            matches!(nr, "ん" | "けど" | "けれど" | "ので" | "し" | "ぞ" | "ぜ")
                        })
                    {
                        1200.0
                    } else if reading == "なく"
                        && next_reading_opt.is_some_and(|nr| {
                            matches!(nr, "なる" | "なり" | "なっ" | "なれ" | "なら")
                        })
                    {
                        1400.0
                    } else if matches!(
                        prev_reading.as_str(),
                        "から" | "そう" | "こう" | "ああ" | "どう"
                    ) && reading == "なん"
                        && next_reading_opt.is_some_and(|nr| {
                            matches!(nr, "だ" | "です" | "で" | "だろ" | "でしょ")
                        })
                    {
                        900.0
                    } else if reading == "いつ"
                        && next_reading_opt == Some("で")
                        && next2_reading_opt == Some("も")
                    {
                        1200.0
                    } else if prev_prev_reading == "ず"
                        && prev_reading == "に"
                        && matches!(reading.as_str(), "すむ" | "すみ" | "すん" | "すめ" | "すま")
                    {
                        1200.0
                    } else if matches!(prev_prev_reading.as_str(), "て" | "で")
                        && prev_reading == "さえ"
                        && matches!(reading.as_str(), "いた" | "いる" | "い" | "いて")
                    {
                        1200.0
                    } else if prev_is_verb_or_aux
                        && prev_reading.ends_with('く')
                        && reading == "て"
                    {
                        900.0
                    } else if prev_prev_reading == "と"
                        && prev_reading == "は"
                        && reading == "いえ"
                    {
                        900.0
                    } else if prev_reading == "どう"
                        && reading == "しよう"
                        && next_reading_opt.is_some_and(|nr| matches!(nr, "も" | "が" | "か" | "と"))
                    {
                        1200.0
                    } else if reading == "れっき"
                        && next_reading_opt == Some("と")
                        && next2_reading_opt == Some("し")
                    {
                        1200.0
                    } else if prev_prev_reading == "の"
                        && prev_reading == "に"
                        && reading == "な"
                        && next_reading_opt.is_none_or(|nr| {
                            matches!(
                                nr,
                                "。" | "、" | "！" | "!" | "〜" | "～" | "~" | "」" | "』"
                            )
                        })
                    {
                        900.0
                    } else if prev_reading == "から"
                        && reading == "ね"
                        && next_reading_opt.is_none_or(|nr| {
                            matches!(
                                nr,
                                "。" | "、" | "！" | "!" | "〜" | "～" | "~" | "」" | "』"
                            )
                        })
                    {
                        900.0
                    } else if prev_is_verb_or_aux
                        && reading == "わ"
                        && next_reading_opt.is_none_or(|nr| {
                            matches!(
                                nr,
                                "。" | "、" | "！" | "!" | "〜" | "～" | "~" | "よ" | "ね" | "」"
                                    | "』"
                            )
                        })
                    {
                        900.0
                    } else if matches!(reading.as_str(), "たち" | "ら")
                        && (next_is_particle_like || next_reading_opt.is_none())
                        && !prev_reading.is_empty()
                        && !matches!(prev_reading.as_str(), "を" | "が" | "に" | "で" | "から")
                    {
                        1400.0
                    } else {
                        0.0
                    };
                    let prefer_kanji_wo_sugiru = prev_reading == "を"
                        && matches!(
                            reading.as_str(),
                            "すぎる" | "すぎ" | "すぎた" | "すぎて"
                        );
                    let prefer_kanji_yoku_num = reading == "よく"
                        && next_reading_opt.is_some_and(|nr| {
                            matches!(nr, "とし" | "ねん" | "げつ" | "じつ" | "しゅう" | "あさ")
                                || ascii_numerals.contains(nr)
                                || dynamic_numerals.contains_key(nr)
                                || dynamic_numeral_counters.contains_key(nr)
                                || cands_by_reading
                                    .get(nr)
                                    .and_then(|nlist| nlist.first())
                                    .is_some_and(|top| top.role_flag.base() == BaseRole::Numeral)
                        });
                    let prefer_kanji_num_koe =
                        prev_is_numeral && matches!(reading.as_str(), "こえ" | "ごえ");
                    let prefer_kanji_num_ikou = prev_is_numeral && reading == "いこう";
                    let prefer_kanji_paren_dou = matches!(prev_reading.as_str(), "(" | "（")
                        && reading == "どう"
                        && next_is_num_ctx;
                    let prefer_kanji_note_chuu = reading == "ちゅう"
                        && ((prev_reading.is_empty()
                            && next_reading_opt
                                .is_some_and(|nr| matches!(nr, ")" | "）" | ":" | "：")))
                            || prev_reading == "[");
                    let prefer_kanji_dai_num = reading == "だい"
                        && next_reading_opt.is_some_and(|nr| {
                            ascii_numerals.contains(nr)
                                || dynamic_numerals.contains_key(nr)
                                || dynamic_numeral_counters.contains_key(nr)
                                || cands_by_reading
                                    .get(nr)
                                    .and_then(|nlist| nlist.first())
                                    .is_some_and(|top| top.role_flag.base() == BaseRole::Numeral)
                        });
                    let prefer_kanji_time_kan = reading == "かん"
                        && matches!(
                            prev_reading.as_str(),
                            "ふつか" | "みっか" | "よっか" | "いつか" | "むいか" | "なのか"
                                | "ようか" | "ここのか" | "とおか" | "とうか" | "じゅうよっか"
                                | "はつか" | "にじゅうよっか" | "ねん" | "にち" | "じ" | "ふん"
                                | "ぷん" | "びょう" | "しゅう" | "かげつ"
                        );
                    let prefer_kanji_nen_freq = reading == "とし"
                        && next_reading_opt.is_some_and(|nr| {
                            dynamic_numeral_counters.get(nr).is_some_and(|(nc, _)| {
                                nc.first().is_some_and(|(s, _)| {
                                    s.ends_with('回') || s.ends_with('度')
                                })
                            }) || ((ascii_numerals.contains(nr)
                                || dynamic_numerals.contains_key(nr))
                                && next2_reading_opt
                                    .is_some_and(|n2| matches!(n2, "かい" | "ど")))
                        });
                    let prefer_kanji_kono_do =
                        matches!(prev_reading.as_str(), "この" | "その") && reading == "ど";
                    let prefer_num_hitotsu =
                        reading == "ひと" && next_reading_opt == Some("つ");
                    let prefer_kanji_ni_itta = prev_reading == "に"
                        && reading == "いっ"
                        && matches!(next_reading_opt, Some("た" | "て"));
                    let prefer_verb_ni_te = reading == "に"
                        && next_reading_opt == Some("て")
                        && next2_reading_opt.is_some_and(|n2| {
                            matches!(n2, "いる" | "い" | "いた" | "いて" | "き" | "く" | "くる")
                        });
                    let prefer_verb_yon_de = reading == "よん"
                        && next_reading_opt == Some("で")
                        && !prev_is_numeral;
                    let prefer_kanji_case_verb = matches!(prev_reading.as_str(), "が" | "を" | "に" | "へ" | "から" | "より")
                        && matches!(reading.as_str(), "くる" | "いく" | "みる" | "おく");
                    let prefer_kanji_lake_han = reading == "はん"
                        && (prev_reading.ends_with('こ') || prev_reading.ends_with("いけ") || prev_reading.ends_with("かわ"));
                    let prefer_kanji_gata = reading == "がた"
                        && (prev_reading.ends_with("せい") || prev_reading.ends_with("さま") || prev_reading.ends_with("たち"));

                    let has_non_numeral = list
                        .iter()
                        .any(|it| it.role_flag.base() != BaseRole::Numeral);
                    let next_is_ascii_word =
                        next_reading_opt.is_some_and(|nr| ascii_words.contains(nr));
                    let prefer_pct_sign_before_ascii = prev_is_numeral
                        && reading == "ぱーせんと"
                        && next_is_ascii_word;
                    let isolated_digit_penalty = !prev_is_numeral
                        && !prev_is_num_sep
                        && !next_is_num_ctx
                        && !next_is_ascii_word
                        && has_non_numeral;
                    // 接続助詞・格助詞・助動詞が 1 位の語（例: 「て」の2位「手」/3位「テ」）には数詞直後ブーストを適用しない。
                    // また「7せんえん(7000円)」のように前後が数詞文脈の位取り数詞（せん/ぜん/ひゃく/まん等）では
                    // 助数詞（銭/膳）より数詞（千/百/万）を優先する。
                    let is_place_value_in_num_ctx = prev_is_numeral
                        && next_is_num_ctx
                        && matches!(
                            reading.as_str(),
                            "じゅう" | "ひゃく" | "びゃく" | "ぴゃく" | "せん" | "ぜん"
                                | "まん" | "おく" | "ちょう"
                        );
                    let allow_counter_boost = prev_is_numeral
                        && !is_place_value_in_num_ctx
                        && !prefer_kanji_dai_num
                        && !prefer_kanji_time_kan
                        && !list.first().is_some_and(|top| {
                            matches!(
                                top.role_flag.base(),
                                BaseRole::ConjParticle | BaseRole::CaseParticle | BaseRole::Aux
                            )
                        });

                    let next_top_is_counter = next_reading_opt.is_some_and(|nr| {
                        cands_by_reading
                            .get(nr)
                            .and_then(|nlist| nlist.first())
                            .is_some_and(|top| top.role_flag.base() == BaseRole::Counter)
                    });
                    let next_allows_prefix = next_reading_opt.is_some_and(|nr| {
                        !matches!(
                            nr,
                            ")" | "）" | "」" | "』" | "】" | "。" | "、" | "！" | "？"
                                | "." | "," | "!" | "?" | " " | "　"
                        )
                    }) || (next_reading_opt.is_none()
                        && matches!(
                            prev_reading.as_str(),
                            "の" | "まで" | "は" | "を" | "が" | "に" | "へ" | "も" | "と" | "から"
                                | "ぜひ" | "どうぞ" | "すべて"
                        ));
                    let next_has_noun = next_reading_opt.is_some_and(|nr| {
                        cands_by_reading
                            .get(nr)
                            .is_some_and(|nlist| nlist.iter().any(|c| c.role_flag.base().is_common_noun()))
                    });
                    let allow_kana_prefix = matches!(reading.as_str(), "ご" | "お")
                        && next_allows_prefix
                        && !(reading == "ご"
                            && (prev_is_numeral
                                || prev_is_num_sep
                                || next_top_is_counter
                                || prev_reading == "ご"
                                || next_reading_opt == Some("ご")))
                        && !matches!(
                            prev_reading.as_str(),
                            "その" | "この" | "あの" | "どの" | "しんど"
                        );

                    let mut scored_raw: Vec<(&SpanCandidateRow, f64)> = list
                        .iter()
                        .map(|it| {
                            let mut pri_f = it.priority as f64;
                            if is_place_value_in_num_ctx && it.role_flag.base() == BaseRole::Numeral {
                                pri_f += 500.0;
                            } else if allow_counter_boost {
                                if it.role_flag.base() == BaseRole::Counter
                                    || (it.role_flag.base() == BaseRole::Prefix
                                        && (it.role_mask & BaseRole::Counter.bit()) != 0)
                                {
                                    pri_f += 1400.0;
                                } else if (it.role_mask & BaseRole::Counter.bit()) != 0 {
                                    pri_f += 900.0;
                                }
                            }
                            // 前後に数詞・助数詞・区切り記号がない孤立文脈での 1 桁数字（1..=9 / 一..九）の暴発を抑制
                            // （例: さんから -> 3から, の位置づけ -> の1づけ, ステージの位置が高い -> ステージの1が高い）
                            if isolated_digit_penalty && it.role_flag.base() == BaseRole::Numeral {
                                if it.surface.len() == 1
                                    && matches!(it.surface.as_bytes()[0], b'1'..=b'9')
                                {
                                    pri_f -= 800.0;
                                } else if matches!(
                                    it.surface.as_str(),
                                    "一" | "二" | "三" | "四" | "五" | "六" | "七" | "八" | "九"
                                ) {
                                    pri_f -= 250.0;
                                }
                            }
                            // ATTR_PREFER_KANA: 直前が接続助詞「て/で」の場合、補助動詞のひらがな表記を優先
                            if prev_is_te
                                && it.role_flag.prefer_kana()
                                && it.surface == reading
                            {
                                pri_f += 500.0;
                            }
                            // 文脈依存のひらがな優先表現（において / について / かもしれない / という 等）
                            if prefer_kana_ctx_bonus > 0.0 && it.surface == reading {
                                pri_f += prefer_kana_ctx_bonus;
                            }
                            // 格助詞「を」の直後の「すぎる」系は補助動詞ではなく本動詞「過ぎる」
                            if prefer_kanji_wo_sugiru && it.surface.starts_with('過') {
                                pri_f += 400.0;
                            }
                            // 数詞・西暦・日付直前の「よく」は接頭辞「翌」（翌2002年 / 翌5月）
                            if prefer_kanji_yoku_num && it.surface == "翌" {
                                pri_f += 900.0;
                            }
                            // 数詞直後の「こえ/ごえ」は「超え」（50超え / 100超え）
                            if prefer_kanji_num_koe && it.surface == "超え" {
                                pri_f += if reading == "ごえ" { 1500.0 } else { 500.0 };
                            }
                            // 数詞・時刻直後の「いこう」は「以降」（10:00以降 / 2020年以降）
                            if prefer_kanji_num_ikou && it.surface == "以降" {
                                pri_f += 500.0;
                            }
                            // 括弧直後＋数詞直前の「どう」は「同」（(同1.0%増) / (同3位)）
                            if prefer_kanji_paren_dou && it.surface == "同" {
                                pri_f += 500.0;
                            }
                            // 文頭「ちゅう」+「)/）/: /：」は「注」（注: / 注））
                            if prefer_kanji_note_chuu && it.surface == "注" {
                                pri_f += 700.0;
                            }
                            // 数詞直前の「だい」は接頭辞「第」（第1世代 / 第2回）
                            if prefer_kanji_dai_num && it.surface == "第" {
                                pri_f += 800.0;
                            }
                            // 数詞＋英字直前の「ぱーせんと」は「%」（60%OFF / 10%OFF）
                            if prefer_pct_sign_before_ascii && it.surface == "%" {
                                pri_f += 800.0;
                            }
                            // 時間・日数単位直後の「かん」は「巻」ではなく「間」（2日間 / 3時間）
                            if prefer_kanji_time_kan && it.surface == "間" {
                                pri_f += 800.0;
                            }
                            // 回数直前の「とし」は「都市」ではなく「年」（年1回 / 年2回）
                            if prefer_kanji_nen_freq && it.surface == "年" {
                                pri_f += 700.0;
                            }
                            // 「この/その」+「ど」は「度」（この度 / その度）
                            if prefer_kanji_kono_do && it.surface == "度" {
                                pri_f += 800.0;
                            }
                            // 「ひと」+「つ」は「人つ」ではなく数詞「一つ / 1つ」
                            if prefer_num_hitotsu {
                                if it.surface == "一" {
                                    pri_f += 600.0;
                                } else if it.surface == "1" {
                                    pri_f += 500.0;
                                }
                            }
                            // 格助詞「に」+「いっ」+「た/て」は本動詞「行った/行って」を優先
                            if prefer_kanji_ni_itta && it.surface == "行っ" {
                                pri_f += 450.0;
                            }
                            // 「に」+「て」+「いる」等および「よん」+「で」は数字(2/4)より動詞連用形(似/読ん/呼ん)を優先
                            if prefer_verb_ni_te && it.role_flag.base() == BaseRole::VerbRenyou {
                                pri_f += 700.0;
                            }
                            if prefer_verb_yon_de && it.role_flag.base() == BaseRole::VerbRenyou {
                                pri_f += 900.0;
                            }
                            if prefer_kanji_case_verb && matches!(it.surface.as_str(), "来る" | "行く" | "見る" | "置く") {
                                pri_f += 500.0;
                            }
                            if prefer_kanji_lake_han && it.surface == "畔" {
                                pri_f += 800.0;
                            }
                            if prefer_kanji_gata && it.surface == "方" {
                                pri_f += 800.0;
                            }
                            // 接頭辞（不、非、無、未、超、最、新、旧、多、約、第、各 等）は次が名詞の場合に優先する
                            if next_has_noun
                                && (it.role_flag.base() == BaseRole::Prefix
                                    || (it.role_mask & BaseRole::Prefix.bit()) != 0)
                                && it.surface != reading
                            {
                                let top_pri = list.first().map(|c| c.priority).unwrap_or(0);
                                if top_pri == 0 || it.priority + 250 >= top_pri {
                                    pri_f += 500.0;
                                }
                            }
                            // 直前が動詞連用形・過去形でない場合、単独の助動詞・接続助詞「た/て/で」が名詞の直前に割り込むのを防ぐ（例: 多変数 -> た変数）
                            // ただし「ので + 名詞」（例: たので返却、いたので私）は正当な接続なので除外する
                            if next_has_noun
                                && !prev_is_verb_or_aux
                                && !(prev_reading == "の" && reading == "で")
                                && it.role_flag.prefer_kana()
                                && matches!(it.role_flag.base(), BaseRole::Aux | BaseRole::ConjParticle)
                                && matches!(reading.as_str(), "た" | "て" | "で")
                            {
                                pri_f -= 1500.0;
                            }
                            // 接頭辞「ご」「お」はひらがなを優先（御連絡 -> ご連絡、尾肉 -> お肉）。ただし「その後」「震度5」「3.5時間」「5時」や閉じ括弧・句読点直前は除外
                            if allow_kana_prefix
                                && it.surface == reading
                                && (it.role_flag.base() == BaseRole::Prefix
                                    || (it.role_mask & BaseRole::Prefix.bit()) != 0)
                            {
                                pri_f += 1100.0;
                            }
                            if let Some(ref rlp) = span_role_lp
                                && self.role_weight > 0.0
                                && !rlp.is_empty()
                            {
                                let is_isolated_1char_proper = (it.role_flag.base().is_proper_noun() || it.role_flag.base() == BaseRole::Person)
                                    && it.surface.chars().count() == 1
                                    && !matches!(prev_reading.as_str(), "さん" | "ちゃん" | "くん" | "さま" | "し" | "氏");
                                let raw_mask = if it.role_mask != 0 {
                                    it.role_mask
                                } else {
                                    it.role_flag.base().bit()
                                };
                                let mask = if is_isolated_1char_proper {
                                    raw_mask & !BaseRole::Person.bit() & !BaseRole::Proper.bit() & !BaseRole::Place.bit() & !BaseRole::Country.bit()
                                } else {
                                    raw_mask
                                };
                                let mut best_rlp = f64::NEG_INFINITY;
                                for (k, &v) in rlp.iter().enumerate() {
                                    if k < 64 && (mask & (1u64 << k)) != 0 {
                                        let vf = v as f64;
                                        if vf > best_rlp {
                                            best_rlp = vf;
                                        }
                                    }
                                }
                                if best_rlp.is_finite() {
                                    pri_f += self.role_weight * best_rlp;
                                }
                                if is_isolated_1char_proper {
                                    pri_f -= 600.0;
                                }
                            }
                            (it, pri_f)
                        })
                        .collect();
                    let needs_sort = prev_is_numeral
                        || isolated_digit_penalty
                        || prev_is_te
                        || prefer_kana_ctx_bonus > 0.0
                        || prefer_kanji_wo_sugiru
                        || prefer_kanji_yoku_num
                        || prefer_kanji_num_koe
                        || prefer_kanji_num_ikou
                        || prefer_kanji_paren_dou
                        || prefer_kanji_note_chuu
                        || prefer_kanji_dai_num
                        || prefer_kanji_time_kan
                        || prefer_kanji_nen_freq
                        || prefer_kanji_kono_do
                        || prefer_num_hitotsu
                        || prefer_kanji_ni_itta
                        || prefer_verb_ni_te
                        || prefer_verb_yon_de
                        || prefer_kanji_case_verb
                        || prefer_kanji_lake_han
                        || prefer_kanji_gata
                        || next_has_noun
                        || matches!(reading.as_str(), "ご" | "お")
                        || span_role_lp.is_some();
                    if needs_sort {
                        scored_raw.sort_by(|a, b| {
                            b.1.partial_cmp(&a.1)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| b.0.priority.cmp(&a.0.priority))
                        });
                    }
                    // 天井超過分は全体シフトして相対差を保ったまま MAX_SPAN_PRIORITY 以下に収める
                    let max_pri_f = scored_raw
                        .first()
                        .map(|(_, p)| *p)
                        .unwrap_or(0.0);
                    let shift = if max_pri_f > MAX_SPAN_PRIORITY as f64 {
                        max_pri_f - MAX_SPAN_PRIORITY as f64
                    } else {
                        0.0
                    };
                    let scored: Vec<(&SpanCandidateRow, u64)> = scored_raw
                        .into_iter()
                        .map(|(it, p)| {
                            let pri = (p - shift).round().clamp(0.0, MAX_SPAN_PRIORITY as f64) as u64;
                            (it, pri)
                        })
                        .collect();

                    if let Some((first, _)) = scored.first() {
                        role = first.role_flag;
                        let first_base = role.base();
                        if !matches!(
                            first_base,
                            BaseRole::CaseParticle
                                | BaseRole::ConjParticle
                                | BaseRole::Symbol
                                | BaseRole::Numeral
                        ) {
                            let mut has_surface = first_base.is_surface_content();
                            let mut has_pred = role.can_pred();
                            for (it, pri) in scored.iter().skip(1).take(5) {
                                if *pri < 8_500 {
                                    break;
                                }
                                if it.role_flag.base().is_surface_content() {
                                    has_surface = true;
                                }
                                if it.role_flag.can_pred() {
                                    has_pred = true;
                                }
                            }
                            if !first_base.is_surface_content() && has_surface {
                                role = if has_pred {
                                    RoleFlag::from_base(BaseRole::SahenNoun)
                                } else {
                                    RoleFlag::from_base(BaseRole::Noun)
                                };
                            } else if has_pred && !role.can_pred() {
                                role = RoleFlag::from_base(BaseRole::SahenNoun);
                            }
                        }
                    }

                    for (item, pri) in scored {
                        if !item.base_form.is_empty() && item.base_form != item.surface {
                            base_forms.insert(item.surface.clone(), item.base_form.clone());
                        }
                        let mut rf_u8 = item.role_flag.as_u8();
                        // ひらがな優先文脈・接頭辞「ご/お」・辞書 1 位がひらがなの候補には
                        // Stage (3) PPMI での漢字側過剰昇格を防ぐため ATTR_PREFER_KANA を付与
                        let is_kana_prefix = allow_kana_prefix
                            && (item.role_flag.base() == BaseRole::Prefix
                                || (item.role_mask & BaseRole::Prefix.bit()) != 0);
                        if item.surface == reading
                            && (prefer_kana_ctx_bonus > 0.0
                                || is_kana_prefix
                                || (prev_is_te && item.role_flag.prefer_kana())
                                || item.priority >= MAX_SPAN_PRIORITY)
                        {
                            rf_u8 |= RoleFlag::ATTR_PREFER_KANA;
                        }
                        cand_roles.insert(item.surface.clone(), rf_u8);
                        candidates.push((item.surface.clone(), pri));
                    }
                    // 高頻度一般語と衝突する動的「数詞＋助数詞」（例: いっぱい -> 1杯）も候補に添える
                    if let Some((nc_cands, false)) = dynamic_numeral_counters.get(&reading) {
                        let ctr_role = RoleFlag::from_base(BaseRole::Counter).as_u8();
                        for (sf, p) in nc_cands {
                            if !candidates.iter().any(|(s, _)| s == sf) {
                                cand_roles.insert(sf.clone(), ctr_role);
                                candidates.push((sf.clone(), p.saturating_sub(150)));
                            }
                        }
                    }
                } else {
                    candidates.push((reading.clone(), 0));
                }

                prev_is_numeral = role.base() == BaseRole::Numeral
                    || matches!(reading.as_str(), "いっ" | "ろっ" | "はっ" | "じゅっ" | "じっ");
                prev_is_te = role.base() == BaseRole::ConjParticle
                    && matches!(reading.as_str(), "て" | "で");
                prev_is_verb_or_aux = matches!(
                    role.base(),
                    BaseRole::Verb
                        | BaseRole::VerbRenyou
                        | BaseRole::Aux
                        | BaseRole::AuxVerb
                        | BaseRole::Adj
                );
                prev_is_verb_renyou_or_aux = matches!(
                    role.base(),
                    BaseRole::VerbRenyou | BaseRole::Aux | BaseRole::AuxVerb
                );
                prev_prev_reading = std::mem::replace(&mut prev_reading, reading.clone());

                segments.push(ConversionSegment {
                    reading,
                    role,
                    emit_cost: 0,
                    conn_cost: 0,
                    candidates,
                    candidate_base_forms: base_forms,
                    candidate_roles: cand_roles,
                    is_unk,
                });
            }
            let cost = (-self.cost_scale * total_lp).round() as i64;
            results.push(ConversionResult {
                segments,
                eos_conn_cost: 0,
                total_cost: cost,
            });
        }

        // 先頭表層文字列で重複排除し、上位 n_best 件に絞る
        let mut seen_surfaces: HashSet<String> = HashSet::with_capacity(n_best * 2);
        results.retain(|res| seen_surfaces.insert(res.top_conversion()));
        if results.len() > n_best {
            results.truncate(n_best);
        }

        // 数詞正規化（く月 -> 9月、ついたち -> 1日 等）
        crate::numeral::normalize_numeral_results(&mut results);

        // Stage (3): PPMI 共起リランキング
        if let Some(ref reranker) = self.ppmi_reranker {
            reranker.rerank_with_left_context(&mut results, left_context)?;
        }

        // Rewriter パイプライン
        results = crate::rewriter::apply_rewriters(input, results, n_best, &self.style_rules);

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn role_flag_6bit_layout_and_attributes() {
        let p_case: Vec<String> = ["助詞", "格助詞", "*", "*", "*", "*"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let rf_case = RoleFlag::from_sudachi_pos(&p_case, "から");
        assert_eq!(rf_case.base(), BaseRole::CaseParticle);
        assert!(rf_case.prefer_kana());

        let p_topic: Vec<String> = ["助詞", "係助詞", "*", "*", "*", "*"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            RoleFlag::from_sudachi_pos(&p_topic, "は").base(),
            BaseRole::TopicParticle
        );

        let p_sahen: Vec<String> = ["名詞", "普通名詞", "サ変可能", "*", "*", "*"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let rf_sahen = RoleFlag::from_sudachi_pos(&p_sahen, "依頼");
        assert_eq!(rf_sahen.base(), BaseRole::SahenNoun);
        assert!(rf_sahen.can_pred());
        assert_eq!(rf_sahen.base().cooc_class(), CoocPosClass::Surface);

        let p_counter: Vec<String> = ["名詞", "普通名詞", "助数詞可能", "*", "*", "*"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let rf_counter = RoleFlag::from_sudachi_pos(&p_counter, "点");
        assert_eq!(rf_counter.base(), BaseRole::Counter);
        assert!(rf_counter.is_counter());

        let p_prefix: Vec<String> = ["接頭辞", "*", "*", "*", "*", "*"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            RoleFlag::from_sudachi_pos(&p_prefix, "多").base(),
            BaseRole::Prefix
        );
    }

    #[test]
    fn reading_wide_priority_and_u64_role_mask_roundtrip() {
        let pris = compute_reading_priorities(&[10_000_000, 500], 150.0);
        assert_eq!(pris[0], MAX_SPAN_PRIORITY);
        assert!(pris[1] < 9000);

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("span_dict.db");
        let mut map = HashMap::new();
        map.insert(
            "から".to_string(),
            (
                -4.5,
                vec![
                    SpanCandidateRow {
                        surface: "から".to_string(),
                        priority: pris[0],
                        role_flag: RoleFlag::new(BaseRole::CaseParticle, RoleFlag::ATTR_PREFER_KANA),
                        role_mask: BaseRole::CaseParticle.bit(),
                        base_form: String::new(),
                    },
                    SpanCandidateRow {
                        surface: "KARA".to_string(),
                        priority: pris[1],
                        role_flag: RoleFlag::from_base(BaseRole::Proper),
                        role_mask: BaseRole::Proper.bit(),
                        base_form: String::new(),
                    },
                ],
            ),
        );
        let (nr, nc, max_c) = write_span_dict_db(&db_path, &map).unwrap();
        assert_eq!((nr, nc, max_c), (1, 2, 2));

        let engine = SpanExpandEngine::open(&db_path).unwrap();
        assert_eq!(engine.num_readings, 1);
        assert_eq!(engine.num_candidates, 2);
    }

    #[test]
    fn test_base_role_count_is_32() {
        assert_eq!(BaseRole::AuxPast as u8, 31);
        for code in 0..=31u8 {
            let role = BaseRole::from_u8(code);
            assert_eq!(role as u8, code, "BaseRole code {} failed roundtrip", code);
        }
    }
}
