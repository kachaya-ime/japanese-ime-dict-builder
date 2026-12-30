//! WASM 用の純 Rust `BaseRole` / `RoleFlag` 定義および JS SQLite アダプタトレイト。
//!
//! 本クレートは `rusqlite` を持たないため、`src/span_dict.rs` の純 Rust 型
//! （`BaseRole` / `RoleFlag`）を 1:1 で提供し、`models.rs` / `numeral.rs` /
//! `rewriter.rs` / `ppmi.rs` を無改変で再利用できるようにする。

use crate::ppmi::{CLASS_COUNTRY, CLASS_NUMERAL, CLASS_PERSON, CLASS_PLACE, CLASS_PROPER, CoocPosClass};

pub const SPAN_SCHEMA_VERSION: u32 = 5;
pub const MAX_SPAN_PRIORITY: u64 = 10_000;
pub const NUM_ACTIVE_ROLES: usize = 27;
pub const MAX_ROLES_6BIT: usize = 64;

/// `RoleFlag` の下位 6 bit（`0x3F`）に格納する基本ロール（最大 64 枠・現在 32 クラス定義）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BaseRole {
    OtherParticle = 0,
    CaseParticle = 1,
    TopicParticle = 2,
    ConjParticle = 3,
    Aux = 4,
    Noun = 5,
    SahenNoun = 6,
    FormalNoun = 7,
    TempNoun = 8,
    Pronoun = 9,
    Verb = 10,
    VerbRenyou = 11,
    Adj = 12,
    Adv = 13,
    Adnominal = 14,
    Conjunction = 15,
    Prefix = 16,
    Suffix = 17,
    Counter = 18,
    Numeral = 19,
    Place = 20,
    Country = 21,
    Person = 22,
    Proper = 23,
    Symbol = 24,
    AuxVerb = 25,
    Interjection = 26,
    CaseParticleGa = 27,
    CaseParticleWo = 28,
    CaseParticleNi = 29,
    AuxNeg = 30,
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

    #[inline]
    pub const fn is_particle(self) -> bool {
        matches!(
            self,
            Self::OtherParticle | Self::CaseParticle | Self::TopicParticle | Self::ConjParticle
        )
    }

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

    #[inline]
    pub const fn is_proper_noun(self) -> bool {
        matches!(self, Self::Place | Self::Country | Self::Person | Self::Proper)
    }

    #[inline]
    pub const fn is_common_noun(self) -> bool {
        matches!(
            self,
            Self::Noun | Self::SahenNoun | Self::FormalNoun | Self::TempNoun
        )
    }

    #[inline]
    pub const fn is_clause_boundary(self) -> bool {
        matches!(self, Self::Symbol | Self::Conjunction)
    }

    #[inline]
    pub const fn is_strict_predicate(self) -> bool {
        matches!(self, Self::Verb | Self::VerbRenyou | Self::Adj)
    }

    #[inline]
    pub const fn is_verb_or_aux(self) -> bool {
        matches!(self, Self::Verb | Self::VerbRenyou | Self::Aux | Self::AuxVerb)
    }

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
    pub const ATTR_PREFER_KANA: u8 = 1 << 6;
    pub const ATTR_USER_LEARNED: u8 = 1 << 7;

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
}

/// `span_dict.db`（Schema v5）の読み候補 1 件を表す軽量構造体。
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SpanCandidateRow {
    pub surface: String,
    pub base_form: String,
    pub priority: u64,
    pub role_flag: u8,
    pub role_mask: u64,
}

/// JS 側 SQLite（`sql.js` / SQLite WASM / IndexedDB）から `span_dict.db` を参照するためのアダプタトレイト。
pub trait SpanDictStore {
    fn lookup_reading_log_prob(&self, reading: &str) -> Option<f64>;
    fn lookup_candidates(&self, reading: &str) -> Vec<SpanCandidateRow>;
}

/// JS 側 SQLite（`reranker_dict.db`）から共起・ユニグラム頻度を参照するためのアダプタトレイト。
pub trait RerankerDictStore {
    fn total_tokens(&self) -> f64;
    fn word_count(&self, word: &str) -> f64;
    fn cooc_count(&self, left: &str, right: &str) -> f64;
}
