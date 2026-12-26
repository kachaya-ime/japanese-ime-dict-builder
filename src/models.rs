//! 変換エンジン全体で共有するセグメント・変換結果データ型。

use std::collections::HashMap;

use crate::span_dict::RoleFlag;

/// 辞書候補の `priority` 上限（PPMI スケールと直接加算可能、ユーザー学習タイムスタンプは `> MAX_DICT_PRIORITY`）。
pub const MAX_DICT_PRIORITY: u64 = 10_000;

/// 変換結果パス上の 1 セグメント（スパン）。
#[derive(Debug, Clone)]
pub struct ConversionSegment {
    pub reading: String,
    /// セグメント代表ロール（1 バイト `RoleFlag`）
    pub role: RoleFlag,
    pub emit_cost: i32,
    pub conn_cost: i32,
    pub candidates: Vec<(String, u64)>,
    /// `surface -> dictionary_form` mapping for inflected candidates (`surface != base_form`).
    pub candidate_base_forms: HashMap<String, String>,
    /// Per-candidate 1-byte `RoleFlag` (`surface -> role_flag`) used by SpanExpandEngine.
    pub candidate_roles: HashMap<String, u8>,
    pub is_unk: bool,
}

impl ConversionSegment {
    /// 指定候補の `RoleFlag` を返す（未登録時はセグメント代表 `role` を返す）。
    #[inline]
    pub fn role_for(&self, surface: &str) -> RoleFlag {
        self.candidate_roles
            .get(surface)
            .copied()
            .map(RoleFlag::from_u8)
            .unwrap_or(self.role)
    }

    pub fn top_surface(&self) -> &str {
        self.candidates
            .first()
            .map(|(s, _)| s.as_str())
            .unwrap_or(self.reading.as_str())
    }

    pub fn ppmi_key_for<'a>(&'a self, surface: &'a str) -> &'a str {
        self.candidate_base_forms
            .get(surface)
            .filter(|b| !b.is_empty())
            .map(String::as_str)
            .unwrap_or(surface)
    }

    pub fn top_ppmi_key(&self) -> &str {
        self.ppmi_key_for(self.top_surface())
    }
}

/// 1 つの変換候補パス（セグメント列＋総スコア）。
#[derive(Debug, Clone)]
pub struct ConversionResult {
    pub segments: Vec<ConversionSegment>,
    pub eos_conn_cost: i32,
    pub total_cost: i64,
}

impl ConversionResult {
    pub fn top_conversion(&self) -> String {
        let mut out = String::new();
        for seg in &self.segments {
            out.push_str(seg.top_surface());
        }
        out
    }

    pub fn reading_segmentation(&self) -> String {
        self.segments
            .iter()
            .map(|s| s.reading.as_str())
            .collect::<Vec<_>>()
            .join(" / ")
    }
}
