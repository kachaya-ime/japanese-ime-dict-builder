//! WASM 用の `DecoderStyleRules` 設定構造体（`src/sqlite_dict.rs` 互換）。

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecoderStyleRules {
    pub verb_style_by_context: VerbStyleByContextConfig,
    pub ascii_numeral_injection: AsciiNumeralInjectionConfig,
    pub top1_variant_interleave: Top1VariantInterleaveConfig,
    pub number_rewriter: NumberRewriterConfig,
    pub transliteration_rewriter: TransliterationRewriterConfig,
    pub symbol_rewriter: SymbolRewriterConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NumberRewriterConfig {
    pub enabled: bool,
    pub max_extra_candidates: usize,
}

impl Default for NumberRewriterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_extra_candidates: 3,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TransliterationRewriterConfig {
    pub enabled: bool,
    pub max_input_chars: usize,
}

impl Default for TransliterationRewriterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_input_chars: 32,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SymbolRewriterConfig {
    pub enabled: bool,
    pub entries: HashMap<String, Vec<String>>,
}

impl Default for SymbolRewriterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            entries: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VerbStyleByContextConfig {
    pub target_pos_prefix: String,
    pub main_verb_kanji_any_case: Vec<String>,
    pub main_verb_kanji_non_wo: Vec<String>,
    pub aux_verb_hiragana_after_te: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AsciiNumeralInjectionConfig {
    pub enabled: bool,
    pub emit_cost: i32,
}

impl Default for AsciiNumeralInjectionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            emit_cost: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Top1VariantInterleaveConfig {
    pub max_variants: usize,
    pub include_pair_swaps: bool,
    pub include_third_candidate: bool,
}

impl Default for Top1VariantInterleaveConfig {
    fn default() -> Self {
        Self {
            max_variants: 4,
            include_pair_swaps: true,
            include_third_candidate: true,
        }
    }
}
