//! ChromeOS 向け 3 段階日本語 IME エンジンの WebAssembly (wasm-bindgen) バインディング。
//!
//! ## 提供 API
//! - **`KanaSegmenterWasm`**: Stage (1) かな分割（1D-CNN INT8, `BCNV` v2）単体推論ラッパー
//! - **`SpanExpandEngineWasm`**: Stage (1)〜(3) 統合変換エンジン
//!   - JS 側 SQLite（`sql.js` / SQLite WASM / IndexedDB）を `js_sys::Function` コールバックで接続
//!   - Stage (1) かな分割 (`KanaSegmenter`) → Stage (2) 表記ゆれ展開 (`span_dict.db`) → Stage (3) PPMI リランキング + Rewriter (`rewriter.rs` / `numeral.rs`)

use std::collections::HashMap;
use std::io::Cursor;

use js_sys::Function;
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[path = "../../src/kana_seg.rs"]
pub mod kana_seg;
#[path = "../../src/models.rs"]
pub mod models;
#[path = "../../src/numeral.rs"]
pub mod numeral;
#[path = "../../src/ppmi.rs"]
pub mod ppmi;
#[path = "../../src/rewriter.rs"]
pub mod rewriter;
pub mod span_dict;
pub mod sqlite_dict;

use kana_seg::{BSEG_NUM_LABELS, KanaSegmenter};
use models::{ConversionResult, ConversionSegment};
use span_dict::{RerankerDictStore, RoleFlag, SpanCandidateRow, SpanDictStore};
use sqlite_dict::DecoderStyleRules;

/// Stage (1) 推論結果（1 文字ごとの BMES 対数確率と、任意で `BaseRole` 対数確率）。
#[derive(Debug, Clone, Serialize)]
pub struct CharScoresOutput {
    /// 各文字の BMES (`[B, M, E, S]`) 対数確率
    pub bmes: Vec<[f32; BSEG_NUM_LABELS]>,
    /// 各文字の `BaseRole` 対数確率（フラット配列 `[char_idx * num_roles + role_idx]`）
    pub roles: Option<Vec<f32>>,
}

/// 変換結果の 1 セグメント出力（JSON シリアライズ用）。
#[derive(Debug, Clone, Serialize)]
pub struct SegmentOutput {
    pub reading: String,
    pub surface: String,
    pub priority: u64,
    pub role_flag: u8,
    pub is_unk: bool,
}

/// 変換結果の 1 候補パス出力（JSON シリアライズ用）。
#[derive(Debug, Clone, Serialize)]
pub struct ConversionOutput {
    pub text: String,
    pub total_cost: i64,
    pub segments: Vec<SegmentOutput>,
}

/// ChromeOS / ブラウザから呼び出す Stage (1) かな分割モデルラッパー。
#[wasm_bindgen]
pub struct KanaSegmenterWasm {
    inner: KanaSegmenter,
}

#[wasm_bindgen]
impl KanaSegmenterWasm {
    /// `kana_seg_v3_conv1d.bin` (`BCNV` v2 形式) のバイト配列からモデルを読み込む。
    #[wasm_bindgen(constructor)]
    pub fn from_bytes(bytes: &[u8]) -> Result<KanaSegmenterWasm, JsValue> {
        let mut cursor = Cursor::new(bytes);
        let inner = KanaSegmenter::read_from(&mut cursor)
            .map_err(|e| JsValue::from_str(&format!("Failed to load KanaSegmenter: {e:#}")))?;
        Ok(Self { inner })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    pub fn embed_dim(&self) -> usize {
        self.inner.embed_dim()
    }

    pub fn hidden_dim(&self) -> usize {
        self.inner.hidden_dim()
    }

    pub fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    pub fn has_role_head(&self) -> bool {
        self.inner.has_role_head()
    }

    pub fn num_roles(&self) -> usize {
        self.inner.num_roles()
    }

    /// 入力ひらがな列の各文字に対する BMES 対数確率を JSON 文字列で返す。
    pub fn score_chars_json(&self, input: &str) -> Result<String, JsValue> {
        let bmes = self.inner.score_chars(input);
        serde_json::to_string(&bmes)
            .map_err(|e| JsValue::from_str(&format!("JSON serialization failed: {e}")))
    }

    /// 入力ひらがな列の各文字に対する BMES および `BaseRole` 対数確率を JSON 文字列で返す。
    pub fn score_chars_with_roles_json(&self, input: &str) -> Result<String, JsValue> {
        let (bmes, roles) = self.inner.score_chars_with_roles(input);
        let out = CharScoresOutput { bmes, roles };
        serde_json::to_string(&out)
            .map_err(|e| JsValue::from_str(&format!("JSON serialization failed: {e}")))
    }
}

/// JS 側コールバックを `SpanDictStore` / `RerankerDictStore` に適合させるアダプタ。
struct JsDictAdapter {
    lookup_reading_log_prob: Function,
    lookup_candidates_json: Function,
    total_tokens_fn: Function,
    word_count_fn: Function,
    cooc_count_fn: Function,
}

impl SpanDictStore for JsDictAdapter {
    fn lookup_reading_log_prob(&self, reading: &str) -> Option<f64> {
        let arg = JsValue::from_str(reading);
        let val = self.lookup_reading_log_prob.call1(&JsValue::NULL, &arg).ok()?;
        if val.is_null() || val.is_undefined() {
            None
        } else {
            val.as_f64()
        }
    }

    fn lookup_candidates(&self, reading: &str) -> Vec<SpanCandidateRow> {
        let arg = JsValue::from_str(reading);
        let Ok(val) = self.lookup_candidates_json.call1(&JsValue::NULL, &arg) else {
            return Vec::new();
        };
        let Some(json_str) = val.as_string() else {
            return Vec::new();
        };
        serde_json::from_str(&json_str).unwrap_or_default()
    }
}

impl RerankerDictStore for JsDictAdapter {
    fn total_tokens(&self) -> f64 {
        self.total_tokens_fn
            .call0(&JsValue::NULL)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    }

    fn word_count(&self, word: &str) -> f64 {
        let arg = JsValue::from_str(word);
        self.word_count_fn
            .call1(&JsValue::NULL, &arg)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    }

    fn cooc_count(&self, left: &str, right: &str) -> f64 {
        let l = JsValue::from_str(left);
        let r = JsValue::from_str(right);
        self.cooc_count_fn
            .call2(&JsValue::NULL, &l, &r)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    }
}

/// Stage (1)〜(3) 統合変換エンジン（JS 側 SQLite コールバック接続版）。
#[wasm_bindgen]
pub struct SpanExpandEngineWasm {
    segmenter: KanaSegmenter,
    adapter: JsDictAdapter,
    rules: DecoderStyleRules,
    unigram_weight: f64,
    span_penalty: f64,
    context_window: usize,
    path_ppmi_weight: f64,
    rank_penalty: f64,
    max_rerank_candidates: usize,
}

#[wasm_bindgen]
impl SpanExpandEngineWasm {
    /// モデルバイナリと JS 側 SQLite (`sql.js` / SQLite WASM / IndexedDB) コールバックで初期化する。
    #[wasm_bindgen(constructor)]
    pub fn new(
        model_bytes: &[u8],
        lookup_reading_log_prob: Function,
        lookup_candidates_json: Function,
        total_tokens: Function,
        word_count: Function,
        cooc_count: Function,
    ) -> Result<SpanExpandEngineWasm, JsValue> {
        let mut cursor = Cursor::new(model_bytes);
        let segmenter = KanaSegmenter::read_from(&mut cursor)
            .map_err(|e| JsValue::from_str(&format!("Failed to load KanaSegmenter: {e:#}")))?;
        Ok(Self {
            segmenter,
            adapter: JsDictAdapter {
                lookup_reading_log_prob,
                lookup_candidates_json,
                total_tokens_fn: total_tokens,
                word_count_fn: word_count,
                cooc_count_fn: cooc_count,
            },
            rules: DecoderStyleRules::default(),
            unigram_weight: 0.85,
            span_penalty: -1.2,
            context_window: 6,
            path_ppmi_weight: 3.0,
            rank_penalty: 0.0,
            max_rerank_candidates: 16,
        })
    }

    /// 変換エンジンの主要パラメーターを動的に更新する。
    pub fn set_params(
        &mut self,
        unigram_weight: f64,
        span_penalty: f64,
        context_window: usize,
        path_ppmi_weight: f64,
        rank_penalty: f64,
        max_rerank_candidates: usize,
    ) {
        if unigram_weight.is_finite() {
            self.unigram_weight = unigram_weight;
        }
        if span_penalty.is_finite() {
            self.span_penalty = span_penalty;
        }
        self.context_window = context_window.max(1).min(32);
        if path_ppmi_weight.is_finite() {
            self.path_ppmi_weight = path_ppmi_weight;
        }
        if rank_penalty.is_finite() {
            self.rank_penalty = rank_penalty;
        }
        self.max_rerank_candidates = max_rerank_candidates.max(1).min(64);
    }

    /// Stage (1) かな分割 → Stage (2) 表記ゆれ展開 → Stage (3) PPMI リランキング & Rewriter を実行し、
    /// 変換候補リストを JSON 文字列で返す。
    pub fn convert_json(
        &self,
        input: &str,
        left_context: Option<String>,
        n_best: usize,
    ) -> Result<String, JsValue> {
        let n_best = n_best.max(1);
        let chars: Vec<char> = input.chars().collect();
        if chars.is_empty() {
            return Ok("[]".to_string());
        }

        // Stage (1): かな分割 N-best スパン列を取得（src/span_dict.rs と同一のデフォルト重み）
        let (log_probs, _role_log_probs) = self.segmenter.score_chars_with_roles(input);
        let spans_nbest = KanaSegmenter::decode_spans_from_log_probs(
            input,
            &log_probs,
            16,
            n_best,
            1.0,                 // bilstm_weight
            self.unigram_weight, // unigram_weight
            self.span_penalty,   // span_penalty
            |reading| self.adapter.lookup_reading_log_prob(reading),
        );

        let mut results: Vec<ConversionResult> = Vec::with_capacity(spans_nbest.len());

        let context_window = self.context_window;
        let path_ppmi_weight = self.path_ppmi_weight;
        let rank_penalty = self.rank_penalty;
        const PRIORITY_GAP_WEIGHT: f64 = 1.0;
        let max_rerank_candidates = self.max_rerank_candidates;

        // Stage (2) + Stage (3) 事前計算済み rerank_scores によるリランキング
        for (spans, span_score) in spans_nbest {
            let mut segments: Vec<ConversionSegment> = Vec::with_capacity(spans.len());
            let mut prev_keys: Vec<String> = Vec::with_capacity(context_window + 1);
            if let Some(ref ctx) = left_context {
                let cleaned = ctx.replace('\0', "");
                if !cleaned.is_empty() {
                    prev_keys.push(cleaned);
                }
            }
            let mut total_cost: i64 = (span_score * 1000.0).round() as i64;

            for (start, end) in spans {
                let reading: String = chars[start..end].iter().collect();
                let rows = self.adapter.lookup_candidates(&reading);
                let is_unk = rows.is_empty();

                let (candidates, candidate_base_forms, candidate_roles, rep_role) = if is_unk {
                    (
                        vec![(reading.clone(), 0u64)],
                        HashMap::new(),
                        HashMap::new(),
                        RoleFlag::default(),
                    )
                } else {
                    let mut cands: Vec<(String, u64)> = Vec::with_capacity(rows.len());
                    let mut base_forms = HashMap::new();
                    let mut roles = HashMap::new();
                    let rep = RoleFlag::from_u8(rows[0].role_flag);
                    let top_row_prio = rows[0].priority as f64;
                    let win_start = prev_keys.len().saturating_sub(context_window);

                    for (rank, row) in rows.into_iter().enumerate() {
                        let base_prio = row.priority as f64;
                        let mut score = base_prio;
                        if rank < max_rerank_candidates {
                            let key = if row.base_form.is_empty() {
                                row.surface.as_str()
                            } else {
                                row.base_form.as_str()
                            };
                            let mut ctx_sum = 0.0;
                            for prev in &prev_keys[win_start..] {
                                let rerank_score = self.adapter.cooc_count(prev, key);
                                if rerank_score != 0.0 {
                                    ctx_sum += rerank_score;
                                }
                            }
                            if ctx_sum != 0.0 {
                                let prio_gap = (top_row_prio - base_prio).max(0.0);
                                score += ctx_sum * path_ppmi_weight
                                    - prio_gap * PRIORITY_GAP_WEIGHT
                                    - (rank as f64) * rank_penalty;
                            }
                        }
                        if !row.base_form.is_empty() && row.base_form != row.surface {
                            base_forms.insert(row.surface.clone(), row.base_form);
                        }
                        roles.insert(row.surface.clone(), row.role_flag);
                        cands.push((row.surface, score.round().max(0.0) as u64));
                    }

                    cands.sort_by(|a, b| b.1.cmp(&a.1));
                    (cands, base_forms, roles, rep)
                };

                let top_key = candidates
                    .first()
                    .map(|(s, _)| {
                        candidate_base_forms
                            .get(s)
                            .filter(|b| !b.is_empty())
                            .map(String::as_str)
                            .unwrap_or(s.as_str())
                            .to_string()
                    })
                    .unwrap_or_else(|| reading.clone());
                let top_prio = candidates.first().map(|(_, p)| *p).unwrap_or(0) as i64;
                total_cost -= top_prio;
                prev_keys.push(top_key);

                segments.push(ConversionSegment {
                    reading,
                    role: rep_role,
                    emit_cost: 0,
                    conn_cost: 0,
                    candidates,
                    candidate_base_forms,
                    candidate_roles,
                    is_unk,
                });
            }

            results.push(ConversionResult {
                segments,
                eos_conn_cost: 0,
                total_cost,
            });
        }

        // Stage (3) 後処理: 数詞・同音インターリーブ・記号/カタカナ Rewriter
        let results = rewriter::apply_rewriters(input, results, n_best, &self.rules);
        let outputs: Vec<ConversionOutput> = results
            .into_iter()
            .map(|r| {
                let text = r.top_conversion();
                let total_cost = r.total_cost;
                let segments = r
                    .segments
                    .into_iter()
                    .map(|seg| {
                        let (surface, priority) = seg
                            .candidates
                            .first()
                            .cloned()
                            .unwrap_or_else(|| (seg.reading.clone(), 0));
                        SegmentOutput {
                            reading: seg.reading,
                            surface,
                            priority,
                            role_flag: seg.role.as_u8(),
                            is_unk: seg.is_unk,
                        }
                    })
                    .collect();
                ConversionOutput {
                    text,
                    total_cost,
                    segments,
                }
            })
            .collect();
        serde_json::to_string(&outputs)
            .map_err(|e| JsValue::from_str(&format!("JSON serialization failed: {e}")))
    }
}
