//! AJIMEE-Bench (`JWTD_v2/v1/evaluation_items.json`) を使って
//! 3 段階 IME エンジン（`BilstmSegmenter` + `SpanExpandEngine` + `PpmiReranker`）の
//! かな漢字変換精度を評価する CLI ツール。
//!
//! 評価指標は AJIMEE-Bench 公式 `utils.py` と同一の定義を使用する:
//! - Accuracy@1: 出力が `expected_output` のいずれかと完全一致した割合
//! - MinCER: `min_{ref in expected_output} (Levenshtein(ref, hyp) / len_chars(ref))` の平均

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde_json::Value;

use japanese_ime_dict_builder::kana_seg::KanaSegmenter;
use japanese_ime_dict_builder::models::{ConversionResult, ConversionSegment};
use japanese_ime_dict_builder::span_dict::SpanExpandEngine;
use japanese_ime_dict_builder::sqlite_dict::PpmiReranker;

const DEFAULT_KANA_SEG: &str = "artifacts/kana_seg_v3_conv1d.bin";
const DEFAULT_SPAN_DICT: &str = "artifacts/span_dict.db";
const DEFAULT_RERANKER_DB: &str = "artifacts/reranker_dict.db";
const DEFAULT_BENCH: &str = "downloads/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json";

#[derive(Parser, Debug, Clone)]
#[command(name = "ajimee-bench", version, about)]
struct Cli {
    /// 評価データファイル（AJIMEE-Bench JSON または eval/benchmark.tsv 形式）
    #[arg(short = 'f', long, default_value = DEFAULT_BENCH)]
    bench_file: PathBuf,

    /// Stage (1) かな分割 1D-CNN INT8 バイナリ
    #[arg(long = "kana-seg", alias = "bilstm-seg", value_name = "BIN", default_value = DEFAULT_KANA_SEG)]
    kana_seg: PathBuf,

    /// Stage (2) 表記ゆれグループ辞書 DB（span_dict.db, Schema v5）
    #[arg(long = "span-dict", value_name = "DB", default_value = DEFAULT_SPAN_DICT)]
    span_dict: PathBuf,

    /// Stage (3) 外部 PPMI リランカー用 SQLite DB（指定時のみ PPMI リランキングを有効化）
    #[arg(long = "reranker-db", value_name = "DB")]
    reranker_db: Option<PathBuf>,

    /// Stage (1) 読みユニグラム対数確率の重み（既定: 0.85）
    #[arg(long = "span-unigram-weight", default_value_t = 0.85)]
    span_unigram_weight: f64,

    /// Stage (1) 1スパンあたりのペナルティ（既定: -1.2）
    #[arg(long = "span-penalty", default_value_t = -1.2, allow_hyphen_values = true)]
    span_penalty: f64,

    /// Stage (1) スコアを PPMI パス間コストへ変換するスケール係数（既定: 1000.0）
    #[arg(long = "span-cost-scale", default_value_t = 1000.0)]
    span_cost_scale: f64,

    /// Stage (1) BSEG v2 の BaseRole 対数確率を候補 priority へ反映する重み（既定: 75.0）
    #[arg(long = "span-role-weight", default_value_t = 75.0)]
    span_role_weight: f64,

    /// PPMI なし (BASE) vs あり (PPMI) を並べて比較する（--reranker-db 省略時は既定の 3 ソース DB を使用）
    #[arg(long = "compare-reranker")]
    compare_reranker: bool,

    /// PPMI リランカーの内容語ベース参照ウィンドウ幅（既定: 2）
    #[arg(long = "ppmi-window", default_value_t = 2)]
    ppmi_window: usize,

    /// パス間リランキング時の PPMI 重み（既定: 3）
    #[arg(long = "path-ppmi-weight", default_value_t = 3)]
    path_ppmi_weight: i64,

    /// 有向格フレーム共起の重み（既定: 3）
    #[arg(long = "case-frame-weight", default_value_t = 3)]
    case_frame_weight: i64,

    /// 有向隣接バイグラムの重み（既定: 1）
    #[arg(long = "bigram-weight", default_value_t = 1)]
    bigram_weight: i64,

    /// セグメント内順位ペナルティ（既定: 100）
    #[arg(long = "rank-penalty", default_value_t = 100)]
    rank_penalty: i64,

    /// priority 重み（1 = PPMI 直接加算、0 = 従来順位ペナルティ、既定: 1）
    #[arg(long = "priority-gap-weight", default_value_t = 1)]
    priority_gap_weight: i64,

    /// パス内表記ビーム探索のビーム幅（0/1 = 従来 2-pass 貪欲法、>= 2 = ビーム探索、既定: 4）
    #[arg(long = "surface-beam-width", default_value_t = 4)]
    surface_beam_width: usize,

    /// パス間リランキング時の選択表記 priority ギャップペナルティ重み（0 = 無効）
    #[arg(long = "path-priority-weight", default_value_t = 0)]
    path_priority_weight: i64,

    /// PPMI 昇格対象とする最小 priority 閾値（0 = 無制限）
    #[arg(long = "min-rerank-priority", default_value_t = 0)]
    min_rerank_priority: u64,

    /// 隣接 BaseRole (N×N) 遷移 PMI テーブルの重み（100 = x1.0、0 = 無効、既定: 40）
    #[arg(long = "role-trans-weight", default_value_t = 40)]
    role_trans_weight: i64,

    /// パス間リランキング時の隣接 BaseRole 遷移 PMI 重み（100 = x1.0、0 = 無効、既定: 0）
    #[arg(long = "path-role-trans-weight", default_value_t = 0)]
    path_role_trans_weight: i64,

    /// 左文脈の長距離トピック共起の重み（100 = x1.0、0 = 無効、既定: 100）
    #[arg(long = "left-topic-weight", default_value_t = 100)]
    left_topic_weight: i64,

    /// デコード時の N-best 候補数（パス間リランキングにも影響）
    #[arg(short = 'n', long, default_value_t = 4)]
    n_best: usize,

    /// context_text（左文脈）から Sudachi を使わず reranker DB 語彙のみで左文脈を抽出し、リランカーへ渡す（既定: 有効）
    #[arg(long, default_value_t = true)]
    use_context: bool,

    /// PPMI あり同士で左文脈なし vs 左文脈ありを比較する（Sudachi 不使用・実機同等条件）
    #[arg(long)]
    compare_context: bool,

    /// 不一致サンプルの表示件数（0 で非表示）
    #[arg(long, default_value_t = 10)]
    show_errors: usize,

    /// 並列評価スレッド数（既定: 1、大規模評価時は 8〜12 推奨）
    #[arg(short = 'j', long, default_value_t = 1)]
    jobs: usize,

    /// Stage (3) リランキングパラメータの自動グリッド探索を実行する
    #[arg(long = "grid-search")]
    grid_search: bool,

    /// 特定インデックスのサンプル（例: --debug-sample 1591）のデコード・PPMIルックアップ詳細ログを出力
    #[arg(long = "debug-sample")]
    debug_sample: Option<String>,

    /// Top 6~10 位に埋もれている正解サンプル（Hit@10 但し Not Hit@5）のスコア差分析表示件数（0 で非表示）
    #[arg(long = "show-rank-gap", default_value_t = 0)]
    show_rank_gap: usize,
}

#[derive(Clone, Debug)]
struct RankGapItem {
    index: String,
    input_katakana: String,
    context_text: String,
    expected_output: String,
    top1_conv: String,
    top1_score: f64,
    correct_rank: usize,
    correct_conv: String,
    correct_score: f64,
}

struct EvalItem {
    index: String,
    context_text: String,
    input_katakana: String,
    expected_outputs: Vec<String>,
}

#[derive(Default, Clone)]
struct Metrics {
    total: usize,
    exact: usize,
    hit_at_5: usize,
    hit_at_10: usize,
    cand_oracle: usize,
    cer_sum: f64,
    elapsed_ms_sum: f64,
    elapsed_ms_list: Vec<f64>,
}

impl Metrics {
    fn add(
        &mut self,
        exact: bool,
        hit_at_5: bool,
        hit_at_10: bool,
        cand_oracle: bool,
        cer: f64,
        elapsed_ms: f64,
    ) {
        self.total += 1;
        if exact {
            self.exact += 1;
        }
        if hit_at_5 {
            self.hit_at_5 += 1;
        }
        if hit_at_10 {
            self.hit_at_10 += 1;
        }
        if cand_oracle {
            self.cand_oracle += 1;
        }
        self.cer_sum += cer;
        self.elapsed_ms_sum += elapsed_ms;
        self.elapsed_ms_list.push(elapsed_ms);
    }

    fn acc(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.exact as f64 / self.total as f64
        }
    }

    fn acc_at_5(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.hit_at_5 as f64 / self.total as f64
        }
    }

    fn acc_at_10(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.hit_at_10 as f64 / self.total as f64
        }
    }

    fn acc_cand_oracle(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.cand_oracle as f64 / self.total as f64
        }
    }

    fn avg_cer(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.cer_sum / self.total as f64
        }
    }

    fn avg_ms(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.elapsed_ms_sum / self.total as f64
        }
    }

    fn percentile_ms(&self, p: f64) -> f64 {
        if self.elapsed_ms_list.is_empty() {
            return 0.0;
        }
        let mut sorted = self.elapsed_ms_list.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    fn p50_ms(&self) -> f64 {
        self.percentile_ms(0.50)
    }

    fn p95_ms(&self) -> f64 {
        self.percentile_ms(0.95)
    }

    fn p99_ms(&self) -> f64 {
        self.percentile_ms(0.99)
    }
}

struct EvalSummary {
    overall: Metrics,
    no_context: Metrics,
    with_context: Metrics,
    predictions: Vec<(String, bool, f64)>, // (hypothesis, exact, min_cer)
    rank_gaps: Vec<RankGapItem>,
}

fn load_eval_items_tsv<R: BufRead>(reader: R) -> Result<Vec<EvalItem>> {
    let mut items = Vec::new();
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line_no = line_idx + 1;
        let raw = line_res?;
        let trimmed = raw.trim_end_matches(['\r', '\n']);
        let trimmed = if line_no == 1 {
            trimmed.strip_prefix('\u{feff}').unwrap_or(trimmed)
        } else {
            trimmed
        };
        if trimmed.trim().is_empty() || trimmed.trim_start().starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        let (context_text, input, expected_raw) = match cols.as_slice() {
            [inp, exp] => ("", *inp, *exp),
            [ctx, inp, exp] => (*ctx, *inp, *exp),
            _ => bail!("TSV {line_no}行目の列数が不正です（2列または3列が必要）: {trimmed}"),
        };
        let input = input.trim();
        if input.is_empty() {
            bail!("TSV {line_no}行目の入力が空です");
        }
        let expected_outputs: Vec<String> = expected_raw
            .split('|')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if expected_outputs.is_empty() {
            bail!("TSV {line_no}行目の期待出力が空です");
        }
        items.push(EvalItem {
            index: (items.len() + 1).to_string(),
            context_text: context_text.trim().to_string(),
            input_katakana: input.to_string(),
            expected_outputs,
        });
    }
    Ok(items)
}

fn load_eval_items(path: &PathBuf) -> Result<Vec<EvalItem>> {
    let file = File::open(path)
        .with_context(|| format!("ベンチマークファイルを開けませんでした: {}", path.display()))?;
    let is_tsv = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("tsv") || e.eq_ignore_ascii_case("txt"));
    if is_tsv {
        return load_eval_items_tsv(BufReader::new(file));
    }
    let root: Value = serde_json::from_reader(BufReader::new(file))
        .with_context(|| format!("JSON のパースに失敗しました: {}", path.display()))?;
    let arr = root
        .as_array()
        .context("evaluation_items.json のルートは配列である必要があります")?;

    let mut items = Vec::with_capacity(arr.len());
    for (i, obj) in arr.iter().enumerate() {
        let index = obj
            .get("index")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| i.to_string());
        let context_text = obj
            .get("context_text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let input_katakana = obj
            .get("input")
            .and_then(Value::as_str)
            .with_context(|| format!("item[{i}] に input がありません"))?
            .to_string();
        let expected_arr = obj
            .get("expected_output")
            .and_then(Value::as_array)
            .with_context(|| format!("item[{i}] に expected_output がありません"))?;
        let mut expected_outputs = Vec::with_capacity(expected_arr.len());
        for v in expected_arr {
            if let Some(s) = v.as_str() {
                expected_outputs.push(s.to_string());
            }
        }
        if expected_outputs.is_empty() {
            bail!("item[{i}] の expected_output が空です");
        }
        items.push(EvalItem {
            index,
            context_text,
            input_katakana,
            expected_outputs,
        });
    }
    Ok(items)
}

/// カタカナ（ァ..ヴ）をひらがな（ぁ..ゔ）へ変換する。`ヵ`/`ヶ`・長音・記号・英数字はそのまま保持する。
fn katakana_to_hiragana(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let code = c as u32;
        if (0x30A1..=0x30F4).contains(&code) {
            if let Some(h) = char::from_u32(code - 0x60) {
                out.push(h);
                continue;
            }
        }
        out.push(c);
    }
    out
}

fn can_form_reference(res: &ConversionResult, target: &str) -> bool {
    fn dfs(segs: &[ConversionSegment], idx: usize, rem: &str) -> bool {
        if idx == segs.len() {
            return rem.is_empty();
        }
        let seg = &segs[idx];
        if seg.candidates.is_empty() {
            if let Some(rest) = rem.strip_prefix(&seg.reading) {
                return dfs(segs, idx + 1, rest);
            }
            return false;
        }
        for (surf, _) in &seg.candidates {
            if let Some(rest) = rem.strip_prefix(surf.as_str()) {
                if dfs(segs, idx + 1, rest) {
                    return true;
                }
            }
        }
        false
    }
    dfs(&res.segments, 0, target)
}

fn levenshtein_chars(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let n = a_chars.len();
    let m = b_chars.len();
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }

    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];

    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

fn calculate_cer(reference: &str, hypothesis: &str) -> f64 {
    let ref_len = reference.chars().count();
    if ref_len == 0 {
        return f64::INFINITY;
    }
    levenshtein_chars(reference, hypothesis) as f64 / ref_len as f64
}

fn calculate_min_cer(references: &[String], hypothesis: &str) -> f64 {
    references
        .iter()
        .map(|r| calculate_cer(r, hypothesis))
        .fold(f64::INFINITY, f64::min)
}

fn calculate_accuracy_at1(references: &[String], hypothesis: &str) -> bool {
    references.iter().any(|r| r == hypothesis)
}

fn evaluate(
    cli: &Cli,
    span_engine: &SpanExpandEngine,
    kana_seg: &KanaSegmenter,
    items: &[EvalItem],
    n_best: usize,
    ppmi_window: usize,
    use_context: bool,
) -> Result<EvalSummary> {
    let mut overall = Metrics::default();
    let mut no_context = Metrics::default();
    let mut with_context = Metrics::default();
    let mut predictions = Vec::with_capacity(items.len());
    let mut rank_gaps = Vec::new();

    for item in items {
        let hira = katakana_to_hiragana(&item.input_katakana);
        let left_ctx = if use_context {
            span_engine.extract_left_context(&item.context_text, ppmi_window.max(16))
        } else {
            Vec::new()
        };
        let started = Instant::now();
        let nbest_paths = span_engine.decode(kana_seg, &hira, n_best, &left_ctx)?;

        if cli.debug_sample.as_deref() == Some(item.index.as_str()) {
            println!("\n=== デバッグ詳細 [idx={}] 入力: {} (左文脈: {}) ===", item.index, item.input_katakana, item.context_text);
            println!("  抽出された左文脈トークン: {:?}", left_ctx);
            println!("  期待出力 (expected): {:?}", item.expected_outputs);
            println!("  生成された N-best パス ({}) 件:", nbest_paths.len());
            for (p_idx, path) in nbest_paths.iter().take(10).enumerate() {
                let conv = path.top_conversion();
                let is_exp = item.expected_outputs.iter().any(|e| e == &conv);
                println!("    [{:2}] cost={:6} {} | {}", p_idx + 1, path.total_cost, if is_exp { "★正解★" } else { "      " }, conv);
                for (s_idx, seg) in path.segments.iter().enumerate() {
                    let top_cand = seg.candidates.first().map(|c| (c.0.as_str(), c.1)).unwrap_or(("", 0));
                    println!("        seg[{}]: reading={} role={:?} top_cand={:?} cands_count={}", s_idx, seg.reading, seg.role, top_cand, seg.candidates.len());
                }
            }
        }
        let hyp = nbest_paths
            .first()
            .map(|r| r.top_conversion())
            .unwrap_or_default();
        let top1_score = nbest_paths.first().map(|r| r.total_cost as f64).unwrap_or(0.0);
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

        let exact = calculate_accuracy_at1(&item.expected_outputs, &hyp);
        let hit_at_5 = exact
            || nbest_paths
                .iter()
                .take(5)
                .any(|r| calculate_accuracy_at1(&item.expected_outputs, &r.top_conversion()));
        let hit_at_10 = hit_at_5
            || nbest_paths
                .iter()
                .take(10)
                .any(|r| calculate_accuracy_at1(&item.expected_outputs, &r.top_conversion()));

        if hit_at_10 && !hit_at_5 {
            if let Some((idx_pos, correct_path)) = nbest_paths.iter().take(10).enumerate().find(|(_, r)| {
                calculate_accuracy_at1(&item.expected_outputs, &r.top_conversion())
            }) {
                rank_gaps.push(RankGapItem {
                    index: item.index.clone(),
                    input_katakana: item.input_katakana.clone(),
                    context_text: item.context_text.clone(),
                    expected_output: item.expected_outputs[0].clone(),
                    top1_conv: hyp.clone(),
                    top1_score,
                    correct_rank: idx_pos + 1,
                    correct_conv: correct_path.top_conversion(),
                    correct_score: correct_path.total_cost as f64,
                });
            }
        }

        let cand_oracle = hit_at_10
            || nbest_paths.iter().take(10).any(|r| {
                item.expected_outputs
                    .iter()
                    .any(|exp| can_form_reference(r, exp))
            });
        let cer = calculate_min_cer(&item.expected_outputs, &hyp);

        overall.add(exact, hit_at_5, hit_at_10, cand_oracle, cer, elapsed_ms);
        if item.context_text.is_empty() {
            no_context.add(exact, hit_at_5, hit_at_10, cand_oracle, cer, elapsed_ms);
        } else {
            with_context.add(exact, hit_at_5, hit_at_10, cand_oracle, cer, elapsed_ms);
        }
        predictions.push((hyp, exact, cer));
    }

    Ok(EvalSummary {
        overall,
        no_context,
        with_context,
        predictions,
        rank_gaps,
    })
}

fn merge_metrics(dst: &mut Metrics, src: &Metrics) {
    dst.total += src.total;
    dst.exact += src.exact;
    dst.hit_at_5 += src.hit_at_5;
    dst.hit_at_10 += src.hit_at_10;
    dst.cand_oracle += src.cand_oracle;
    dst.cer_sum += src.cer_sum;
    dst.elapsed_ms_sum += src.elapsed_ms_sum;
    dst.elapsed_ms_list.extend_from_slice(&src.elapsed_ms_list);
}

fn open_span_engine_from_cli(
    cli: &Cli,
    reranker_path: Option<&PathBuf>,
) -> Result<(SpanExpandEngine, usize)> {
    let mut se = SpanExpandEngine::open(&cli.span_dict)?
        .with_stage1_weights(
            1.0,
            cli.span_unigram_weight,
            cli.span_penalty,
            cli.span_cost_scale,
        )
        .with_role_weight(cli.span_role_weight);
    let mut num_pairs = 0usize;
    if let Some(ppmi_path) = reranker_path {
        let reranker = PpmiReranker::open(ppmi_path)?
            .with_context_window(cli.ppmi_window)
            .with_path_ppmi_weight(cli.path_ppmi_weight)
            .with_case_frame_weight(cli.case_frame_weight)
            .with_bigram_weight(cli.bigram_weight)
            .with_rank_penalty(cli.rank_penalty)
            .with_priority_gap_weight(cli.priority_gap_weight)
            .with_surface_beam_width(cli.surface_beam_width)
            .with_path_priority_weight(cli.path_priority_weight)
            .with_min_rerank_priority(cli.min_rerank_priority)
            .with_role_trans_weight(cli.role_trans_weight)
            .with_path_role_trans_weight(cli.path_role_trans_weight)
            .with_left_topic_weight(cli.left_topic_weight);
        num_pairs = reranker.num_pairs;
        se.attach_ppmi_reranker(reranker);
    }
    Ok((se, num_pairs))
}

fn evaluate_parallel(
    cli: &Cli,
    items: &[EvalItem],
    reranker_path: Option<&PathBuf>,
    use_context: bool,
) -> Result<(EvalSummary, usize)> {
    let kana_seg_arc = Arc::new(KanaSegmenter::load(&cli.kana_seg)?);
    let jobs = cli.jobs.max(1).min(items.len().max(1));
    if jobs <= 1 {
        let (span_engine, num_pairs) = open_span_engine_from_cli(cli, reranker_path)?;
        let summary = evaluate(
            cli,
            &span_engine,
            &kana_seg_arc,
            items,
            cli.n_best,
            cli.ppmi_window,
            use_context,
        )?;
        return Ok((summary, num_pairs));
    }

    let chunk_size = items.len().div_ceil(jobs);
    let chunks: Vec<&[EvalItem]> = items.chunks(chunk_size).collect();
    let results: Vec<Result<(EvalSummary, usize)>> = std::thread::scope(|s| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| {
                let seg_clone = kana_seg_arc.clone();
                let cli_clone = cli.clone();
                s.spawn(move || {
                    let (span_engine, num_pairs) = open_span_engine_from_cli(&cli_clone, reranker_path)?;
                    let summary = evaluate(
                        &cli_clone,
                        &span_engine,
                        &seg_clone,
                        chunk,
                        cli_clone.n_best,
                        cli_clone.ppmi_window,
                        use_context,
                    )?;
                    Ok((summary, num_pairs))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("worker thread panicked"))
            .collect()
    });

    let mut overall = Metrics::default();
    let mut no_context = Metrics::default();
    let mut with_context = Metrics::default();
    let mut predictions = Vec::with_capacity(items.len());
    let mut rank_gaps = Vec::new();
    let mut num_pairs = 0usize;
    for res in results {
        let (part, np) = res?;
        num_pairs = np;
        merge_metrics(&mut overall, &part.overall);
        merge_metrics(&mut no_context, &part.no_context);
        merge_metrics(&mut with_context, &part.with_context);
        predictions.extend(part.predictions);
        rank_gaps.extend(part.rank_gaps);
    }
    Ok((
        EvalSummary {
            overall,
            no_context,
            with_context,
            predictions,
            rank_gaps,
        },
        num_pairs,
    ))
}

fn print_summary(label: &str, s: &EvalSummary) {
    let p50 = s.overall.p50_ms();
    let p95 = s.overall.p95_ms();
    let p99 = s.overall.p99_ms();
    let p50_status = if p50 <= 6.5 { "OK" } else { "OVER" };
    let p95_status = if p95 <= 33.0 { "OK" } else { "OVER" };
    println!("=== {label} ===");
    println!(
        "  Overall     ({:3}件): Acc@1 = {:6.2}% ({:3}/{:3}) | Acc@5 = {:6.2}% ({:3}) | Acc@10 = {:6.2}% ({:3}) | CandOracle@10 = {:6.2}% ({:3}) | Avg MinCER = {:.4}",
        s.overall.total,
        s.overall.acc() * 100.0,
        s.overall.exact,
        s.overall.total,
        s.overall.acc_at_5() * 100.0,
        s.overall.hit_at_5,
        s.overall.acc_at_10() * 100.0,
        s.overall.hit_at_10,
        s.overall.acc_cand_oracle() * 100.0,
        s.overall.cand_oracle,
        s.overall.avg_cer()
    );
    println!(
        "  Latency (PC): Avg = {:.2}ms | P50 = {:.2}ms [{}] | P95 = {:.2}ms [{}] | P99 = {:.2}ms (PC Proxy Target: P50<=6.5ms, P95<=33.0ms)",
        s.overall.avg_ms(),
        p50,
        p50_status,
        p95,
        p95_status,
        p99
    );
    println!(
        "  No Context  ({:3}件): Acc@1 = {:6.2}% ({:3}/{:3}) | Acc@5 = {:6.2}% ({:3}) | Acc@10 = {:6.2}% ({:3}) | CandOracle@10 = {:6.2}% ({:3}) | Avg MinCER = {:.4}",
        s.no_context.total,
        s.no_context.acc() * 100.0,
        s.no_context.exact,
        s.no_context.total,
        s.no_context.acc_at_5() * 100.0,
        s.no_context.hit_at_5,
        s.no_context.acc_at_10() * 100.0,
        s.no_context.hit_at_10,
        s.no_context.acc_cand_oracle() * 100.0,
        s.no_context.cand_oracle,
        s.no_context.avg_cer()
    );
    println!(
        "  With Context({:3}件): Acc@1 = {:6.2}% ({:3}/{:3}) | Acc@5 = {:6.2}% ({:3}) | Acc@10 = {:6.2}% ({:3}) | CandOracle@10 = {:6.2}% ({:3}) | Avg MinCER = {:.4}",
        s.with_context.total,
        s.with_context.acc() * 100.0,
        s.with_context.exact,
        s.with_context.total,
        s.with_context.acc_at_5() * 100.0,
        s.with_context.hit_at_5,
        s.with_context.acc_at_10() * 100.0,
        s.with_context.hit_at_10,
        s.with_context.acc_cand_oracle() * 100.0,
        s.with_context.cand_oracle,
        s.with_context.avg_cer()
    );
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let items = load_eval_items(&cli.bench_file)?;
    println!(
        "AJIMEE-Bench 読み込み完了: {} 件 ({}) | n_best={} use_context={}",
        items.len(),
        cli.bench_file.display(),
        cli.n_best,
        cli.use_context
    );

    if cli.grid_search {
        println!("=== Stage (3) リランキングパラメータ 高速グリッド探索開始 ===");
        let ppmi_path = cli
            .reranker_db
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_RERANKER_DB));

        let kana_seg = KanaSegmenter::load(&cli.kana_seg)?;
        let (mut se, _) = open_span_engine_from_cli(&cli, Some(&ppmi_path))?;

        let span_role_weights = vec![100.0, 150.0, 200.0];
        let path_ppmi_weights = vec![1, 2, 3, 4];
        let path_priority_weights = vec![1, 3, 5];
        let rank_penalties = vec![100, 150, 200];
        let left_topic_weights = vec![25, 75];

        let mut results_grid = Vec::new();
        let total_combinations = span_role_weights.len() * path_ppmi_weights.len() * path_priority_weights.len() * rank_penalties.len() * left_topic_weights.len();
        println!("全 {} パターンを並列探索中... (Target: Overall Acc@1)", total_combinations);

        let mut count = 0;
        for &srw in &span_role_weights {
            for &pw in &path_ppmi_weights {
                for &ppw in &path_priority_weights {
                    for &rp in &rank_penalties {
                        for &ltw in &left_topic_weights {
                            count += 1;
                            let mut test_cli = cli.clone();
                            test_cli.span_role_weight = srw;
                            test_cli.path_ppmi_weight = pw;
                            test_cli.path_priority_weight = ppw;
                            test_cli.rank_penalty = rp;
                            test_cli.left_topic_weight = ltw;

                            if let Ok((sum, _)) = evaluate_parallel(&test_cli, &items, Some(&ppmi_path), true) {
                                let acc1 = sum.overall.acc() * 100.0;
                                let acc5 = sum.overall.acc_at_5() * 100.0;
                                let acc10 = sum.overall.acc_at_10() * 100.0;
                                let p50 = sum.overall.p50_ms();
                                let p95 = sum.overall.p95_ms();
                                if count % 10 == 0 || count == total_combinations {
                                    println!(
                                        " [{:3}/{}] Acc@1={:.2}% Acc@5={:.2}% P50={:.1}ms | srw={} pw={} ppw={} rp={} ltw={}",
                                        count, total_combinations, acc1, acc5, p50, srw, pw, ppw, rp, ltw
                                    );
                                }
                                results_grid.push((acc1, acc5, acc10, p50, p95, srw, pw, ppw, rp, ltw));
                            }
                        }
                    }
                }
            }
        }

        results_grid.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)));

        println!("\n=== 最適パラメータ上位 10 件 (Overall Acc@1 降順) ===");
        println!(" Rank |  Acc@1  |  Acc@5  | Acc@10  |  P50ms |  P95ms | srw   | ppmi_w | prio_w | rank_p | topic_w ");
        println!("---------------------------------------------------------------------------------------------------");
        for (idx, (a1, a5, a10, p50, p95, srw, pw, ppw, rp, ltw)) in results_grid.iter().take(10).enumerate() {
            println!(
                " {:4} | {:6.2}% | {:6.2}% | {:6.2}% | {:6.2} | {:6.2} | {:5.0} | {:6} | {:6} | {:6} | {:7}",
                idx + 1, a1, a5, a10, p50, p95, srw, pw, ppw, rp, ltw
            );
        }
        return Ok(());
    }

    if cli.compare_context {
        let ppmi_path = cli
            .reranker_db
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_RERANKER_DB));
        let (no_ctx, num_pairs) = evaluate_parallel(&cli, &items, Some(&ppmi_path), false)?;
        let (with_ctx, _) = evaluate_parallel(&cli, &items, Some(&ppmi_path), true)?;
        println!(
            "DB 読み込み完了: {} + PPMI ({} ペア, window={}: {})",
            cli.span_dict.display(),
            num_pairs,
            cli.ppmi_window,
            ppmi_path.display()
        );

        print_summary("PPMI (左文脈なし)", &no_ctx);
        print_summary("PPMI (左文脈あり)", &with_ctx);

        let acc_diff = (with_ctx.overall.acc() - no_ctx.overall.acc()) * 100.0;
        let cer_diff = with_ctx.overall.avg_cer() - no_ctx.overall.avg_cer();
        println!(
            "差分 (WithCtx - NoCtx): Acc@1 {:+.2}pt ({:+}件) | Avg MinCER {:+.4}",
            acc_diff,
            with_ctx.overall.exact as isize - no_ctx.overall.exact as isize,
            cer_diff
        );
        return Ok(());
    }

    if cli.compare_reranker {
        let ppmi_path = cli
            .reranker_db
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_RERANKER_DB));
        let (base, _) = evaluate_parallel(&cli, &items, None, false)?;
        let (ppmi, num_pairs) = evaluate_parallel(&cli, &items, Some(&ppmi_path), cli.use_context)?;
        println!(
            "DB 読み込み完了: {} + PPMI ({} ペア, window={}: {})",
            cli.span_dict.display(),
            num_pairs,
            cli.ppmi_window,
            ppmi_path.display()
        );

        print_summary("BASE (PPMI なし)", &base);
        print_summary("PPMI (リランカーあり)", &ppmi);

        let acc_diff = (ppmi.overall.acc() - base.overall.acc()) * 100.0;
        let cer_diff = ppmi.overall.avg_cer() - base.overall.avg_cer();
        println!(
            "差分 (PPMI - BASE): Acc@1 {:+.2}pt ({:+}件) | Avg MinCER {:+.4}",
            acc_diff,
            ppmi.overall.exact as isize - base.overall.exact as isize,
            cer_diff
        );
        return Ok(());
    }

    let (summary, num_pairs) = evaluate_parallel(
        &cli,
        &items,
        cli.reranker_db.as_ref(),
        cli.use_context,
    )?;
    let label = if cli.reranker_db.is_some() {
        format!(
            "PPMI ({num_pairs} ペア, window={}, beam={}, jobs={})",
            cli.ppmi_window,
            cli.surface_beam_width,
            cli.jobs.max(1)
        )
    } else {
        format!("BASE (リランカーなし, jobs={})", cli.jobs.max(1))
    };
    print_summary(&label, &summary);

    if cli.show_errors > 0 {
        println!("--- 不一致サンプル (最大 {} 件) ---", cli.show_errors);
        let mut shown = 0;
        for (i, item) in items.iter().enumerate() {
            let (ref hyp, ok, cer) = summary.predictions[i];
            if !ok {
                println!(
                    "  [idx={} CER={:.3}] hyp={} | exp={}",
                    item.index, cer, hyp, item.expected_outputs[0]
                );
                shown += 1;
                if shown >= cli.show_errors {
                    break;
                }
            }
        }
    }

    if cli.show_rank_gap > 0 {
        println!("\n--- Top 6~10 位埋もれサンプル詳細 (Hit@10 但し Not Hit@5, 最大 {} 件) ---", cli.show_rank_gap);
        println!(" 全 {} 件の埋もれ正解サンプルを検出", summary.rank_gaps.len());
        for (idx, gap) in summary.rank_gaps.iter().take(cli.show_rank_gap).enumerate() {
            let score_diff = gap.top1_score - gap.correct_score;
            println!(
                " [{:2}] idx={} (入力: {} | 左文脈: {})",
                idx + 1, gap.index, gap.input_katakana, if gap.context_text.is_empty() { "なし" } else { gap.context_text.as_str() }
            );
            println!(
                "      Top 1 (1位): \"{}\" (score={:.2})",
                gap.top1_conv, gap.top1_score
            );
            println!(
                "      正解 ({}位): \"{}\" (score={:.2}, 差分 Δ={:.2})",
                gap.correct_rank, gap.correct_conv, gap.correct_score, score_diff
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn katakana_converts_to_hiragana_preserving_symbols() {
        assert_eq!(
            katakana_to_hiragana("カケイヲタスケルタメ、リョウシュ（テストー）"),
            "かけいをたすけるため、りょうしゅ（てすとー）"
        );
        assert_eq!(katakana_to_hiragana("95.14ヶジ"), "95.14ヶじ");
    }

    #[test]
    fn cer_and_min_cer_match_ajimee_utils() {
        assert!((calculate_cer("こんにちは", "こんにちは") - 0.0).abs() < 1e-9);
        assert!((calculate_cer("こんにちは", "こんばんは") - 0.4).abs() < 1e-9);
        let refs = vec!["変換する".to_string(), "変換為る".to_string()];
        assert!((calculate_min_cer(&refs, "変換為る") - 0.0).abs() < 1e-9);
        assert!(calculate_accuracy_at1(&refs, "変換為る"));
        assert!(!calculate_accuracy_at1(&refs, "返還する"));
    }

    #[test]
    fn loads_tsv_with_context_and_multiple_expected_outputs() {
        let tsv = "# comment\n\n\tきょうははれ\t今日は晴れ|今日は晴\n体温計で熱を\tはかる\t測る\nあした\t明日\n";
        let items = load_eval_items_tsv(std::io::Cursor::new(tsv)).unwrap();
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].context_text, "");
        assert_eq!(items[0].input_katakana, "きょうははれ");
        assert_eq!(items[0].expected_outputs, vec!["今日は晴れ", "今日は晴"]);
        assert_eq!(items[1].context_text, "体温計で熱を");
        assert_eq!(items[1].input_katakana, "はかる");
        assert_eq!(items[1].expected_outputs, vec!["測る"]);
        assert_eq!(items[2].context_text, "");
        assert_eq!(items[2].input_katakana, "あした");
        assert_eq!(items[2].expected_outputs, vec!["明日"]);
    }
}
