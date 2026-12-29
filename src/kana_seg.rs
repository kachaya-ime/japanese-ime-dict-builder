//! Stage (1) かな境界スコアラー用 1D-CNN INT8（`BCNV` v2 バイナリ形式）の推論モジュール。
//!
//! - Python 学習スクリプト（`scripts/train_kana_seg.py`）が生成する
//!   INT8 per-row 量子化バイナリ（`BCNV` v2, 574.6 KB）を読み込む。
//! - 入力ひらがな列に対して 1 パスで各文字の BMES（B/M/E/S）
//!   対数確率と全 32 クラス `BaseRole` 対数確率を算出する。
//! - Pure Kotlin（`kotlin/KanaSegmenter.kt`）と同一フォーマット・同一計算式。

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, bail};

pub const BSEG_MAGIC: &[u8; 4] = b"BSEG";
pub const BCNV_MAGIC: &[u8; 4] = b"BCNV";
pub const BGRU_MAGIC: &[u8; 4] = b"BGRU";
pub const BSEG_VERSION: u32 = 1;
pub const BSEG_VERSION_V2: u32 = 2;
pub const BSEG_QUANT_INT8_PER_ROW: u32 = 1;
pub const BSEG_NUM_LABELS: usize = 4; // 0=B, 1=M, 2=E, 3=S
pub const BSEG_MAX_ROLES: usize = 64; // 6-bit BaseRole 上限

#[derive(Debug, Clone)]
struct QuantMatrix {
    rows: usize,
    cols: usize,
    scales: Vec<f32>,
    data: Vec<i8>,
}

impl QuantMatrix {
    fn read_from<R: Read>(reader: &mut R, rows: usize, cols: usize) -> Result<Self> {
        let scales = read_f32_vec(reader, rows)?;
        let mut raw = vec![0u8; rows * cols];
        reader.read_exact(&mut raw)?;
        let data: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
        Ok(Self {
            rows,
            cols,
            scales,
            data,
        })
    }

    #[inline]
    fn dequant_row(&self, row: usize, out: &mut [f32]) {
        let scale = self.scales[row];
        let base = row * self.cols;
        let slice = &self.data[base..base + self.cols];
        for (dst, &q) in out.iter_mut().zip(slice.iter()) {
            *dst = (q as f32) * scale;
        }
    }

    #[inline]
    fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        let scale = self.scales[row];
        let base = row * self.cols;
        let slice = &self.data[base..base + self.cols];
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut q_chunks = slice.chunks_exact(4);
        let mut x_chunks = x.chunks_exact(4);
        for (qc, xc) in (&mut q_chunks).zip(&mut x_chunks) {
            acc0 += (qc[0] as f32) * xc[0];
            acc1 += (qc[1] as f32) * xc[1];
            acc2 += (qc[2] as f32) * xc[2];
            acc3 += (qc[3] as f32) * xc[3];
        }
        let mut acc = (acc0 + acc1) + (acc2 + acc3);
        for (&q, &xv) in q_chunks.remainder().iter().zip(x_chunks.remainder().iter()) {
            acc += (q as f32) * xv;
        }
        acc * scale
    }

    #[inline]
    fn matvec_add(&self, x: &[f32], out: &mut [f32]) {
        for r in 0..self.rows {
            out[r] += self.dot_row(r, x);
        }
    }
}

#[derive(Debug, Clone)]
struct UniLstmWeights {
    w_ih: QuantMatrix,
    w_hh: QuantMatrix,
    bias: Vec<f32>,
}

#[derive(Debug, Clone)]
struct BiLstmLayer {
    fwd: UniLstmWeights,
    bwd: UniLstmWeights,
}

#[derive(Debug, Clone)]
struct Conv1dLayer {
    w_conv: QuantMatrix,
    bias: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
    k_len: usize,
}

/// 文字単位 1D-CNN による BMES 境界・BaseRole スコアラー。
#[derive(Debug, Clone)]
pub struct KanaSegmenter {
    vocab_size: usize,
    embed_dim: usize,
    hidden_dim: usize,
    num_layers: usize,
    char_to_id: HashMap<char, usize>,
    embedding: QuantMatrix,
    layers: Vec<BiLstmLayer>,
    conv_layers: Vec<Conv1dLayer>,
    head_w: QuantMatrix,
    head_b: Vec<f32>,
    num_roles: usize,
    role_head: Option<(QuantMatrix, Vec<f32>)>,
    norm_weight: Option<Vec<f32>>,
    norm_bias: Option<Vec<f32>>,
    is_conv1d: bool,
}

impl KanaSegmenter {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .or_else(|_| File::open("output/bilstm_seg_v3_conv1d.bin"))
            .with_context(|| {
                format!(
                    "かな分割モデルを開けませんでした: {}",
                    path.display()
                )
            })?;
        let mut reader = BufReader::new(file);
        Self::read_from(&mut reader).with_context(|| {
            format!(
                "かな分割モデルの読み込みに失敗しました: {}",
                path.display()
            )
        })
    }

    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        let is_conv1d = &magic == BCNV_MAGIC;
        if &magic != BSEG_MAGIC && &magic != BGRU_MAGIC && !is_conv1d {
            bail!("不正な BSEG/BCNV マジックです: {:?}", magic);
        }
        let version = read_u32(reader)?;
        if version != BSEG_VERSION && version != BSEG_VERSION_V2 {
            bail!("未対応の BSEG バージョンです: {version}");
        }
        let vocab_size = read_u32(reader)? as usize;
        let embed_dim = read_u32(reader)? as usize;
        let hidden_dim = read_u32(reader)? as usize;
        let num_layers = read_u32(reader)? as usize;
        let num_labels = read_u32(reader)? as usize;
        let quant_type = read_u32(reader)?;
        let num_roles = if version >= BSEG_VERSION_V2 {
            read_u32(reader)? as usize
        } else {
            0
        };
        let kernel_size = if is_conv1d { read_u32(reader)? as usize } else { 5 };

        if quant_type != BSEG_QUANT_INT8_PER_ROW {
            bail!("未対応の量子化タイプです: {quant_type}");
        }
        if num_labels != BSEG_NUM_LABELS {
            bail!("未対応のラベル数です: {num_labels} (期待値: {BSEG_NUM_LABELS})");
        }
        if num_roles > BSEG_MAX_ROLES {
            bail!("未対応のロール数です: {num_roles} (上限: {BSEG_MAX_ROLES})");
        }
        if vocab_size == 0 || embed_dim == 0 || hidden_dim == 0 || num_layers == 0 {
            bail!("不正なモデル形状です");
        }

        let mut char_to_id = HashMap::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let cp = read_u32(reader)?;
            if id > 0
                && let Some(ch) = char::from_u32(cp)
            {
                char_to_id.insert(ch, id);
            }
        }

        let embedding = QuantMatrix::read_from(reader, vocab_size, embed_dim)?;

        let mut layers = Vec::new();
        let mut conv_layers = Vec::new();

        if is_conv1d {
            for l in 0..num_layers {
                let in_dim = if l == 0 { embed_dim } else { hidden_dim };
                let out_dim = hidden_dim;
                let k_len = kernel_size;
                let w_conv = QuantMatrix::read_from(reader, out_dim, in_dim * k_len)?;
                let bias = read_f32_vec(reader, out_dim)?;
                conv_layers.push(Conv1dLayer {
                    w_conv,
                    bias,
                    in_dim,
                    out_dim,
                    k_len,
                });
            }
        } else {
            layers.reserve(num_layers);
            for l in 0..num_layers {
                let in_dim = if l == 0 { embed_dim } else { 2 * hidden_dim };
                let fwd = UniLstmWeights {
                    w_ih: QuantMatrix::read_from(reader, 4 * hidden_dim, in_dim)?,
                    w_hh: QuantMatrix::read_from(reader, 4 * hidden_dim, hidden_dim)?,
                    bias: read_f32_vec(reader, 4 * hidden_dim)?,
                };
                let bwd = UniLstmWeights {
                    w_ih: QuantMatrix::read_from(reader, 4 * hidden_dim, in_dim)?,
                    w_hh: QuantMatrix::read_from(reader, 4 * hidden_dim, hidden_dim)?,
                    bias: read_f32_vec(reader, 4 * hidden_dim)?,
                };
                layers.push(BiLstmLayer { fwd, bwd });
            }
        }

        let in_proj_dim = if is_conv1d { hidden_dim } else { 2 * hidden_dim };
        let norm_weight = if is_conv1d { Some(read_f32_vec(reader, hidden_dim)?) } else { None };
        let norm_bias = if is_conv1d { Some(read_f32_vec(reader, hidden_dim)?) } else { None };

        let head_w = QuantMatrix::read_from(reader, BSEG_NUM_LABELS, in_proj_dim)?;
        let head_b = read_f32_vec(reader, BSEG_NUM_LABELS)?;
        let role_head = if num_roles > 0 {
            let rw = QuantMatrix::read_from(reader, num_roles, in_proj_dim)?;
            let rb = read_f32_vec(reader, num_roles)?;
            Some((rw, rb))
        } else {
            None
        };

        Ok(Self {
            vocab_size,
            embed_dim,
            hidden_dim,
            num_layers,
            char_to_id,
            embedding,
            layers,
            conv_layers,
            head_w,
            head_b,
            num_roles,
            role_head,
            norm_weight,
            norm_bias,
            is_conv1d,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn has_role_head(&self) -> bool {
        self.role_head.is_some()
    }

    pub fn num_roles(&self) -> usize {
        self.num_roles
    }

    /// 入力文字列の各文字について `[logP(B), logP(M), logP(E), logP(S)]` を計算する。
    pub fn score_chars(&self, input: &str) -> Vec<[f32; BSEG_NUM_LABELS]> {
        self.score_chars_with_roles(input).0
    }

    /// 入力文字列の各文字について BMES 対数確率と（v2 モデル時は）`BaseRole` 対数確率（フラット配列 `n * num_roles`）を 1 パスで計算する。
    pub fn score_chars_with_roles(
        &self,
        input: &str,
    ) -> (Vec<[f32; BSEG_NUM_LABELS]>, Option<Vec<f32>>) {
        if self.is_conv1d {
            return self.score_chars_conv1d(input);
        }
        let char_ids: Vec<usize> = input
            .chars()
            .map(|ch| self.char_to_id.get(&ch).copied().unwrap_or(0))
            .collect();
        let n = char_ids.len();
        if n == 0 {
            return (Vec::new(), self.role_head.as_ref().map(|_| Vec::new()));
        }

        let hdim = self.hidden_dim;
        let mut seq_in_dim = self.embed_dim;
        let mut cur_seq = vec![0.0f32; n * seq_in_dim];
        for (t, &cid) in char_ids.iter().enumerate() {
            let start = t * seq_in_dim;
            self.embedding
                .dequant_row(cid, &mut cur_seq[start..start + seq_in_dim]);
        }

        let mut gates = vec![0.0f32; 4 * hdim];
        let mut h = vec![0.0f32; hdim];
        let mut c = vec![0.0f32; hdim];

        for layer in &self.layers {
            let mut next_seq = vec![0.0f32; n * (2 * hdim)];

            // Forward pass
            h.fill(0.0);
            c.fill(0.0);
            for t in 0..n {
                let x = &cur_seq[t * seq_in_dim..(t + 1) * seq_in_dim];
                run_lstm_step(&layer.fwd, x, &mut h, &mut c, &mut gates);
                let dst = t * (2 * hdim);
                next_seq[dst..dst + hdim].copy_from_slice(&h);
            }

            // Backward pass
            h.fill(0.0);
            c.fill(0.0);
            for t in (0..n).rev() {
                let x = &cur_seq[t * seq_in_dim..(t + 1) * seq_in_dim];
                run_lstm_step(&layer.bwd, x, &mut h, &mut c, &mut gates);
                let dst = t * (2 * hdim) + hdim;
                next_seq[dst..dst + hdim].copy_from_slice(&h);
            }

            cur_seq = next_seq;
            seq_in_dim = 2 * hdim;
        }

        // BMES 4-class log-softmax
        let mut out = Vec::with_capacity(n);
        let mut logits = [0.0f32; BSEG_NUM_LABELS];
        for t in 0..n {
            let feat = &cur_seq[t * seq_in_dim..(t + 1) * seq_in_dim];
            logits.copy_from_slice(&self.head_b);
            self.head_w.matvec_add(feat, &mut logits);
            let max_l = logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = logits.iter().map(|&v| (v - max_l).exp()).sum();
            let log_z = max_l + sum_exp.ln();
            out.push([
                logits[0] - log_z,
                logits[1] - log_z,
                logits[2] - log_z,
                logits[3] - log_z,
            ]);
        }

        // Optional BaseRole dynamic-class log-softmax
        let roles_out = self.role_head.as_ref().map(|(rw, rb)| {
            let nr = self.num_roles;
            let mut r_out = vec![0.0f32; n * nr];
            let mut r_logits = vec![0.0f32; nr];
            for t in 0..n {
                let feat = &cur_seq[t * seq_in_dim..(t + 1) * seq_in_dim];
                r_logits.copy_from_slice(rb);
                rw.matvec_add(feat, &mut r_logits);
                let max_l = r_logits
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let sum_exp: f32 = r_logits.iter().map(|&v| (v - max_l).exp()).sum();
                let log_z = max_l + sum_exp.ln();
                let base = t * nr;
                for k in 0..nr {
                    r_out[base + k] = r_logits[k] - log_z;
                }
            }
            r_out
        });

        (out, roles_out)
    }

    fn score_chars_conv1d(
        &self,
        input: &str,
    ) -> (Vec<[f32; BSEG_NUM_LABELS]>, Option<Vec<f32>>) {
        let chars: Vec<char> = input.chars().collect();
        let n = chars.len();
        if n == 0 {
            return (Vec::new(), self.role_head.as_ref().map(|_| Vec::new()));
        }

        let mut curr = vec![vec![0.0f32; self.embed_dim]; n];
        for (i, &ch) in chars.iter().enumerate() {
            let id = self.char_to_id.get(&ch).copied().unwrap_or(0);
            self.embedding.dequant_row(id, &mut curr[i]);
        }

        for layer in &self.conv_layers {
            let in_d = layer.in_dim;
            let out_d = layer.out_dim;
            let k_len = layer.k_len;
            let half = k_len / 2;

            let padded_n = n + 2 * half;
            let mut padded = vec![vec![0.0f32; in_d]; padded_n];
            for i in 0..n {
                padded[half + i].copy_from_slice(&curr[i]);
            }

            let mut next_vec = vec![vec![0.0f32; out_d]; n];
            for t in 0..n {
                for r in 0..out_d {
                    let mut sum = layer.bias[r];
                    let scale = layer.w_conv.scales[r];
                    let row_base = r * (in_d * k_len);

                    for k in 0..k_len {
                        let src_slice = &padded[t + k];
                        for d in 0..in_d {
                            let w_offset = row_base + d * k_len + k;
                            let q = layer.w_conv.data[w_offset];
                            sum += (q as f32) * scale * src_slice[d];
                        }
                    }
                    next_vec[t][r] = sum.max(0.0).min(100.0);
                }
                if in_d == out_d {
                    for d in 0..out_d {
                        next_vec[t][d] = (next_vec[t][d] + curr[t][d]).min(100.0);
                    }
                }
            }
            curr = next_vec;
        }

        if let (Some(gamma), Some(beta)) = (&self.norm_weight, &self.norm_bias) {
            for t in 0..n {
                let vec = &mut curr[t];
                let mut sum = 0.0f32;
                for &v in vec.iter() {
                    sum += v;
                }
                let mean = sum / self.hidden_dim as f32;
                let mut var_sum = 0.0f32;
                for &v in vec.iter() {
                    let diff = v - mean;
                    var_sum += diff * diff;
                }
                let std = (var_sum / self.hidden_dim as f32 + 1e-5f32).sqrt();
                for d in 0..self.hidden_dim {
                    vec[d] = ((vec[d] - mean) / std) * gamma[d] + beta[d];
                }
            }
        }

        let mut out = vec![[0.0f32; BSEG_NUM_LABELS]; n];
        for t in 0..n {
            let mut bmes_logits = self.head_b.clone();
            self.head_w.matvec_add(&curr[t], &mut bmes_logits);
            let max_l = bmes_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = bmes_logits.iter().map(|&v| (v - max_l).exp()).sum();
            let log_z = max_l + sum_exp.ln();
            for k in 0..BSEG_NUM_LABELS {
                out[t][k] = bmes_logits[k] - log_z;
            }
        }

        let roles_out = self.role_head.as_ref().map(|(rw, rb)| {
            let nr = self.num_roles;
            let mut r_out = vec![0.0f32; n * nr];
            for t in 0..n {
                let mut r_logits = rb.clone();
                rw.matvec_add(&curr[t], &mut r_logits);
                let max_l = r_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_exp: f32 = r_logits.iter().map(|&v| (v - max_l).exp()).sum();
                let log_z = max_l + sum_exp.ln();
                let base = t * nr;
                for k in 0..nr {
                    r_out[base + k] = r_logits[k] - log_z;
                }
            }
            r_out
        });

        (out, roles_out)
    }

    /// スパン `[start, end)` の平均 `BaseRole` 対数確率（`num_roles` 要素）を返す。
    #[inline]
    pub fn span_role_log_probs(
        role_lps: &[f32],
        num_roles: usize,
        start: usize,
        end: usize,
    ) -> Vec<f32> {
        let mut avg = vec![0.0f32; num_roles];
        if num_roles == 0 || start >= end || end * num_roles > role_lps.len() {
            return avg;
        }
        let inv = 1.0 / ((end - start) as f32);
        for t in start..end {
            let base = t * num_roles;
            for k in 0..num_roles {
                avg[k] += role_lps[base + k];
            }
        }
        for v in &mut avg {
            *v *= inv;
        }
        avg
    }

    /// ラティスノード `[start, end)` の BMES 負対数確率コスト（非負整数）を返す。
    #[inline]
    pub fn span_cost(
        log_probs: &[[f32; BSEG_NUM_LABELS]],
        start: usize,
        end: usize,
        weight: f64,
    ) -> i32 {
        if weight <= 0.0 || start >= end || end > log_probs.len() {
            return 0;
        }
        let lp = Self::span_log_prob(log_probs, start, end);
        (-weight * lp).round().max(0.0) as i32
    }

    /// スパン `[start, end)` の BMES 対数確率を返す（`<= 0.0`）。
    #[inline]
    pub fn span_log_prob(log_probs: &[[f32; BSEG_NUM_LABELS]], start: usize, end: usize) -> f64 {
        if start >= end || end > log_probs.len() {
            return f64::NEG_INFINITY;
        }
        let len = end - start;
        match len {
            1 => log_probs[start][3] as f64, // S
            2 => (log_probs[start][0] + log_probs[start + 1][2]) as f64, // B + E
            _ => {
                let mut sum = (log_probs[start][0] + log_probs[end - 1][2]) as f64;
                for item in &log_probs[(start + 1)..(end - 1)] {
                    sum += item[1] as f64; // M
                }
                sum
            }
        }
    }

    /// 1D-CNN INT8 の BMES 対数確率と辞書存在チェックのみで
    /// 上位 `n_best` 件のスパン分割（`(start_char, end_char)` 列とスコア）を返す。
    pub fn decode_spans_nbest<F>(
        &self,
        input: &str,
        max_span_chars: usize,
        n_best: usize,
        mut has_reading: F,
    ) -> Vec<(Vec<(usize, usize)>, f64)>
    where
        F: FnMut(&str) -> bool,
    {
        self.decode_spans_nbest_scored(
            input,
            max_span_chars,
            n_best,
            1.0,
            0.0,
            0.0,
            |sub| if has_reading(sub) { Some(0.0) } else { None },
        )
    }

    /// 事前に計算済みの `log_probs`（BMES）を使って上位 `n_best` 件のスパン分割を返す。
    #[allow(clippy::too_many_arguments)]
    pub fn decode_spans_from_log_probs<F>(
        input: &str,
        log_probs: &[[f32; BSEG_NUM_LABELS]],
        max_span_chars: usize,
        n_best: usize,
        bilstm_weight: f64,
        unigram_weight: f64,
        span_penalty: f64,
        mut reading_unigram_lp: F,
    ) -> Vec<(Vec<(usize, usize)>, f64)>
    where
        F: FnMut(&str) -> Option<f64>,
    {
        if n_best == 0 {
            return Vec::new();
        }
        let char_offsets: Vec<usize> = input
            .char_indices()
            .map(|(b, _)| b)
            .chain(std::iter::once(input.len()))
            .collect();
        let n = char_offsets.len().saturating_sub(1);
        if n == 0 || log_probs.len() != n {
            return Vec::new();
        }
        let max_len = max_span_chars.max(1);

        let mut dp: Vec<Vec<(f64, Vec<(usize, usize)>)>> = vec![Vec::new(); n + 1];
        dp[0].push((0.0, Vec::new()));

        const UNK_FALLBACK_PENALTY: f64 = -18.0;

        for start in 0..n {
            if dp[start].is_empty() {
                continue;
            }
            let max_end = (start + max_len).min(n);
            let mut matched_any = false;

            for end in (start + 1)..=max_end {
                let slice = &input[char_offsets[start]..char_offsets[end]];
                let Some(uni_lp) = reading_unigram_lp(slice) else {
                    continue;
                };
                matched_any = true;
                let sp_score = bilstm_weight * Self::span_log_prob(log_probs, start, end)
                    + unigram_weight * uni_lp
                    + span_penalty;
                let prefixes = dp[start].clone();
                for (prev_sc, mut spans) in prefixes {
                    spans.push((start, end));
                    dp[end].push((prev_sc + sp_score, spans));
                }
            }

            if !matched_any {
                let end = start + 1;
                let sp_score = bilstm_weight * Self::span_log_prob(log_probs, start, end)
                    + UNK_FALLBACK_PENALTY
                    + span_penalty;
                let prefixes = dp[start].clone();
                for (prev_sc, mut spans) in prefixes {
                    spans.push((start, end));
                    dp[end].push((prev_sc + sp_score, spans));
                }
            }

            let next_pos = start + 1;
            if dp[next_pos].len() > n_best {
                dp[next_pos].sort_by(|a, b| b.0.total_cmp(&a.0));
                dp[next_pos].truncate(n_best);
            }
        }

        dp[n].sort_by(|a, b| b.0.total_cmp(&a.0));
        dp[n].truncate(n_best);
        dp[n]
            .drain(..)
            .map(|(sc, spans)| (spans, sc))
            .collect()
    }

    /// 1D-CNN INT8 の BMES 対数確率 + 読みユニグラム対数確率
    /// + スパン数ペナルティのみで上位 `n_best` 件のスパン分割を返す。
    #[allow(clippy::too_many_arguments)]
    pub fn decode_spans_nbest_scored<F>(
        &self,
        input: &str,
        max_span_chars: usize,
        n_best: usize,
        bilstm_weight: f64,
        unigram_weight: f64,
        span_penalty: f64,
        reading_unigram_lp: F,
    ) -> Vec<(Vec<(usize, usize)>, f64)>
    where
        F: FnMut(&str) -> Option<f64>,
    {
        let log_probs = self.score_chars(input);
        Self::decode_spans_from_log_probs(
            input,
            &log_probs,
            max_span_chars,
            n_best,
            bilstm_weight,
            unigram_weight,
            span_penalty,
            reading_unigram_lp,
        )
    }
}

#[inline]
fn run_lstm_step(
    w: &UniLstmWeights,
    x: &[f32],
    h: &mut [f32],
    c: &mut [f32],
    gates: &mut [f32],
) {
    let hdim = h.len();
    gates.copy_from_slice(&w.bias);
    w.w_ih.matvec_add(x, gates);
    w.w_hh.matvec_add(h, gates);

    for j in 0..hdim {
        let i_g = sigmoid(gates[j]);
        let f_g = sigmoid(gates[hdim + j]);
        let g_g = gates[2 * hdim + j].tanh();
        let o_g = sigmoid(gates[3 * hdim + j]);
        let c_new = f_g * c[j] + i_g * g_g;
        let h_new = o_g * c_new.tanh();
        c[j] = c_new;
        h[j] = h_new;
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; len * 4];
    r.read_exact(&mut bytes)?;
    let mut out = Vec::with_capacity(len);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn build_dummy_bseg() -> Vec<u8> {
        let chars: Vec<u32> = vec![0, 'く' as u32, 'る' as u32, 'ま' as u32, 'を' as u32];
        let vocab_size = chars.len();
        let embed_dim = 4usize;
        let hidden_dim = 4usize;
        let mut buf = Vec::new();
        buf.extend_from_slice(BSEG_MAGIC);
        for v in [
            BSEG_VERSION,
            vocab_size as u32,
            embed_dim as u32,
            hidden_dim as u32,
            1u32,
            BSEG_NUM_LABELS as u32,
            BSEG_QUANT_INT8_PER_ROW,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for cp in chars {
            buf.extend_from_slice(&cp.to_le_bytes());
        }
        let write_q = |buf: &mut Vec<u8>, rows: usize, cols: usize, val: i8| {
            for _ in 0..rows {
                buf.extend_from_slice(&0.01f32.to_le_bytes());
            }
            for _ in 0..(rows * cols) {
                buf.push(val as u8);
            }
        };
        write_q(&mut buf, vocab_size, embed_dim, 5);
        // fwd + bwd
        for _ in 0..2 {
            write_q(&mut buf, 4 * hidden_dim, embed_dim, 2);
            write_q(&mut buf, 4 * hidden_dim, hidden_dim, 1);
            for _ in 0..(4 * hidden_dim) {
                buf.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
        // head
        write_q(&mut buf, BSEG_NUM_LABELS, 2 * hidden_dim, 1);
        for b in [0.1f32, -0.2, 0.3, 0.0] {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        buf
    }

    #[test]
    fn roundtrip_and_span_cost() {
        let model = KanaSegmenter::read_from(&mut Cursor::new(build_dummy_bseg())).unwrap();
        let lps = model.score_chars("くるまを");
        assert_eq!(lps.len(), 4);
        for row in &lps {
            let sum_p: f32 = row.iter().map(|v| v.exp()).sum();
            assert!((sum_p - 1.0).abs() < 1e-4);
        }
        let c1 = KanaSegmenter::span_cost(&lps, 0, 3, 1000.0);
        let c2 = KanaSegmenter::span_cost(&lps, 3, 4, 1000.0);
        assert!(c1 >= 0);
        assert!(c2 >= 0);
    }
}
