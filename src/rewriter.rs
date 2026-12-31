//! デコード後の N-best 候補列に対する後段変換（Rewriter パイプライン）。
//!
//! 変換デコーダ（Char-BiLSTM + スパン展開 + PPMI/KN リランカー）では扱いにくい以下の処理を独立層として担当する:
//! 1. **Top1VariantInterleave**: 1 位パスの同音バリエーション（単一 2 位/3 位差し替え・2 箇所同時差し替え）を
//!    別分割パスと 1:1 インターリーブ配置し、Acc@5 / Acc@10 の多様性を高める。
//! 2. **NumberRewriter**: 4 桁以上数字のカンマ区切り（`10000` → `10,000`）や
//!    日付・時刻の短縮表記（`3月15日` → `3/15`, `10時30分` → `10:30`）を候補へ追加する。
//! 3. **TransliterationRewriter**: 短い入力や長音・外来語を含む未登録語・細切れ区間に対して、
//!    カタカナ／ひらがな変換候補をフォールバック挿入する。
//! 4. **SymbolRewriter**: `config/decoder_style_rules.json` に定義された読み完全一致の記号候補
//!    （`かっこ` → `（）`/`「」`、`やじるし` → `→`/`←`、`こめ` → `※` 等）を追加する。

use std::collections::{HashMap, HashSet};

use crate::models::{MAX_DICT_PRIORITY, ConversionResult, ConversionSegment};
use crate::span_dict::{BaseRole, RoleFlag};
use crate::sqlite_dict::{DecoderStyleRules, Top1VariantInterleaveConfig};

/// Rewriter パイプライン全体を実行するエントリポイント。
pub fn apply_rewriters(
    input: &str,
    results: Vec<ConversionResult>,
    n_best: usize,
    rules: &DecoderStyleRules,
) -> Vec<ConversionResult> {
    if results.is_empty() || n_best == 0 {
        return results;
    }

    // 1. Top-1 同音バリエーション 1:1 インターリーブ（Acc@5 / Acc@10 最適化）
    let mut out = apply_top1_variant_interleave(results, n_best, &rules.top1_variant_interleave);

    // 2. NumberRewriter（カンマ区切り・日付/時刻短縮表記）
    if rules.number_rewriter.enabled {
        apply_number_rewriter(&mut out, n_best, rules.number_rewriter.max_extra_candidates);
    }

    // 3. SymbolRewriter（完全一致読みに対する記号候補）
    if rules.symbol_rewriter.enabled && !rules.symbol_rewriter.entries.is_empty() {
        apply_symbol_rewriter(input, &mut out, n_best, &rules.symbol_rewriter.entries);
    }

    // 4. TransliterationRewriter（カタカナ・ひらがなフォールバック＋文中「・」人名救済）
    if rules.transliteration_rewriter.enabled {
        apply_nakaguro_katakana_rescue(&mut out, n_best);
        apply_transliteration_rewriter(
            input,
            &mut out,
            n_best,
            rules.transliteration_rewriter.max_input_chars,
        );
    }

    out.truncate(n_best);
    out
}

/// Top-1 パスから「単一 2 位差し替え」「単一 3 位差し替え」「2 箇所同時 2 位差し替え」を
/// 合計 priority ギャップ昇順で生成し、別分割パスと 1:1 インターリーブ配置する。
pub fn apply_top1_variant_interleave(
    results: Vec<ConversionResult>,
    n_best: usize,
    cfg: &Top1VariantInterleaveConfig,
) -> Vec<ConversionResult> {
    let max_top1_variants = cfg.max_variants;
    if max_top1_variants == 0 || n_best < 2 || results.is_empty() {
        return results;
    }

    let top = results[0].clone();
    let mut seg_gaps: Vec<(u64, usize)> = top
        .segments
        .iter()
        .enumerate()
        .filter_map(|(idx, seg)| {
            if seg.candidates.len() < 2 {
                return None;
            }
            let gap = seg.candidates[0].1.abs_diff(seg.candidates[1].1);
            Some((gap, idx))
        })
        .collect();
    seg_gaps.sort_unstable_by_key(|&(gap, idx)| (gap, idx));

    let mut plans: Vec<(u64, Vec<(usize, usize)>)> = Vec::new();
    let top_k_segs = seg_gaps.len().min(max_top1_variants + 4);
    for &(gap, seg_idx) in &seg_gaps[..top_k_segs] {
        plans.push((gap, vec![(seg_idx, 1)]));
        if cfg.include_third_candidate {
            let max_cand_idx = top.segments[seg_idx].candidates.len().min(4);
            for cand_idx in 2..max_cand_idx {
                let gap_k = top.segments[seg_idx].candidates[0]
                    .1
                    .abs_diff(top.segments[seg_idx].candidates[cand_idx].1);
                plans.push((gap_k, vec![(seg_idx, cand_idx)]));
            }
        }
    }
    if cfg.include_pair_swaps {
        let pair_k = seg_gaps.len().min(6);
        for a in 0..pair_k {
            for b in (a + 1)..pair_k {
                let (ga, ia) = seg_gaps[a];
                let (gb, ib) = seg_gaps[b];
                plans.push((ga.saturating_add(gb), vec![(ia, 1), (ib, 1)]));
                if cfg.include_third_candidate {
                    if top.segments[ia].candidates.len() >= 3 {
                        let ga2 = top.segments[ia].candidates[0]
                            .1
                            .abs_diff(top.segments[ia].candidates[2].1);
                        plans.push((ga2.saturating_add(gb), vec![(ia, 2), (ib, 1)]));
                    }
                    if top.segments[ib].candidates.len() >= 3 {
                        let gb2 = top.segments[ib].candidates[0]
                            .1
                            .abs_diff(top.segments[ib].candidates[2].1);
                        plans.push((ga.saturating_add(gb2), vec![(ia, 1), (ib, 2)]));
                    }
                }
            }
        }
    }
    plans.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut existing: HashSet<String> = results.iter().map(|r| r.top_conversion()).collect();
    let mut variants: Vec<ConversionResult> = Vec::new();
    let top1_limit = if results.len() >= 2 {
        max_top1_variants.saturating_sub(2)
    } else {
        max_top1_variants
    };
    for (_, swaps) in plans {
        if variants.len() >= top1_limit {
            break;
        }
        let mut v = top.clone();
        for (seg_idx, cand_idx) in swaps {
            let chosen = v.segments[seg_idx].candidates.remove(cand_idx);
            v.segments[seg_idx].candidates.insert(0, chosen);
        }
        let surf = v.top_conversion();
        if existing.insert(surf) {
            variants.push(v);
            if variants.len() >= top1_limit {
                break;
            }
        }
    }

    // Top-2 別分割パスの単一 2 位差し替えも追加（分割誤り＋表記ゆれの同時救済）
    if variants.len() < max_top1_variants && results.len() >= 2 {
        let second = results[1].clone();
        let mut second_gaps: Vec<(u64, usize)> = second
            .segments
            .iter()
            .enumerate()
            .filter_map(|(idx, seg)| {
                if seg.candidates.len() < 2 {
                    return None;
                }
                let gap = seg.candidates[0].1.abs_diff(seg.candidates[1].1);
                Some((gap, idx))
            })
            .collect();
        second_gaps.sort_unstable_by_key(|&(gap, idx)| (gap, idx));
        let mut added_from_second = 0usize;
        for (_, seg_idx) in second_gaps {
            let mut v = second.clone();
            let chosen = v.segments[seg_idx].candidates.remove(1);
            v.segments[seg_idx].candidates.insert(0, chosen);
            let surf = v.top_conversion();
            if existing.insert(surf) {
                variants.push(v);
                added_from_second += 1;
                if variants.len() >= max_top1_variants || added_from_second >= 2 {
                    break;
                }
            }
        }
    }

    if variants.is_empty() {
        return results;
    }

    let mut merged: Vec<ConversionResult> = Vec::with_capacity(n_best);
    let mut orig_iter = results.into_iter();
    if let Some(first) = orig_iter.next() {
        merged.push(first);
    }
    let mut var_iter = variants.into_iter();
    while merged.len() < n_best {
        let mut progressed = false;
        if let Some(v) = var_iter.next() {
            merged.push(v);
            progressed = true;
            if merged.len() >= n_best {
                break;
            }
        }
        if let Some(o) = orig_iter.next() {
            merged.push(o);
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    merged
}

/// 4 桁以上の純粋 ASCII 数字へ 3 桁カンマ区切りを付与する（例: `"10000"` → `"10,000"`）。
fn format_with_commas(digits: &str) -> Option<String> {
    if digits.len() < 4 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    let rem = digits.len() % 3;
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (i >= rem) && (i - rem) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    Some(out)
}

/// 単一文字列候補を `ConversionResult` としてラップする（Rewriter 挿入用）。
fn make_synthetic_result(
    reading: &str,
    surface: String,
    role: BaseRole,
    base_cost: i64,
) -> ConversionResult {
    ConversionResult {
        total_cost: base_cost,
        eos_conn_cost: 0,
        segments: vec![ConversionSegment {
            reading: reading.to_string(),
            role: RoleFlag::from_base(role),
            emit_cost: 0,
            conn_cost: 0,
            candidates: vec![(surface, MAX_DICT_PRIORITY)],
            candidate_base_forms: HashMap::new(),
            candidate_roles: HashMap::new(),
            is_unk: false,
        }],
    }
}

/// NumberRewriter:
/// 1. 1 位パス内に 4 桁以上の ASCII 数字セグメントがあれば、3 桁カンマ区切り版（`10,000`）を候補追加。
/// 2. 1 位パス全体が `M月D日` / `H時M分` を含む場合、`M/D` / `H:MM` 短縮表記を候補追加。
pub fn apply_number_rewriter(
    results: &mut Vec<ConversionResult>,
    n_best: usize,
    max_extra: usize,
) {
    if results.is_empty() || max_extra == 0 || n_best < 2 {
        return;
    }
    let top = results[0].clone();
    let mut existing: HashSet<String> = results.iter().map(|r| r.top_conversion()).collect();
    let mut extras: Vec<ConversionResult> = Vec::new();

    // 1) 4 桁以上数字のカンマ区切り版（例: 10000円 -> 10,000円）
    let mut comma_variant = top.clone();
    let mut any_comma = false;
    for seg in &mut comma_variant.segments {
        if let Some((surf, prio)) = seg.candidates.first().cloned()
            && let Some(formatted) = format_with_commas(&surf)
        {
            seg.candidates.insert(0, (formatted, prio));
            any_comma = true;
        }
    }
    if any_comma {
        let s = comma_variant.top_conversion();
        if existing.insert(s) {
            extras.push(comma_variant);
        }
    }

    // 2) M月D日 -> M/D、H時M分 -> H:MM の短縮表記
    let top_text = top.top_conversion();
    if extras.len() < max_extra
        && let Some(short_dt) = rewrite_date_time_shorthand(&top_text)
        && existing.insert(short_dt.clone())
    {
        let full_reading: String = top.segments.iter().map(|s| s.reading.as_str()).collect();
        extras.push(make_synthetic_result(
            &full_reading,
            short_dt,
            BaseRole::Numeral,
            top.total_cost + 1,
        ));
    }

    // 数字・日付/時刻の短縮候補は #2 以降へ差し込む（1 位の通常表記は保持）
    let mut pos = 1usize;
    for ex in extras.into_iter().take(max_extra) {
        if pos >= n_best {
            break;
        }
        if pos <= results.len() {
            results.insert(pos, ex);
        } else {
            results.push(ex);
        }
        pos += 1;
    }
    results.truncate(n_best);
}

/// 文字列中の `M月D日` → `M/D`、`H時M分` → `H:MM`（`0` 埋め 2 桁）を置換する。
fn rewrite_date_time_shorthand(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut changed = false;

    while i < n {
        if chars[i].is_ascii_digit() {
            let mut j = i;
            while j < n && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j < n && matches!(chars[j], '月' | '時') && j + 1 < n && chars[j + 1].is_ascii_digit()
            {
                let sep_char = chars[j];
                let expected_end = if sep_char == '月' { '日' } else { '分' };
                let mut k = j + 1;
                while k < n && chars[k].is_ascii_digit() {
                    k += 1;
                }
                if k < n && chars[k] == expected_end {
                    let num1: String = chars[i..j].iter().collect();
                    let num2: String = chars[j + 1..k].iter().collect();
                    if sep_char == '月' {
                        out.push_str(&num1);
                        out.push('/');
                        out.push_str(&num2);
                    } else {
                        out.push_str(&num1);
                        out.push(':');
                        if num2.len() == 1 {
                            out.push('0');
                        }
                        out.push_str(&num2);
                    }
                    changed = true;
                    i = k + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    changed.then_some(out)
}

/// ひらがなをカタカナへ変換する（非ひらがな文字はそのまま保持）。
pub fn hiragana_to_katakana(s: &str) -> String {
    s.chars()
        .map(|c| {
            let cp = c as u32;
            if (0x3041..=0x3096).contains(&cp) {
                char::from_u32(cp + 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// 文中の「・」（中黒）前後が未登録カタカナ人名・外来語の細切れ変換
/// （例: `友人のでニース・巻くねーアガ`）になっている場合、その前後区間だけをカタカナ化した
/// 救済候補（例: `友人のデニース・マクネーアが`）を上位（#2〜#3）へ挿入する。
pub fn apply_nakaguro_katakana_rescue(results: &mut Vec<ConversionResult>, n_best: usize) {
    if results.is_empty() || n_best < 2 {
        return;
    }
    let top = results[0].clone();
    let segs = &top.segments;
    let is_kana_reading = |s: &str| -> bool {
        !s.is_empty()
            && s.chars()
                .all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
    };
    let is_katakana_surface = |s: &str| -> bool {
        !s.is_empty()
            && s.chars()
                .all(|c| ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー')
    };
    let is_boundary_punct = |s: &str| -> bool {
        matches!(
            s,
            "、" | "。" | "，" | "．" | "！" | "？" | "「" | "」" | "『" | "』" | "（" | "）"
        )
    };
    let is_hard_particle = |seg: &ConversionSegment| -> bool {
        seg.role.base().is_particle()
            && matches!(
                seg.reading.as_str(),
                "の" | "を" | "が" | "は" | "も" | "へ" | "と" | "から" | "まで" | "より"
            )
    };

    let dot_indices: Vec<usize> = segs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (s.top_surface() == "・").then_some(i))
        .collect();
    if dot_indices.is_empty() {
        return;
    }

    let mut existing: HashSet<String> = results.iter().map(|r| r.top_conversion()).collect();
    let mut extras: Vec<ConversionResult> = Vec::new();

    for dot_idx in dot_indices {
        if dot_idx == 0 || dot_idx + 1 >= segs.len() {
            continue;
        }
        // 左側区間を探索
        let mut l = dot_idx;
        let mut l_chars = 0usize;
        while l > 0 {
            let seg = &segs[l - 1];
            let surf = seg.top_surface();
            if is_boundary_punct(surf) || !is_kana_reading(&seg.reading) {
                break;
            }
            if l < dot_idx && is_hard_particle(seg) {
                break;
            }
            let seg_len = seg.reading.chars().count();
            if l < dot_idx && l_chars + seg_len > 10 {
                break;
            }
            // 既に左に漢字名詞が来た場合は止める（例: 友人 の [で にーす]）
            if l < dot_idx
                && seg.role.base().is_common_noun()
                && !is_katakana_surface(surf)
                && seg_len >= 2
            {
                break;
            }
            l -= 1;
            l_chars += seg_len;
            if is_katakana_surface(surf) && seg_len >= 4 {
                break;
            }
        }
        // 右側区間を探索
        let mut r = dot_idx + 1;
        let mut r_chars = 0usize;
        while r < segs.len() {
            let seg = &segs[r];
            let surf = seg.top_surface();
            if is_boundary_punct(surf) || !is_kana_reading(&seg.reading) {
                break;
            }
            if r > dot_idx + 1 && is_hard_particle(seg) {
                break;
            }
            let seg_len = seg.reading.chars().count();
            if r > dot_idx + 1 && r_chars + seg_len > 10 {
                break;
            }
            if r > dot_idx + 1
                && seg.role.base().is_common_noun()
                && !is_katakana_surface(surf)
                && seg_len >= 3
            {
                break;
            }
            r += 1;
            r_chars += seg_len;
            if is_katakana_surface(surf) && seg_len >= 4 {
                break;
            }
        }

        let left_segs = &segs[l..dot_idx];
        let right_segs = &segs[dot_idx + 1..r];
        if left_segs.is_empty() || right_segs.is_empty() {
            continue;
        }
        // すでに左右とも単一のカタカナ表記なら救済不要（例: ジョン・レノン）
        let left_clean = left_segs.len() == 1 && is_katakana_surface(left_segs[0].top_surface());
        let right_clean =
            right_segs.len() == 1 && is_katakana_surface(right_segs[0].top_surface());
        if left_clean && right_clean {
            continue;
        }

        let left_reading: String = left_segs.iter().map(|s| s.reading.as_str()).collect();
        let right_reading: String = right_segs.iter().map(|s| s.reading.as_str()).collect();
        let left_kata = hiragana_to_katakana(&left_reading);
        let right_kata = hiragana_to_katakana(&right_reading);

        let build_rescued = |r_kata: String, trailing_particle: Option<char>| -> ConversionResult {
            let mut new_segs: Vec<ConversionSegment> = Vec::with_capacity(segs.len());
            new_segs.extend_from_slice(&segs[..l]);
            let combined_reading = format!("{left_reading}・{right_reading}");
            let combined_surf = format!("{left_kata}・{r_kata}");
            new_segs.push(ConversionSegment {
                reading: combined_reading,
                role: RoleFlag::from_base(BaseRole::Person),
                emit_cost: 0,
                conn_cost: 0,
                candidates: vec![(combined_surf, MAX_DICT_PRIORITY)],
                candidate_base_forms: HashMap::new(),
                candidate_roles: HashMap::new(),
                is_unk: false,
            });
            if let Some(p_ch) = trailing_particle {
                let ps = p_ch.to_string();
                new_segs.push(ConversionSegment {
                    reading: ps.clone(),
                    role: RoleFlag::from_base(BaseRole::CaseParticle),
                    emit_cost: 0,
                    conn_cost: 0,
                    candidates: vec![(ps, MAX_DICT_PRIORITY)],
                    candidate_base_forms: HashMap::new(),
                    candidate_roles: HashMap::new(),
                    is_unk: false,
                });
            }
            new_segs.extend_from_slice(&segs[r..]);
            ConversionResult {
                total_cost: top.total_cost + 1,
                eos_conn_cost: top.eos_conn_cost,
                segments: new_segs,
            }
        };

        // 末尾の 1 文字が格助詞・係助詞（例: `まくねーあが` -> `マクネーア` + `が`）の場合も生成
        let right_chars_vec: Vec<char> = right_reading.chars().collect();
        if right_chars_vec.len() >= 3
            && let Some(&last_ch) = right_chars_vec.last()
            && matches!(last_ch, 'が' | 'は' | 'を' | 'に' | 'の' | 'と' | 'も' | 'で')
        {
            let stem_reading: String = right_chars_vec[..right_chars_vec.len() - 1]
                .iter()
                .collect();
            let cand = build_rescued(hiragana_to_katakana(&stem_reading), Some(last_ch));
            let s = cand.top_conversion();
            if existing.insert(s) {
                extras.push(cand);
            }
        }

        let cand_full = build_rescued(right_kata, None);
        let s_full = cand_full.top_conversion();
        if existing.insert(s_full) {
            extras.push(cand_full);
        }
    }

    if extras.is_empty() {
        return;
    }
    let mut pos = results.len().min(1);
    for ex in extras.into_iter().take(2) {
        if pos >= n_best {
            break;
        }
        results.insert(pos, ex);
        pos += 1;
    }
    results.truncate(n_best);
}

/// TransliterationRewriter:
/// 短い入力（`<= max_input_chars`）で、Top-N 内に全カタカナ（または全ひらがな）候補が
/// 存在しない場合、末尾スロットにフォールバック候補を追加する。
/// また、入力に長音 `ー` を含み Top-1 が 2 セグメント以上に細切れになっている場合は、
/// カタカナ候補を優先的に Top-5 内へ差し込む。
pub fn apply_transliteration_rewriter(
    input: &str,
    results: &mut Vec<ConversionResult>,
    n_best: usize,
    max_input_chars: usize,
) {
    if results.is_empty() || n_best < 2 {
        return;
    }
    let char_len = input.chars().count();
    if char_len == 0 || char_len > max_input_chars {
        return;
    }
    let has_hiragana = input.chars().any(|c| ('\u{3041}'..='\u{3096}').contains(&c));
    if !has_hiragana {
        return;
    }

    let base_cost = results[0].total_cost + 1;
    let mut existing: HashSet<String> = results.iter().map(|r| r.top_conversion()).collect();
    let mut extras: Vec<ConversionResult> = Vec::new();

    let kata = hiragana_to_katakana(input);
    if existing.insert(kata.clone()) {
        extras.push(make_synthetic_result(input, kata, BaseRole::Noun, base_cost));
    }
    if existing.insert(input.to_string()) {
        extras.push(make_synthetic_result(
            input,
            input.to_string(),
            BaseRole::Noun,
            base_cost + 1,
        ));
    }

    if extras.is_empty() {
        return;
    }

    // 長音「ー」を含む短い語が複数セグメントへ細切れになっている場合は上位（#2〜#3）へ救済挿入、
    // それ以外は Top-N の末尾スロットへ追加して既存の変換パスを邪魔しない。
    let has_prolonged = input.contains('ー');
    let is_fragmented = results[0].segments.len() >= 2;
    if has_prolonged && is_fragmented && char_len <= 12 {
        let insert_pos = results.len().min(2);
        let kata_res = extras.remove(0);
        results.insert(insert_pos, kata_res);
        results.truncate(n_best);
    }

    if !extras.is_empty() {
        insert_tail_extras(results, extras, n_best, 2);
    }
}

/// SymbolRewriter:
/// 入力全体が `config/decoder_style_rules.json` の `symbol_rewriter.entries` の読みに
/// 完全一致する場合、記号候補を上位（#2〜）へ挿入する。
pub fn apply_symbol_rewriter(
    input: &str,
    results: &mut Vec<ConversionResult>,
    n_best: usize,
    entries: &HashMap<String, Vec<String>>,
) {
    let Some(symbols) = entries.get(input) else {
        return;
    };
    if results.is_empty() || n_best < 2 {
        return;
    }
    let base_cost = results[0].total_cost + 1;
    let mut existing: HashSet<String> = results.iter().map(|r| r.top_conversion()).collect();
    let mut extras: Vec<ConversionResult> = Vec::new();
    for sym in symbols {
        if existing.insert(sym.clone()) {
            extras.push(make_synthetic_result(
                input,
                sym.clone(),
                BaseRole::Symbol,
                base_cost,
            ));
        }
    }
    if extras.is_empty() {
        return;
    }
    // 記号読み完全一致時は #2 以降へ差し込む（1 位の通常変換は保持）
    let mut pos = 1usize;
    for ex in extras {
        if pos >= n_best {
            break;
        }
        if pos <= results.len() {
            results.insert(pos, ex);
        } else {
            results.push(ex);
        }
        pos += 1;
    }
    results.truncate(n_best);
}

/// 追加候補を Top-N の空き枠へ追加する（既存の変換パスは上書きしない）。
fn insert_tail_extras(
    results: &mut Vec<ConversionResult>,
    extras: Vec<ConversionResult>,
    n_best: usize,
    max_extra: usize,
) {
    for ex in extras.into_iter().take(max_extra) {
        if results.len() < n_best {
            results.push(ex);
        } else {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_result(reading: &str, surf: &str, cost: i64) -> ConversionResult {
        make_synthetic_result(reading, surf.to_string(), BaseRole::Noun, cost)
    }

    #[test]
    fn number_rewriter_adds_commas_and_datetime_shorthand() {
        let mut r1 = vec![dummy_result("10000", "10000", 1000)];
        apply_number_rewriter(&mut r1, 5, 2);
        let surfs1: Vec<String> = r1.iter().map(|r| r.top_conversion()).collect();
        assert_eq!(surfs1, vec!["10000", "10,000"]);

        let mut r2 = vec![dummy_result("3がつ15にち", "3月15日", 1000)];
        apply_number_rewriter(&mut r2, 5, 2);
        let surfs2: Vec<String> = r2.iter().map(|r| r.top_conversion()).collect();
        assert_eq!(surfs2, vec!["3月15日", "3/15"]);

        let mut r3 = vec![dummy_result("10じ5ふん", "10時5分", 1000)];
        apply_number_rewriter(&mut r3, 5, 2);
        let surfs3: Vec<String> = r3.iter().map(|r| r.top_conversion()).collect();
        assert_eq!(surfs3, vec!["10時5分", "10:05"]);
    }

    #[test]
    fn transliteration_rewriter_rescues_fragmented_katakana_word() {
        let fragmented = ConversionResult {
            total_cost: 5000,
            eos_conn_cost: 0,
            segments: vec![
                ConversionSegment {
                    reading: "で".into(),
                    role: RoleFlag::from_base(BaseRole::CaseParticle),
                    emit_cost: 0,
                    conn_cost: 0,
                    candidates: vec![("で".into(), MAX_DICT_PRIORITY)],
                    candidate_base_forms: HashMap::new(),
                    candidate_roles: HashMap::new(),
                    is_unk: false,
                },
                ConversionSegment {
                    reading: "にーす".into(),
                    role: RoleFlag::from_base(BaseRole::Place),
                    emit_cost: 0,
                    conn_cost: 0,
                    candidates: vec![("ニース".into(), MAX_DICT_PRIORITY)],
                    candidate_base_forms: HashMap::new(),
                    candidate_roles: HashMap::new(),
                    is_unk: false,
                },
            ],
        };
        let mut results = vec![fragmented, dummy_result("でにーす", "出ニース", 6000)];
        apply_transliteration_rewriter("でにーす", &mut results, 5, 16);
        let surfs: Vec<String> = results.iter().map(|r| r.top_conversion()).collect();
        assert!(surfs.contains(&"デニース".to_string()));
        assert!(surfs.contains(&"でにーす".to_string()));
    }

    #[test]
    fn symbol_rewriter_inserts_symbols_after_top1() {
        let mut entries = HashMap::new();
        entries.insert(
            "やじるし".to_string(),
            vec!["→".to_string(), "←".to_string()],
        );
        let mut results = vec![dummy_result("やじるし", "矢印", 1000)];
        apply_symbol_rewriter("やじるし", &mut results, 5, &entries);
        let surfs: Vec<String> = results.iter().map(|r| r.top_conversion()).collect();
        assert_eq!(surfs, vec!["矢印", "→", "←"]);
    }
}
