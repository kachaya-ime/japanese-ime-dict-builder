//! 変換結果に含まれる連続数詞ノードを自然な数値表記へ正規化するモジュール。
//!
//! 主な処理:
//! 1. `[数詞(1..=9)] + [じゅう(助数詞可能: 重)] + [数詞(1..=9)]` の誤分割を数詞列として救済（例: `4重5` -> `45`）
//! 2. 連続する `名詞-数詞` ノードを 1 ノードへマージし、アラビア数字・漢数字の候補を生成（例: `十5` -> `15` / `十五`）
//! 3. 助数詞直前の `く`(名詞-数詞) でひらがな `"く"` が先頭になっている場合に `"9"` を先頭へ昇格（例: `く月` -> `9月`）

use crate::models::{ConversionResult, ConversionSegment};
use crate::span_dict::{BaseRole, RoleFlag};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumToken {
    Digit(u64),      // 0..=9
    SmallUnit(u64),  // 10, 100, 1000
    LargeUnit(u64),  // 10_000, 100_000_000, 1_000_000_000_000
    Compound(u64),   // すでに複合数値になっているノード (例: 20, 300, 2000)
}

fn parse_surface_arabic(s: &str) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    let mut val: u64 = 0;
    for c in s.chars() {
        let d = match c {
            '0'..='9' => (c as u32 - '0' as u32) as u64,
            '０'..='９' => (c as u32 - '０' as u32) as u64,
            _ => return None,
        };
        val = val.checked_mul(10)?.checked_add(d)?;
    }
    Some(val)
}

fn parse_seg_num_token(seg: &ConversionSegment) -> Option<NumToken> {
    if seg.role.base() != BaseRole::Numeral {
        return None;
    }
    // 1. 読みから基本的な日本語数詞トークンを判定
    match seg.reading.as_str() {
        "ぜろ" | "れい" | "まる" => return Some(NumToken::Digit(0)),
        "いち" | "いっ" => return Some(NumToken::Digit(1)),
        "に" => return Some(NumToken::Digit(2)),
        "さん" => return Some(NumToken::Digit(3)),
        "よん" | "よ" | "し" => return Some(NumToken::Digit(4)),
        "ご" => return Some(NumToken::Digit(5)),
        "ろく" | "ろっ" => return Some(NumToken::Digit(6)),
        "なな" | "しち" => return Some(NumToken::Digit(7)),
        "はち" | "はっ" => return Some(NumToken::Digit(8)),
        "きゅう" | "く" => return Some(NumToken::Digit(9)),
        "じゅう" | "じゅっ" | "じっ" => return Some(NumToken::SmallUnit(10)),
        "ひゃく" | "びゃく" | "ぴゃく" | "ひゃっ" | "びゃっ" | "ぴゃっ" => {
            return Some(NumToken::SmallUnit(100));
        }
        "せん" | "ぜん" => return Some(NumToken::SmallUnit(1000)),
        "まん" => return Some(NumToken::LargeUnit(10_000)),
        "おく" => return Some(NumToken::LargeUnit(100_000_000)),
        "ちょう" => return Some(NumToken::LargeUnit(1_000_000_000_000)),
        _ => {}
    }

    // 2. すでに複合数詞（例: にじゅう -> 20, さんびゃく -> 300）として登録されているノード
    for (surf, _) in &seg.candidates {
        if let Some(v) = parse_surface_arabic(surf) {
            return Some(if v <= 9 {
                NumToken::Digit(v)
            } else {
                NumToken::Compound(v)
            });
        }
    }
    None
}

fn eval_num_tokens(tokens: &[NumToken]) -> Option<u64> {
    if tokens.is_empty() {
        return None;
    }

    // 位取りを含まず、すべて 1 桁の数字なら桁連結（例: さん ぜろ ぜろ -> 300）
    let all_digits = tokens.iter().all(|t| matches!(t, NumToken::Digit(_)));
    if all_digits {
        let mut acc: u64 = 0;
        for t in tokens {
            if let NumToken::Digit(d) = *t {
                acc = acc.checked_mul(10)?.checked_add(d)?;
            }
        }
        return Some(acc);
    }

    let mut total: u64 = 0;
    let mut section: u64 = 0;
    let mut current: Option<u64> = None;

    for &tok in tokens {
        match tok {
            NumToken::Digit(d) => {
                if current.is_some() {
                    // 連続する 1 桁数字が位取りありの中に混ざる場合は異常（例: 2026 など別形式は除外）
                    return None;
                }
                current = Some(d);
            }
            NumToken::Compound(v) => {
                if current.is_some() {
                    return None;
                }
                section = section.checked_add(v)?;
            }
            NumToken::SmallUnit(u) => {
                let coeff = current.take().unwrap_or(1);
                if coeff == 0 || coeff > 9 {
                    return None;
                }
                section = section.checked_add(coeff.checked_mul(u)?)?;
            }
            NumToken::LargeUnit(u) => {
                if let Some(d) = current.take() {
                    section = section.checked_add(d)?;
                }
                let mult = if section == 0 { 1 } else { section };
                total = total.checked_add(mult.checked_mul(u)?)?;
                section = 0;
            }
        }
    }

    if let Some(d) = current {
        section = section.checked_add(d)?;
    }
    total.checked_add(section)
}

/// 整数値を一般的な漢数字表記へ変換する（例: 45 -> "四十五", 15 -> "十五", 300 -> "三百"）。
pub fn to_kanji_numeral(mut n: u64) -> String {
    if n == 0 {
        return "零".to_string();
    }
    const DIGITS: [char; 10] = ['〇', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
    const SMALL: [(u64, char); 3] = [(1000, '千'), (100, '百'), (10, '十')];
    const LARGE: [(u64, char); 3] = [
        (1_000_000_000_000, '兆'),
        (100_000_000, '億'),
        (10_000, '万'),
    ];

    fn format_under_10000(mut v: u64, out: &mut String) {
        for (unit, ch) in SMALL {
            let d = v / unit;
            v %= unit;
            if d > 0 {
                if d > 1 {
                    out.push(DIGITS[d as usize]);
                }
                out.push(ch);
            }
        }
        if v > 0 {
            out.push(DIGITS[v as usize]);
        }
    }

    let mut out = String::new();
    for (unit, ch) in LARGE {
        let block = n / unit;
        n %= unit;
        if block > 0 {
            format_under_10000(block, &mut out);
            out.push(ch);
        }
    }
    if n > 0 {
        format_under_10000(n, &mut out);
    }
    out
}

fn is_juu_heavy_between_digits(segs: &[ConversionSegment], idx: usize) -> bool {
    if idx == 0 || idx + 1 >= segs.len() {
        return false;
    }
    if segs[idx].reading != "じゅう" || segs[idx].role.base() != BaseRole::Counter {
        return false;
    }
    matches!(parse_seg_num_token(&segs[idx - 1]), Some(NumToken::Digit(1..=9)))
        && matches!(parse_seg_num_token(&segs[idx + 1]), Some(NumToken::Digit(1..=9)))
}

fn is_counter_after_sokuon(next_seg: &ConversionSegment) -> bool {
    let next_surf = next_seg.top_surface();
    next_seg.role.base() == BaseRole::Counter
        || matches!(
            next_surf,
            "曲" | "個" | "回" | "本" | "冊" | "枚" | "件" | "社" | "杯" | "発" | "周" | "階"
                | "歳" | "才" | "ヶ月" | "か月" | "週間" | "分" | "秒" | "分間" | "時間"
                | "秒間" | "年間" | "日間" | "ヶ月間" | "か月間" | "点" | "軒" | "台" | "頭"
                | "匹" | "羽" | "着" | "足" | "組" | "通" | "票" | "勝" | "敗" | "章" | "巻"
                | "話" | "期" | "級" | "段" | "チャンネル" | "ch"
        )
        || (matches!(
            next_seg.reading.as_str(),
            "ぷん" | "ぷんかん" | "ふん" | "ふんかん"
        ) && next_seg
            .candidates
            .iter()
            .any(|(s, _)| matches!(s.as_str(), "分" | "分間")))
}

fn is_sokuon_ten_before_counter(segs: &[ConversionSegment], idx: usize) -> bool {
    if idx + 1 >= segs.len() {
        return false;
    }
    matches!(segs[idx].reading.as_str(), "じゅっ" | "じっ")
        && is_counter_after_sokuon(&segs[idx + 1])
}

fn is_month_seg(seg: &ConversionSegment) -> bool {
    let top = seg.top_surface();
    top == "月"
        || (top.ends_with('月')
            && top.chars().next().is_some_and(|c| {
                c.is_ascii_digit()
                    || matches!(c, '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十')
            }))
}

fn is_month_ctx(out: &[ConversionSegment]) -> bool {
    if out.last().is_some_and(is_month_seg) {
        return true;
    }
    if out.len() >= 2
        && out.last().is_some_and(|p| p.top_surface() == "/")
        && parse_surface_arabic(out[out.len() - 2].top_surface())
            .is_some_and(|m| (1..=12).contains(&m))
    {
        return true;
    }
    out.len() >= 2
        && out.last().is_some_and(|p| {
            matches!(p.top_surface(), "から" | "〜" | "～" | "-" | "−" | "ー")
        })
        && out[out.len() - 2].top_surface().ends_with('日')
        && out[out.len() - 2]
            .top_surface()
            .chars()
            .next()
            .is_some_and(|c| {
                c.is_ascii_digit()
                    || matches!(c, '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十')
            })
}

fn is_after_hyphen_num(out: &[ConversionSegment]) -> bool {
    out.len() >= 2
        && out
            .last()
            .is_some_and(|p| matches!(p.top_surface(), "-" | "−" | "/" | ":" | "："))
        && out[out.len() - 2]
            .top_surface()
            .chars()
            .last()
            .is_some_and(|c| c.is_ascii_digit() || ('０'..='９').contains(&c))
}

fn is_after_decimal_point(out: &[ConversionSegment]) -> bool {
    out.len() >= 2
        && out
            .last()
            .is_some_and(|p| matches!(p.top_surface(), "." | "．"))
        && out[out.len() - 2]
            .top_surface()
            .chars()
            .last()
            .is_some_and(|c| c.is_ascii_digit() || ('０'..='９').contains(&c))
}

fn single_digit_from_reading(reading: &str) -> Option<&'static str> {
    match reading {
        "ぜろ" | "れい" => Some("0"),
        "いち" => Some("1"),
        "に" => Some("2"),
        "さん" => Some("3"),
        "よん" | "し" => Some("4"),
        "ご" => Some("5"),
        "ろく" => Some("6"),
        "なな" | "しち" => Some("7"),
        "はち" => Some("8"),
        "きゅう" | "く" => Some("9"),
        _ => None,
    }
}

fn normalize_result(res: &mut ConversionResult) {
    let n = res.segments.len();
    if n == 0 {
        return;
    }

    let mut out: Vec<ConversionSegment> = Vec::with_capacity(n);
    let mut i = 0;

    while i < n {
        // 小数点（例: `1.`）直後の 1 桁ひらがな数詞をアラビア数字へ昇格（例: `1.にm` -> `1.2m`）
        if is_after_decimal_point(&out)
            && res.segments[i]
                .candidates
                .first()
                .is_none_or(|c| c.1 <= crate::models::MAX_DICT_PRIORITY)
            && let Some(digit) = single_digit_from_reading(res.segments[i].reading.as_str())
        {
            let mut seg = res.segments[i].clone();
            let already_ascii_digits = seg
                .candidates
                .first()
                .is_some_and(|c| !c.0.is_empty() && c.0.bytes().all(|b| b.is_ascii_digit()));
            if !already_ascii_digits {
                let top_prio = seg
                    .candidates
                    .first()
                    .map(|c| c.1)
                    .unwrap_or(crate::models::MAX_DICT_PRIORITY);
                seg.candidates.retain(|(s, _)| s != digit);
                for (_, p) in &mut seg.candidates {
                    *p = p.saturating_sub(400);
                }
                for rf in seg.candidate_roles.values_mut() {
                    *rf &= !crate::span_dict::RoleFlag::ATTR_PREFER_KANA;
                }
                let num_role = RoleFlag::from_base(BaseRole::Numeral).as_u8();
                seg.role = RoleFlag::from_base(BaseRole::Numeral);
                seg.candidate_roles.insert(digit.to_string(), num_role);
                seg.candidates.insert(0, (digit.to_string(), top_prio));
            }
            out.push(seg);
            i += 1;
            continue;
        }
        // 和語日数＋「め」/「かかん」（例: `みっ` + `かめ` -> `3日目`, `ふつ` + `かかん` -> `2日間`, `な` + `の` + `かかん` -> `7日間`）
        if i + 2 < n
            && res.segments[i].reading == "な"
            && res.segments[i + 1].reading == "の"
            && matches!(res.segments[i + 2].reading.as_str(), "かめ" | "かかん")
        {
            let is_kan = res.segments[i + 2].reading == "かかん";
            let (rd, arabic_day, kanji_day) = if is_kan {
                ("なのかかん", "7日間", "七日間")
            } else {
                ("なのかめ", "7日目", "七日目")
            };
            let seg = &res.segments[i];
            let num_role = RoleFlag::from_base(BaseRole::Numeral).as_u8();
            let mut cand_roles = std::collections::HashMap::new();
            cand_roles.insert(arabic_day.to_string(), num_role);
            cand_roles.insert(kanji_day.to_string(), num_role);
            out.push(ConversionSegment {
                reading: rd.to_string(),
                role: RoleFlag::from_base(BaseRole::Numeral),
                emit_cost: seg.emit_cost,
                conn_cost: seg.conn_cost,
                candidates: vec![
                    (arabic_day.to_string(), crate::models::MAX_DICT_PRIORITY),
                    (kanji_day.to_string(), crate::models::MAX_DICT_PRIORITY - 200),
                ],
                candidate_base_forms: std::collections::HashMap::new(),
                candidate_roles: cand_roles,
                is_unk: false,
            });
            i += 3;
            continue;
        }
        if i + 1 < n && matches!(res.segments[i + 1].reading.as_str(), "かめ" | "かかん") {
            let is_kan = res.segments[i + 1].reading == "かかん";
            let split2_day_suf = match res.segments[i].reading.as_str() {
                "ふつ" => Some(if is_kan {
                    ("ふつかかん", "2日間", "二日間")
                } else {
                    ("ふつかめ", "2日目", "二日目")
                }),
                "みっ" => Some(if is_kan {
                    ("みっかかん", "3日間", "三日間")
                } else {
                    ("みっかめ", "3日目", "三日目")
                }),
                "よっ" => Some(if is_kan {
                    ("よっかかん", "4日間", "四日間")
                } else {
                    ("よっかめ", "4日目", "四日目")
                }),
                "いつ" => Some(if is_kan {
                    ("いつかかん", "5日間", "五日間")
                } else {
                    ("いつかめ", "5日目", "五日目")
                }),
                "むい" => Some(if is_kan {
                    ("むいかかん", "6日間", "六日間")
                } else {
                    ("むいかめ", "6日目", "六日目")
                }),
                "なの" => Some(if is_kan {
                    ("なのかかん", "7日間", "七日間")
                } else {
                    ("なのかめ", "7日目", "七日目")
                }),
                "よう" => Some(if is_kan {
                    ("ようかかん", "8日間", "八日間")
                } else {
                    ("ようかめ", "8日目", "八日目")
                }),
                "ここの" => Some(if is_kan {
                    ("ここのかかん", "9日間", "九日間")
                } else {
                    ("ここのかめ", "9日目", "九日目")
                }),
                "とお" => Some(if is_kan {
                    ("とおかかん", "10日間", "十日間")
                } else {
                    ("とおかめ", "10日目", "十日目")
                }),
                "はつ" => Some(if is_kan {
                    ("はつかかん", "20日間", "二十日間")
                } else {
                    ("はつかめ", "20日目", "二十日目")
                }),
                _ => None,
            };
            if let Some((rd, arabic_day, kanji_day)) = split2_day_suf {
                let seg = &res.segments[i];
                let num_role = RoleFlag::from_base(BaseRole::Numeral).as_u8();
                let mut cand_roles = std::collections::HashMap::new();
                cand_roles.insert(arabic_day.to_string(), num_role);
                cand_roles.insert(kanji_day.to_string(), num_role);
                out.push(ConversionSegment {
                    reading: rd.to_string(),
                    role: RoleFlag::from_base(BaseRole::Numeral),
                    emit_cost: seg.emit_cost,
                    conn_cost: seg.conn_cost,
                    candidates: vec![
                        (arabic_day.to_string(), crate::models::MAX_DICT_PRIORITY),
                        (kanji_day.to_string(), crate::models::MAX_DICT_PRIORITY - 200),
                    ],
                    candidate_base_forms: std::collections::HashMap::new(),
                    candidate_roles: cand_roles,
                    is_unk: false,
                });
                i += 2;
                continue;
            }
        }
        // `月` / `11月` / `5/` 直後の 2 スパン和語日付（例: `つい` + `たち` -> `1日`, `ここの` + `か` -> `9日`）
        // および独立した `つい` + `たち`（直後が数詞/助詞/記号/文末、例: `1日18時間`）
        // ※`ここの` は数詞扱いになり得るため、`parse_seg_num_token` より先に処理する
        let tsuitachi_standalone = i + 1 < n
            && res.segments[i].reading == "つい"
            && res.segments[i + 1].reading == "たち"
            && res.segments.get(i + 2).is_none_or(|n2| {
                matches!(
                    n2.role.base(),
                    BaseRole::Numeral
                        | BaseRole::CaseParticle
                        | BaseRole::TopicParticle
                        | BaseRole::Symbol
                )
            });
        if (is_month_ctx(&out) || tsuitachi_standalone) && i + 1 < n {
            let split2_day = if res.segments[i].reading == "つい"
                && res.segments[i + 1].reading == "たち"
            {
                Some(("ついたち", "1日", "一日"))
            } else if res.segments[i + 1].reading == "か" {
                match res.segments[i].reading.as_str() {
                    "ふつ" => Some(("ふつか", "2日", "二日")),
                    "みっ" => Some(("みっか", "3日", "三日")),
                    "よっ" => Some(("よっか", "4日", "四日")),
                    "いつ" => Some(("いつか", "5日", "五日")),
                    "むい" => Some(("むいか", "6日", "六日")),
                    "なの" => Some(("なのか", "7日", "七日")),
                    "よう" => Some(("ようか", "8日", "八日")),
                    "ここの" => Some(("ここのか", "9日", "九日")),
                    "とお" => Some(("とおか", "10日", "十日")),
                    "はつ" => Some(("はつか", "20日", "二十日")),
                    _ => None,
                }
            } else {
                None
            };
            if let Some((rd, arabic_day, kanji_day)) = split2_day {
                let seg = &res.segments[i];
                let num_role = RoleFlag::from_base(BaseRole::Numeral).as_u8();
                let mut cand_roles = std::collections::HashMap::new();
                cand_roles.insert(arabic_day.to_string(), num_role);
                cand_roles.insert(kanji_day.to_string(), num_role);
                out.push(ConversionSegment {
                    reading: rd.to_string(),
                    role: RoleFlag::from_base(BaseRole::Numeral),
                    emit_cost: seg.emit_cost,
                    conn_cost: seg.conn_cost,
                    candidates: vec![
                        (arabic_day.to_string(), crate::models::MAX_DICT_PRIORITY),
                        (kanji_day.to_string(), crate::models::MAX_DICT_PRIORITY - 200),
                    ],
                    candidate_base_forms: std::collections::HashMap::new(),
                    candidate_roles: cand_roles,
                    is_unk: false,
                });
                i += 2;
                continue;
            }
        }
        let first_tok_opt = parse_seg_num_token(&res.segments[i]).or_else(|| {
            if is_after_hyphen_num(&out)
                && res.segments[i].reading == "に"
                && i + 1 < n
                && parse_seg_num_token(&res.segments[i + 1]).is_some()
            {
                Some(NumToken::Digit(2))
            } else {
                None
            }
        });
        if let Some(first_tok) = first_tok_opt {
            // 連続する数詞（および間に挟まった "じゅう(重)"・助数詞前の "じゅっ"/"じっ"）を収集
            let start = i;
            let mut tokens = vec![first_tok];
            i += 1;
            while i < n {
                if let Some(tok) = parse_seg_num_token(&res.segments[i]) {
                    tokens.push(tok);
                    i += 1;
                } else if is_juu_heavy_between_digits(&res.segments, i)
                    || is_sokuon_ten_before_counter(&res.segments, i)
                {
                    tokens.push(NumToken::SmallUnit(10));
                    i += 1;
                } else {
                    break;
                }
            }

            let run_len = i - start;
            let after_decimal_point = out.last().is_some_and(|p| p.top_surface() == ".");
            let all_digits = tokens.iter().all(|t| matches!(t, NumToken::Digit(_)));
            let is_ambiguous_two_digit_ni = all_digits
                && run_len == 2
                && res.segments[start + 1].reading == "に"
                && !matches!(tokens.first(), Some(NumToken::Digit(0)))
                && !out.last().is_some_and(|p| {
                    matches!(p.top_surface(), ":" | "：" | "-" | "−" | "ー" | "/" | "." | "．")
                })
                && !res.segments.get(i).is_some_and(|nx| {
                    matches!(nx.role.base(), BaseRole::Counter | BaseRole::Numeral)
                        || matches!(
                            nx.top_surface(),
                            ":" | "：" | "-" | "−" | "ー" | "/" | "." | "．"
                        )
                });
            let starts_with_particle_ni = all_digits
                && res.segments[start].reading == "に"
                && out.last().is_some_and(|p| {
                    matches!(
                        p.role.base(),
                        BaseRole::Noun
                            | BaseRole::SahenNoun
                            | BaseRole::TempNoun
                            | BaseRole::Counter
                            | BaseRole::Suffix
                            | BaseRole::Place
                            | BaseRole::Proper
                    )
                });
            if !after_decimal_point
                && !is_ambiguous_two_digit_ni
                && !starts_with_particle_ni
                && run_len >= 2
                && let Some(val) = eval_num_tokens(&tokens)
            {
                let first_seg = &res.segments[start];
                let mut merged_reading = String::new();
                let mut emit_sum: i32 = 0;
                for s in &res.segments[start..i] {
                    merged_reading.push_str(&s.reading);
                    emit_sum = emit_sum.saturating_add(s.emit_cost);
                }

                let cands = if all_digits && matches!(tokens.first(), Some(NumToken::Digit(0))) {
                    let mut padded = String::with_capacity(tokens.len());
                    for t in &tokens {
                        if let NumToken::Digit(d) = *t {
                            padded.push((b'0' + d as u8) as char);
                        }
                    }
                    vec![(padded, crate::models::MAX_DICT_PRIORITY)]
                } else {
                    format_numeral_candidates(val)
                };
                let num_role = crate::span_dict::RoleFlag::from_base(
                    crate::span_dict::BaseRole::Numeral,
                )
                .as_u8();
                let mut cand_roles = std::collections::HashMap::with_capacity(cands.len());
                for (sf, _) in &cands {
                    cand_roles.insert(sf.clone(), num_role);
                }

                out.push(ConversionSegment {
                    reading: merged_reading,
                    role: RoleFlag::from_base(BaseRole::Numeral),
                    emit_cost: emit_sum,
                    conn_cost: first_seg.conn_cost,
                    candidates: cands,
                    candidate_base_forms: std::collections::HashMap::new(),
                    candidate_roles: cand_roles,
                    is_unk: false,
                });
                continue;
            }

            // 単一数詞ノード（または評価不能な数詞列）はそのまま出力
            for idx in start..i {
                let mut seg = res.segments[idx].clone();
                // 単一数詞ノードの直後が助数詞（年/月/日/時/分/歳/人/円/倍/回/個/点 等）の場合、
                // 慣用熟語を除きアラビア数字表記を 1 位へ昇格する（漢数字は 2 位以降に保持）
                if run_len == 1
                    && idx + 1 < n
                    && seg
                        .candidates
                        .first()
                        .is_none_or(|c| c.1 <= crate::models::MAX_DICT_PRIORITY)
                    && let Some(val) = eval_num_tokens(&tokens)
                {
                    let next_seg = &res.segments[idx + 1];
                    let next_surf = next_seg.top_surface();
                    let is_counter_next = next_seg.role.base() == BaseRole::Counter
                        || matches!(
                            next_surf,
                            "年" | "月" | "日" | "時" | "分" | "秒" | "歳" | "才" | "人" | "円"
                                | "倍" | "回" | "個" | "点" | "番" | "位" | "件" | "社" | "名"
                                | "巻" | "話" | "章" | "期" | "条" | "号" | "割" | "％" | "%"
                                | "代" | "台" | "℃" | "メートル" | "キロ" | "パーセント"
                                | "分間" | "時間" | "秒間" | "年間" | "日間" | "週間"
                                | "ヶ月" | "か月" | "ヶ月間" | "か月間" | "試合" | "種類"
                        );
                    let is_idiomatic_kanji = (val == 1
                        && matches!(next_surf, "番" | "度" | "時" | "部" | "方" | "つ" | "人"))
                        || (val == 2 && matches!(next_surf, "度" | "つ" | "人"));
                    if is_counter_next && !is_idiomatic_kanji {
                        // 既に半角 ASCII 数字（例: "000", "09", "00" のゼロ埋め表記含む）または
                        // 万/億/兆の混合表記・単位語（例: "30億", "2万", "18.4万円" の "万"）が先頭なら上書きしない
                        let already_formatted_digits = seg.candidates.first().is_some_and(|c| {
                            !c.0.is_empty()
                                && (c.0.bytes().all(|b| b.is_ascii_digit())
                                    || matches!(c.0.as_str(), "万" | "億" | "兆")
                                    || (c.0.as_bytes()[0].is_ascii_digit()
                                        && c.0.chars().all(|ch| {
                                            ch.is_ascii_digit()
                                                || matches!(ch, '万' | '億' | '兆')
                                        })))
                        });
                        let arabic = val.to_string();
                        if !already_formatted_digits
                            && seg.candidates.first().is_none_or(|c| c.0 != arabic)
                        {
                            let top_prio = seg
                                .candidates
                                .first()
                                .map(|c| c.1)
                                .unwrap_or(crate::models::MAX_DICT_PRIORITY);
                            seg.candidates.retain(|(s, _)| s != &arabic);
                            for (_, p) in &mut seg.candidates {
                                *p = p.saturating_sub(400);
                            }
                            for rf in seg.candidate_roles.values_mut() {
                                *rf &= !crate::span_dict::RoleFlag::ATTR_PREFER_KANA;
                            }
                            let num_role = crate::span_dict::RoleFlag::from_base(
                                crate::span_dict::BaseRole::Numeral,
                            )
                            .as_u8();
                            seg.candidate_roles.insert(arabic.clone(), num_role);
                            seg.candidates.insert(0, (arabic, top_prio));
                        }
                    }
                }
                out.push(seg);
            }
        } else {
            let mut seg = res.segments[i].clone();
            // `[2..=9]` + `10<助数詞>`（例: `に`+`10分` -> `20分`, `3`+`10分` -> `30分`）のマージ
            // ただし `駅`+`に`+`10分` のような名詞直後の格助詞「に」は誤マージしない
            if matches!(
                seg.reading.as_str(),
                r if r.starts_with("じゅっ") || r.starts_with("じっ")
            ) && (seg
                .top_surface()
                .strip_prefix("10")
                .is_some_and(|rest| !rest.is_empty())
                || matches!(seg.reading.as_str(), "じっさい" | "じゅっさい"))
                && let Some(prev) = out.last()
            {
                let digit_opt = match prev.reading.as_str() {
                    "に" => {
                        let prev_prev_ok = if out.len() < 2 {
                            true
                        } else {
                            let pp = &out[out.len() - 2];
                            let pp_base = pp.role.base();
                            pp_base.is_particle()
                                || matches!(
                                    pp_base,
                                    BaseRole::Symbol | BaseRole::Numeral | BaseRole::Counter
                                )
                                || matches!(
                                    pp.top_surface(),
                                    "(" | "（" | "「" | "『" | "、" | "。" | ":" | "："
                                        | "〜" | "～" | "-" | "約" | "時" | "月" | "日"
                                )
                        };
                        if prev_prev_ok { Some(2u64) } else { None }
                    }
                    "さん" => Some(3),
                    "よん" => Some(4),
                    "ご" => Some(5),
                    "ろく" => Some(6),
                    "なな" => Some(7),
                    "はち" => Some(8),
                    "きゅう" => Some(9),
                    _ => None,
                };
                if let Some(d) = digit_opt {
                    let prev_seg = out.pop().unwrap();
                    let merged_val = d * 10;
                    let arabic_prefix = merged_val.to_string();
                    let kanji_prefix = to_kanji_numeral(merged_val);
                    let ctr_role = crate::span_dict::RoleFlag::from_base(
                        crate::span_dict::BaseRole::Counter,
                    )
                    .as_u8();
                    let mut new_cands = Vec::with_capacity(seg.candidates.len());
                    let mut new_roles = std::collections::HashMap::with_capacity(seg.candidates.len());
                    if matches!(seg.reading.as_str(), "じっさい" | "じゅっさい") {
                        let a_age = format!("{arabic_prefix}歳");
                        let k_age = format!("{kanji_prefix}歳");
                        new_roles.insert(a_age.clone(), ctr_role);
                        new_roles.insert(k_age.clone(), ctr_role);
                        new_cands.push((a_age, crate::models::MAX_DICT_PRIORITY));
                        new_cands.push((k_age, crate::models::MAX_DICT_PRIORITY - 200));
                    } else {
                        for (s, p) in &seg.candidates {
                            if let Some(rest) = s.strip_prefix("10")
                                && !rest.is_empty()
                            {
                                let ns = format!("{arabic_prefix}{rest}");
                                new_roles.insert(ns.clone(), ctr_role);
                                new_cands.push((ns, *p));
                            } else if let Some(rest) = s.strip_prefix('十')
                                && !rest.is_empty()
                            {
                                let ns = format!("{kanji_prefix}{rest}");
                                new_roles.insert(ns.clone(), ctr_role);
                                new_cands.push((ns, *p));
                            }
                        }
                    }
                    if !new_cands.is_empty() {
                        out.push(ConversionSegment {
                            reading: format!("{}{}", prev_seg.reading, seg.reading),
                            role: RoleFlag::from_base(BaseRole::Counter),
                            emit_cost: prev_seg.emit_cost.saturating_add(seg.emit_cost),
                            conn_cost: prev_seg.conn_cost,
                            candidates: new_cands,
                            candidate_base_forms: std::collections::HashMap::new(),
                            candidate_roles: new_roles,
                            is_unk: false,
                        });
                        i += 1;
                        continue;
                    } else {
                        out.push(prev_seg);
                    }
                }
            }
            // `[数詞] + てん + [数詞]` -> 小数点 `.`（例: `4点1倍` -> `4.1倍`、`0点5` -> `0.5`、`22点2ミリメートル` -> `22.2ミリメートル`）
            let next_is_decimal_digit = i + 1 < n
                && (parse_seg_num_token(&res.segments[i + 1]).is_some()
                    || (single_digit_from_reading(res.segments[i + 1].reading.as_str()).is_some()
                        && res.segments.get(i + 2).is_none_or(|n2| {
                            matches!(
                                n2.role.base(),
                                BaseRole::Counter | BaseRole::Numeral | BaseRole::Symbol
                            ) || is_counter_after_sokuon(n2)
                                || matches!(
                                    n2.top_surface(),
                                    "ミリメートル" | "センチメートル" | "キロメートル"
                                        | "ミリ" | "センチ" | "キロ" | "メートル" | "グラム"
                                        | "パーセント" | "%" | "％" | "℃" | "倍"
                                )
                        })));
            if seg.reading == "てん"
                && next_is_decimal_digit
                && out.last().is_some_and(|p| p.role.base() == BaseRole::Numeral)
                && seg
                    .candidates
                    .first()
                    .is_none_or(|c| c.1 <= crate::models::MAX_DICT_PRIORITY)
            {
                let mut reordered = Vec::with_capacity(seg.candidates.len() + 1);
                reordered.push((".".to_string(), crate::models::MAX_DICT_PRIORITY));
                for (s, p) in &seg.candidates {
                    if s != "." {
                        reordered.push((
                            s.clone(),
                            (*p).min(crate::models::MAX_DICT_PRIORITY - 800),
                        ));
                    }
                }
                let sym_role = RoleFlag::from_base(BaseRole::Symbol).as_u8();
                seg.role = RoleFlag::from_base(BaseRole::Symbol);
                seg.candidate_roles.insert(".".to_string(), sym_role);
                seg.candidates = reordered;
            }
            // `く` + `月` -> `9月`、`よっ` + `日` -> `4日`、促音数詞 (`いっ`/`ろっ`/`はっ`) + 助数詞 -> `1`/`6`/`8`
            if i + 1 < n
                && seg
                    .candidates
                    .first()
                    .is_none_or(|c| c.1 <= crate::models::MAX_DICT_PRIORITY)
            {
                let next_seg = &res.segments[i + 1];
                let next_surf = next_seg.top_surface();
                let is_counter_next = is_counter_after_sokuon(next_seg);
                let promoted = if seg.reading == "く" && next_surf == "月" {
                    Some(("9", "九"))
                } else if seg.reading == "し" && next_surf == "月" {
                    Some(("4", "四"))
                } else if seg.reading == "しち" && next_surf == "月" {
                    Some(("7", "七"))
                } else if seg.reading == "よっ" && next_surf == "日" {
                    Some(("4", "四"))
                } else if matches!(next_surf, "%" | "％" | "℃" | "パーセント") {
                    match seg.reading.as_str() {
                        "ぜろ" | "れい" => Some(("0", "〇")),
                        "いち" | "いっ" => Some(("1", "一")),
                        "に" => Some(("2", "二")),
                        "さん" => Some(("3", "三")),
                        "よん" => Some(("4", "四")),
                        "ご" => Some(("5", "五")),
                        "ろく" | "ろっ" => Some(("6", "六")),
                        "なな" => Some(("7", "七")),
                        "はち" | "はっ" => Some(("8", "八")),
                        "きゅう" => Some(("9", "九")),
                        "じゅう" | "じゅっ" | "じっ" => Some(("10", "十")),
                        _ => None,
                    }
                } else if is_counter_next && seg.reading == "いっ" {
                    Some(("1", "一"))
                } else if is_counter_next && seg.reading == "ろっ" {
                    Some(("6", "六"))
                } else if is_counter_next && seg.reading == "はっ" {
                    Some(("8", "八"))
                } else if is_counter_next && matches!(seg.reading.as_str(), "じゅっ" | "じっ") {
                    Some(("10", "十"))
                } else {
                    None
                };
                if let Some((arabic, kanji)) = promoted {
                    let mut reordered = Vec::with_capacity(seg.candidates.len() + 2);
                    reordered.push((arabic.to_string(), crate::models::MAX_DICT_PRIORITY));
                    reordered.push((
                        kanji.to_string(),
                        crate::models::MAX_DICT_PRIORITY - 200,
                    ));
                    for (s, p) in &seg.candidates {
                        if s != arabic && s != kanji {
                            reordered.push((
                                s.clone(),
                                (*p).min(crate::models::MAX_DICT_PRIORITY - 400),
                            ));
                        }
                    }
                    for rf in seg.candidate_roles.values_mut() {
                        *rf &= !crate::span_dict::RoleFlag::ATTR_PREFER_KANA;
                    }
                    let num_role = RoleFlag::from_base(BaseRole::Numeral).as_u8();
                    seg.role = RoleFlag::from_base(BaseRole::Numeral);
                    seg.candidate_roles.insert(arabic.to_string(), num_role);
                    seg.candidate_roles.insert(kanji.to_string(), num_role);
                    seg.candidates = reordered;
                }
            }
            // 「8月ついたち」「5月なのか」「11月ここのか」「5/とおか」等、`月`/`11月`/`5/` の直後の和語日付を優先する
            let prev_is_month = is_month_ctx(&out);
            if prev_is_month
                && i + 2 < n
                && res.segments[i + 1].reading == "の"
                && res.segments[i + 2].reading == "か"
                && matches!(seg.reading.as_str(), "な" | "ここ")
            {
                let (rd, arabic_day, kanji_day) = if seg.reading == "な" {
                    ("なのか", "7日", "七日")
                } else {
                    ("ここのか", "9日", "九日")
                };
                let num_role = RoleFlag::from_base(BaseRole::Numeral).as_u8();
                let mut cand_roles = std::collections::HashMap::new();
                cand_roles.insert(arabic_day.to_string(), num_role);
                cand_roles.insert(kanji_day.to_string(), num_role);
                out.push(ConversionSegment {
                    reading: rd.to_string(),
                    role: RoleFlag::from_base(BaseRole::Numeral),
                    emit_cost: seg.emit_cost,
                    conn_cost: seg.conn_cost,
                    candidates: vec![
                        (arabic_day.to_string(), crate::models::MAX_DICT_PRIORITY),
                        (kanji_day.to_string(), crate::models::MAX_DICT_PRIORITY - 200),
                    ],
                    candidate_base_forms: std::collections::HashMap::new(),
                    candidate_roles: cand_roles,
                    is_unk: false,
                });
                i += 3;
                continue;
            }
            // `月` 直後の 2 スパン和語日付（例: `ここの` + `か` -> `9日`, `みっ` + `か` -> `3日`）
            if prev_is_month && i + 1 < n && res.segments[i + 1].reading == "か" {
                let split2_day = match seg.reading.as_str() {
                    "ふつ" => Some(("ふつか", "2日", "二日")),
                    "みっ" => Some(("みっか", "3日", "三日")),
                    "よっ" => Some(("よっか", "4日", "四日")),
                    "いつ" => Some(("いつか", "5日", "五日")),
                    "むい" => Some(("むいか", "6日", "六日")),
                    "なの" => Some(("なのか", "7日", "七日")),
                    "よう" => Some(("ようか", "8日", "八日")),
                    "ここの" => Some(("ここのか", "9日", "九日")),
                    "とお" => Some(("とおか", "10日", "十日")),
                    "はつ" => Some(("はつか", "20日", "二十日")),
                    _ => None,
                };
                if let Some((rd, arabic_day, kanji_day)) = split2_day {
                    let num_role = RoleFlag::from_base(BaseRole::Numeral).as_u8();
                    let mut cand_roles = std::collections::HashMap::new();
                    cand_roles.insert(arabic_day.to_string(), num_role);
                    cand_roles.insert(kanji_day.to_string(), num_role);
                    out.push(ConversionSegment {
                        reading: rd.to_string(),
                        role: RoleFlag::from_base(BaseRole::Numeral),
                        emit_cost: seg.emit_cost,
                        conn_cost: seg.conn_cost,
                        candidates: vec![
                            (arabic_day.to_string(), crate::models::MAX_DICT_PRIORITY),
                            (kanji_day.to_string(), crate::models::MAX_DICT_PRIORITY - 200),
                        ],
                        candidate_base_forms: std::collections::HashMap::new(),
                        candidate_roles: cand_roles,
                        is_unk: false,
                    });
                    i += 2;
                    continue;
                }
            }
            // 括弧で単独に挟まれた曜日表記（例: `(げつ)` -> `(月)`, `（もく）` -> `（木）`）
            if i + 1 < n
                && out
                    .last()
                    .is_some_and(|p| matches!(p.top_surface(), "(" | "（"))
                && matches!(res.segments[i + 1].top_surface(), ")" | "）")
                && seg
                    .candidates
                    .first()
                    .is_none_or(|c| c.1 <= crate::models::MAX_DICT_PRIORITY)
            {
                let weekday = match seg.reading.as_str() {
                    "げつ" => Some("月"),
                    "か" => Some("火"),
                    "すい" => Some("水"),
                    "もく" | "き" => Some("木"),
                    "きん" => Some("金"),
                    "ど" => Some("土"),
                    "にち" => Some("日"),
                    "わら" => Some("笑"),
                    "れい" => Some("例"),
                    _ => None,
                };
                if let Some(wd) = weekday {
                    let mut reordered = Vec::with_capacity(seg.candidates.len() + 1);
                    reordered.push((wd.to_string(), crate::models::MAX_DICT_PRIORITY));
                    for (s, p) in &seg.candidates {
                        if s != wd {
                            reordered.push((
                                s.clone(),
                                (*p).min(crate::models::MAX_DICT_PRIORITY - 800),
                            ));
                        }
                    }
                    let temp_role = RoleFlag::from_base(BaseRole::TempNoun).as_u8();
                    seg.role = RoleFlag::from_base(BaseRole::TempNoun);
                    seg.candidate_roles.insert(wd.to_string(), temp_role);
                    seg.candidates = reordered;
                }
            }
            let next_is_day_rel = i + 1 < n
                && seg.reading != "いつか"
                && matches!(
                    res.segments[i + 1].reading.as_str(),
                    "ご" | "まえ" | "かん" | "め"
                );
            if (prev_is_month || seg.reading == "ついたち" || next_is_day_rel)
                && seg
                    .candidates
                    .first()
                    .is_none_or(|c| c.1 <= crate::models::MAX_DICT_PRIORITY)
            {
                let wago_day = match seg.reading.as_str() {
                    "ついたち" => Some(("1日", "一日")),
                    "ふつか" => Some(("2日", "二日")),
                    "みっか" => Some(("3日", "三日")),
                    "よっか" => Some(("4日", "四日")),
                    "いつか" => Some(("5日", "五日")),
                    "むいか" => Some(("6日", "六日")),
                    "なのか" => Some(("7日", "七日")),
                    "ようか" => Some(("8日", "八日")),
                    "ここのか" => Some(("9日", "九日")),
                    "とおか" | "とうか" => Some(("10日", "十日")),
                    "じゅうよっか" => Some(("14日", "十四日")),
                    "はつか" => Some(("20日", "二十日")),
                    "にじゅうよっか" => Some(("24日", "二十四日")),
                    _ => None,
                };
                if let Some((arabic_day, kanji_day)) = wago_day {
                    let mut reordered = Vec::with_capacity(seg.candidates.len() + 2);
                    reordered.push((arabic_day.to_string(), crate::models::MAX_DICT_PRIORITY));
                    reordered.push((
                        kanji_day.to_string(),
                        crate::models::MAX_DICT_PRIORITY - 200,
                    ));
                    for (s, p) in &seg.candidates {
                        if s != arabic_day && s != kanji_day {
                            reordered.push((
                                s.clone(),
                                (*p).min(crate::models::MAX_DICT_PRIORITY - 400),
                            ));
                        }
                    }
                    for rf in seg.candidate_roles.values_mut() {
                        *rf &= !crate::span_dict::RoleFlag::ATTR_PREFER_KANA;
                    }
                    let num_role = RoleFlag::from_base(BaseRole::Numeral).as_u8();
                    seg.role = RoleFlag::from_base(BaseRole::Numeral);
                    seg.candidate_roles.insert(arabic_day.to_string(), num_role);
                    seg.candidate_roles.insert(kanji_day.to_string(), num_role);
                    seg.candidates = reordered;
                }
            }
            out.push(seg);
            i += 1;
        }
    }

    res.segments = out;
}

/// 数値 `val` から変換候補の表記バリエーション（半角数字・カンマ区切り・万/億混合・漢数字）を生成する。
pub fn format_numeral_candidates(val: u64) -> Vec<(String, u64)> {
    let mut surfaces: Vec<String> = Vec::with_capacity(4);
    let arabic = val.to_string();
    surfaces.push(arabic.clone());

    // 4桁以上はカンマ区切り（例: 12,000）
    if val >= 1_000 {
        let mut with_comma = String::with_capacity(arabic.len() + arabic.len() / 3);
        let len = arabic.len();
        for (idx, ch) in arabic.chars().enumerate() {
            if idx > 0 && (len - idx).is_multiple_of(3) {
                with_comma.push(',');
            }
            with_comma.push(ch);
        }
        if !surfaces.contains(&with_comma) {
            surfaces.push(with_comma);
        }
    }

    // 万・億以上の混合表記（例: 1万2000, 1億5000万）
    if val >= 10_000 {
        let mut mixed = String::new();
        let mut rem = val;
        for &(unit_val, unit_ch) in &[
            (1_000_000_000_000u64, '兆'),
            (100_000_000u64, '億'),
            (10_000u64, '万'),
        ] {
            if rem >= unit_val {
                mixed.push_str(&(rem / unit_val).to_string());
                mixed.push(unit_ch);
                rem %= unit_val;
            }
        }
        if rem > 0 {
            mixed.push_str(&rem.to_string());
        }
        if !mixed.is_empty() && !surfaces.contains(&mixed) {
            // 1万以上の万・億・兆単位のキリの良い数（例: 2万, 500万, 30億）は混合表記を 1 位へ
            if val >= 10_000 && val.is_multiple_of(10_000) {
                surfaces.insert(0, mixed);
            } else {
                surfaces.push(mixed);
            }
        }
    }

    let kanji = to_kanji_numeral(val);
    if !surfaces.contains(&kanji) {
        surfaces.push(kanji);
    }

    surfaces
        .into_iter()
        .enumerate()
        .map(|(rank, s)| {
            (
                s,
                crate::models::MAX_DICT_PRIORITY.saturating_sub((rank as u64) * 200),
            )
        })
        .collect()
}

/// ひらがなの複合数詞読み（2トークン以上、例: `じゅうご`, `よんじゅうご`, `さんびゃく`, `いちまんにせん`）を
/// 内部数値（`u64`）へ解析する。単一トークン語や数詞以外の文字を含む場合は `None`。
pub fn parse_kana_compound_numeral(reading: &str) -> Option<u64> {
    if reading.len() < 6 {
        // 最低2文字（UTF-8で6バイト）未満は除外
        return None;
    }
    const TOKENS: &[(&str, NumToken)] = &[
        ("きゅう", NumToken::Digit(9)),
        ("じゅう", NumToken::SmallUnit(10)),
        ("じゅっ", NumToken::SmallUnit(10)),
        ("ひゃく", NumToken::SmallUnit(100)),
        ("びゃく", NumToken::SmallUnit(100)),
        ("ぴゃく", NumToken::SmallUnit(100)),
        ("ひゃっ", NumToken::SmallUnit(100)),
        ("びゃっ", NumToken::SmallUnit(100)),
        ("ぴゃっ", NumToken::SmallUnit(100)),
        ("ちょう", NumToken::LargeUnit(1_000_000_000_000)),
        ("いち", NumToken::Digit(1)),
        ("いっ", NumToken::Digit(1)),
        ("さん", NumToken::Digit(3)),
        ("よん", NumToken::Digit(4)),
        ("ろく", NumToken::Digit(6)),
        ("ろっ", NumToken::Digit(6)),
        ("なな", NumToken::Digit(7)),
        ("しち", NumToken::Digit(7)),
        ("はち", NumToken::Digit(8)),
        ("はっ", NumToken::Digit(8)),
        ("じっ", NumToken::SmallUnit(10)),
        ("せん", NumToken::SmallUnit(1000)),
        ("ぜん", NumToken::SmallUnit(1000)),
        ("まん", NumToken::LargeUnit(10_000)),
        ("おく", NumToken::LargeUnit(100_000_000)),
        ("に", NumToken::Digit(2)),
        ("よ", NumToken::Digit(4)),
        ("し", NumToken::Digit(4)),
        ("ご", NumToken::Digit(5)),
        ("く", NumToken::Digit(9)),
    ];

    let mut rest = reading;
    let mut parsed: Vec<NumToken> = Vec::with_capacity(6);
    while !rest.is_empty() {
        let mut matched = false;
        for &(pat, tok) in TOKENS {
            if let Some(after) = rest.strip_prefix(pat) {
                // 促音「じっ」「じゅっ」は末尾（例: にじゅっ）または「ちょう」直前のみ許可
                // （「じっし」(実施) -> 14、「じっご」(実語) -> 15 等の誤解析を防ぐ）
                if matches!(pat, "じっ" | "じゅっ") && !after.is_empty() && after != "ちょう" {
                    continue;
                }
                // 促音「ひゃっ」「びゃっ」「ぴゃっ」は末尾（例: はっぴゃっ/ろっぴゃっ）のみ許可
                if matches!(pat, "ひゃっ" | "びゃっ" | "ぴゃっ") && !after.is_empty() {
                    continue;
                }
                // 連濁「ぜん」（千）は「さんぜん」（3000）のみ許可
                // （「しぜん」(自然) -> 4000、「ごぜん」(午前) -> 5000 等の誤解析を防ぐ）
                if pat == "ぜん" && !matches!(parsed.last(), Some(NumToken::Digit(3))) {
                    continue;
                }
                parsed.push(tok);
                rest = after;
                matched = true;
                break;
            }
        }
        if !matched {
            return None;
        }
    }

    if parsed.len() < 2 {
        return None;
    }
    // 「ちょうせん」(挑戦/朝鮮 -> 1兆1000) のような LargeUnit 先頭（係数なし）の誤解析を防ぐ
    if matches!(parsed.first(), Some(NumToken::LargeUnit(_))) {
        return None;
    }
    let has_unit = parsed
        .iter()
        .any(|t| matches!(t, NumToken::SmallUnit(_) | NumToken::LargeUnit(_)));
    if !has_unit {
        return None;
    }
    let val = eval_num_tokens(&parsed)?;
    // 100兆以上（例: 「にせんちょう」(に船長) -> 2000兆）の誤解析を防ぐ
    if val >= 100_000_000_000_000 {
        return None;
    }
    if val >= 11 || (val >= 10 && parsed.len() >= 2) {
        Some(val)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
enum CounterPrefixKind {
    /// 促音のみ（いっ/ろっ/はっ/じゅっ/じっ/にじゅっ 等）
    Sokuon,
    /// 連濁 3 系（さん/じゅうさん 等）
    Rendaku3,
    /// 半濁音（促音 + さん + よん）: ぷん/ぷんかん
    HandakuonPun,
    /// 半濁音（促音 + さん）: ぱつ/ぱく/ぽ/ぴょう/ぴん
    HandakuonSan,
    /// 清音一般（促音以外、2/3/4/5/6/7/8/9/10 + 複合数詞）
    Plain,
    /// 促音 + 清音一般（こ/かい/ちゃく/つう/とう/けん/かげつ 等）
    SokuonOrPlain,
    /// 1/8/10 促音 + 清音一般（さい/さつ/そく/しゅうかん 等）
    Sokuon1810OrPlain,
    /// 月（いち..じゅうに、4=し, 7=しち, 9=く）
    Month,
    /// 時（いち..じゅうに、4=よ, 7=しち, 9=く）
    Hour,
    /// 人（さん, よ, ご..じゅう + 複合数詞）
    Nin,
    /// 年（いち..じゅう + 複合数詞、4=よ/よん, 7=なな/しち, 9=きゅう/く）
    Nen,
    /// 級（促音 + 清音一般 + 9=く）
    Kyuu,
}

fn parse_sokuon_num(prefix: &str, allow_six: bool) -> Option<u64> {
    match prefix {
        "いっ" => Some(1),
        "ろっ" if allow_six => Some(6),
        "はっ" => Some(8),
        "じゅっ" | "じっ" => Some(10),
        "ひゃっ" => Some(100),
        _ => {
            if prefix.ends_with("いっ")
                || (allow_six && prefix.ends_with("ろっ"))
                || prefix.ends_with("はっ")
                || prefix.ends_with("じゅっ")
                || prefix.ends_with("じっ")
                || prefix.ends_with("ひゃっ")
                || prefix.ends_with("びゃっ")
                || prefix.ends_with("ぴゃっ")
            {
                parse_kana_compound_numeral(prefix)
            } else {
                None
            }
        }
    }
}

fn parse_plain_num(prefix: &str) -> Option<u64> {
    match prefix {
        "いち" => Some(1),
        "に" => Some(2),
        "さん" => Some(3),
        "よん" => Some(4),
        "ご" => Some(5),
        "ろく" => Some(6),
        "なな" => Some(7),
        "はち" => Some(8),
        "きゅう" => Some(9),
        "じゅう" => Some(10),
        _ => {
            if prefix.ends_with("じゅっ")
                || prefix.ends_with("じっ")
                || prefix.ends_with("ひゃっ")
                || prefix.ends_with("びゃっ")
                || prefix.ends_with("ぴゃっ")
            {
                None
            } else {
                parse_kana_compound_numeral(prefix)
            }
        }
    }
}

fn parse_rendaku3_num(prefix: &str) -> Option<u64> {
    if prefix == "さん" {
        return Some(3);
    }
    if prefix.ends_with("さん") {
        let v = parse_kana_compound_numeral(prefix)?;
        if v % 10 == 3 {
            return Some(v);
        }
    }
    None
}

fn parse_counter_prefix(prefix: &str, kind: CounterPrefixKind) -> Option<u64> {
    if prefix.is_empty() {
        return None;
    }
    match kind {
        CounterPrefixKind::Sokuon => parse_sokuon_num(prefix, true),
        CounterPrefixKind::Rendaku3 => parse_rendaku3_num(prefix),
        CounterPrefixKind::HandakuonPun => parse_sokuon_num(prefix, true)
            .or_else(|| parse_rendaku3_num(prefix))
            .or_else(|| {
                if prefix == "よん" {
                    Some(4)
                } else if prefix.ends_with("よん") {
                    parse_kana_compound_numeral(prefix).filter(|&v| v % 10 == 4)
                } else {
                    None
                }
            }),
        CounterPrefixKind::HandakuonSan => {
            parse_sokuon_num(prefix, true).or_else(|| parse_rendaku3_num(prefix))
        }
        CounterPrefixKind::Plain => parse_plain_num(prefix),
        CounterPrefixKind::SokuonOrPlain => {
            parse_sokuon_num(prefix, true).or_else(|| parse_plain_num(prefix))
        }
        CounterPrefixKind::Sokuon1810OrPlain => {
            parse_sokuon_num(prefix, false).or_else(|| parse_plain_num(prefix))
        }
        CounterPrefixKind::Month => match prefix {
            "いち" => Some(1),
            "に" => Some(2),
            "さん" => Some(3),
            "し" => Some(4),
            "ご" => Some(5),
            "ろく" => Some(6),
            "しち" => Some(7),
            "はち" => Some(8),
            "く" => Some(9),
            "じゅう" => Some(10),
            "じゅういち" => Some(11),
            "じゅうに" => Some(12),
            _ => None,
        },
        CounterPrefixKind::Hour => match prefix {
            "いち" => Some(1),
            "に" => Some(2),
            "さん" => Some(3),
            "よ" => Some(4),
            "ご" => Some(5),
            "ろく" => Some(6),
            "しち" => Some(7),
            "はち" => Some(8),
            "く" => Some(9),
            "じゅう" => Some(10),
            "じゅういち" => Some(11),
            "じゅうに" => Some(12),
            "じゅうさん" => Some(13),
            "じゅうよ" | "じゅうよん" => Some(14),
            "じゅうご" => Some(15),
            "じゅうろく" => Some(16),
            "じゅうしち" | "じゅうなな" => Some(17),
            "じゅうはち" => Some(18),
            "じゅうく" | "じゅうきゅう" => Some(19),
            "にじゅう" => Some(20),
            "にじゅういち" => Some(21),
            "にじゅうに" => Some(22),
            "にじゅうさん" => Some(23),
            "にじゅうよ" | "にじゅうよん" => Some(24),
            _ => None,
        },
        CounterPrefixKind::Nin => match prefix {
            "さん" => Some(3),
            "よ" => Some(4),
            "ご" => Some(5),
            "ろく" => Some(6),
            "なな" => Some(7),
            "はち" => Some(8),
            "きゅう" => Some(9),
            "じゅう" => Some(10),
            _ => parse_plain_num(prefix).filter(|&v| v >= 11),
        },
        CounterPrefixKind::Nen => match prefix {
            "よ" => Some(4),
            "しち" => Some(7),
            "く" => Some(9),
            _ => parse_plain_num(prefix),
        },
        CounterPrefixKind::Kyuu => {
            if prefix == "く" {
                Some(9)
            } else {
                parse_sokuon_num(prefix, true).or_else(|| parse_plain_num(prefix))
            }
        }
    }
}

/// ひらがなの「数詞＋助数詞」表現（促音・連濁・半濁音を含む、例: `じゅっぷん` -> `10分`,
/// `さんびき` -> `3匹`, `いっさつ` -> `1冊`, `じゅっさい` -> `10歳`）を解析し、表記候補を返す。
pub fn parse_kana_numeral_counter(reading: &str) -> Option<Vec<(String, u64)>> {
    if reading.len() < 6 {
        // 最低2文字未満は除外
        return None;
    }
    // 和語個数（`ひとつ`..`ここのつ`、例: `みっつ` -> `3つ` / `三つ`、`ふたつ` -> `二つ` / `2つ`）
    const WAGO_TSU: &[(&str, &str, &str)] = &[
        ("ひとつ", "一つ", "1つ"),
        ("ふたつ", "二つ", "2つ"),
        ("みっつ", "3つ", "三つ"),
        ("よっつ", "4つ", "四つ"),
        ("いつつ", "5つ", "五つ"),
        ("むっつ", "6つ", "六つ"),
        ("ななつ", "7つ", "七つ"),
        ("やっつ", "8つ", "八つ"),
        ("ここのつ", "9つ", "九つ"),
    ];
    for &(rd, first_sf, second_sf) in WAGO_TSU {
        if reading == rd {
            return Some(vec![
                (first_sf.to_string(), crate::models::MAX_DICT_PRIORITY),
                (
                    second_sf.to_string(),
                    crate::models::MAX_DICT_PRIORITY.saturating_sub(150),
                ),
                (
                    rd.to_string(),
                    crate::models::MAX_DICT_PRIORITY.saturating_sub(300),
                ),
            ]);
        }
    }
    // `<1..12月>` + 和語日付（例: `しがつついたち` -> `4月1日`, `くがつここのか` -> `9月9日`）
    const WAGO_DAYS: &[(&str, u64)] = &[
        ("ついたち", 1),
        ("ふつか", 2),
        ("みっか", 3),
        ("よっか", 4),
        ("いつか", 5),
        ("むいか", 6),
        ("なのか", 7),
        ("ようか", 8),
        ("ここのか", 9),
        ("とおか", 10),
        ("とうか", 10),
        ("じゅうよっか", 14),
        ("はつか", 20),
        ("にじゅうよっか", 24),
    ];
    for &(day_rd, day_val) in WAGO_DAYS {
        if reading == day_rd && matches!(day_val, 14 | 24) {
            let d_kanji = to_kanji_numeral(day_val);
            return Some(vec![
                (format!("{day_val}日"), crate::models::MAX_DICT_PRIORITY),
                (
                    format!("{d_kanji}日"),
                    crate::models::MAX_DICT_PRIORITY.saturating_sub(200),
                ),
            ]);
        }
        if let Some(month_part) = reading.strip_suffix(day_rd)
            && let Some(month_prefix) = month_part.strip_suffix("がつ")
            && let Some(m_val) = parse_counter_prefix(month_prefix, CounterPrefixKind::Month)
        {
            let m_kanji = to_kanji_numeral(m_val);
            let d_kanji = to_kanji_numeral(day_val);
            return Some(vec![
                (format!("{m_val}月{day_val}日"), crate::models::MAX_DICT_PRIORITY),
                (
                    format!("{m_kanji}月{d_kanji}日"),
                    crate::models::MAX_DICT_PRIORITY.saturating_sub(200),
                ),
            ]);
        }
    }
    // 長いサフィックスを先に並べる
    const RULES: &[(&str, CounterPrefixKind, &[&str])] = &[
        ("ぷんかん", CounterPrefixKind::HandakuonPun, &["分間"]),
        ("ふんかん", CounterPrefixKind::Plain, &["分間"]),
        ("しゅうかん", CounterPrefixKind::Sokuon1810OrPlain, &["週間"]),
        ("しゅるい", CounterPrefixKind::Sokuon1810OrPlain, &["種類"]),
        ("かげつ", CounterPrefixKind::SokuonOrPlain, &["ヶ月", "か月"]),
        ("ちゃく", CounterPrefixKind::SokuonOrPlain, &["着"]),
        ("ぴょう", CounterPrefixKind::HandakuonSan, &["票"]),
        ("きゅう", CounterPrefixKind::Kyuu, &["級"]),
        ("ぷん", CounterPrefixKind::HandakuonPun, &["分"]),
        ("ふん", CounterPrefixKind::Plain, &["分"]),
        ("ぽん", CounterPrefixKind::Sokuon, &["本"]),
        ("ぼん", CounterPrefixKind::Rendaku3, &["本"]),
        ("ほん", CounterPrefixKind::Plain, &["本"]),
        ("ぴき", CounterPrefixKind::Sokuon, &["匹"]),
        ("びき", CounterPrefixKind::Rendaku3, &["匹"]),
        ("ひき", CounterPrefixKind::Plain, &["匹"]),
        ("ぱい", CounterPrefixKind::Sokuon, &["杯"]),
        ("ばい", CounterPrefixKind::Rendaku3, &["倍", "杯"]),
        ("はい", CounterPrefixKind::Plain, &["杯"]),
        ("かい", CounterPrefixKind::SokuonOrPlain, &["回", "階"]),
        ("がい", CounterPrefixKind::Rendaku3, &["階"]),
        ("さい", CounterPrefixKind::Sokuon1810OrPlain, &["歳"]),
        ("さつ", CounterPrefixKind::Sokuon1810OrPlain, &["冊"]),
        ("そく", CounterPrefixKind::Sokuon1810OrPlain, &["足"]),
        ("ぞく", CounterPrefixKind::Rendaku3, &["足"]),
        ("つう", CounterPrefixKind::SokuonOrPlain, &["通"]),
        ("とう", CounterPrefixKind::SokuonOrPlain, &["頭", "等"]),
        ("けん", CounterPrefixKind::SokuonOrPlain, &["軒", "件"]),
        ("げん", CounterPrefixKind::Rendaku3, &["軒"]),
        ("ぱつ", CounterPrefixKind::HandakuonSan, &["発"]),
        ("ぱく", CounterPrefixKind::HandakuonSan, &["泊"]),
        ("はく", CounterPrefixKind::Plain, &["泊"]),
        ("ぴん", CounterPrefixKind::HandakuonSan, &["品"]),
        ("にん", CounterPrefixKind::Nin, &["人"]),
        ("ねん", CounterPrefixKind::Nen, &["年"]),
        ("がつ", CounterPrefixKind::Month, &["月"]),
        ("こ", CounterPrefixKind::SokuonOrPlain, &["個"]),
        ("ぽ", CounterPrefixKind::HandakuonSan, &["歩"]),
        ("ぱ", CounterPrefixKind::Sokuon, &["羽"]),
        ("ば", CounterPrefixKind::Rendaku3, &["羽"]),
        ("じ", CounterPrefixKind::Hour, &["時"]),
        ("い", CounterPrefixKind::Plain, &["位"]),
    ];

    for &(suffix, kind, counters) in RULES {
        if let Some(prefix) = reading.strip_suffix(suffix)
            && let Some(val) = parse_counter_prefix(prefix, kind)
        {
            // 「ふん」「ほん」「ひき」「はい」「はく」は促音・連濁・半濁音になる数詞を除外して自然な音韻のみ許可
            if matches!(suffix, "ふん" | "ふんかん") && matches!(val % 10, 0 | 1 | 3 | 4 | 6 | 8) {
                continue;
            }
            if matches!(suffix, "ほん" | "ひき" | "はい") && matches!(val % 10, 0 | 1 | 3 | 6 | 8) {
                continue;
            }
            if suffix == "はく" && matches!(val % 10, 0 | 1 | 3 | 6 | 8) {
                continue;
            }
            if suffix == "ぱ" && !matches!(val % 10, 0 | 6 | 8) {
                continue;
            }
            let arabic = val.to_string();
            let kanji = to_kanji_numeral(val);
            let mut out: Vec<(String, u64)> = Vec::with_capacity(counters.len() * 2);
            for (idx, &ctr) in counters.iter().enumerate() {
                let pri = crate::models::MAX_DICT_PRIORITY.saturating_sub((idx as u64) * 100);
                out.push((format!("{arabic}{ctr}"), pri));
            }
            let kanji_pri = crate::models::MAX_DICT_PRIORITY.saturating_sub(200);
            out.push((format!("{kanji}{}", counters[0]), kanji_pri));
            return Some(out);
        }
    }
    None
}

/// 複数の変換結果に対して数詞列の正規化を適用する。
pub fn normalize_numeral_results(results: &mut [ConversionResult]) {
    for res in results.iter_mut() {
        normalize_result(res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(reading: &str, role: BaseRole, cands: &[&str]) -> ConversionSegment {
        ConversionSegment {
            reading: reading.to_string(),
            role: RoleFlag::from_base(role),
            emit_cost: 100,
            conn_cost: 100,
            candidates: cands
                .iter()
                .enumerate()
                .map(|(i, s)| ((*s).to_string(), 999 - i as u64))
                .collect(),
            candidate_base_forms: std::collections::HashMap::new(),
            candidate_roles: std::collections::HashMap::new(),
            is_unk: false,
        }
    }

    #[test]
    fn parses_kana_compound_numerals_and_formats_variants() {
        assert_eq!(parse_kana_compound_numeral("じゅうご"), Some(15));
        assert_eq!(parse_kana_compound_numeral("よんじゅうご"), Some(45));
        assert_eq!(parse_kana_compound_numeral("にひゃくごじゅう"), Some(250));
        assert_eq!(parse_kana_compound_numeral("いちまんにせん"), Some(12_000));
        assert_eq!(parse_kana_compound_numeral("ご"), None);
        assert_eq!(parse_kana_compound_numeral("にほん"), None);
        assert_eq!(parse_kana_compound_numeral("じっし"), None);
        assert_eq!(parse_kana_compound_numeral("じっご"), None);
        assert_eq!(parse_kana_compound_numeral("ちょうせん"), None);
        assert_eq!(parse_kana_compound_numeral("にせんちょう"), None);
        assert_eq!(parse_kana_compound_numeral("しぜん"), None);
        assert_eq!(parse_kana_compound_numeral("ごぜん"), None);
        assert_eq!(parse_kana_compound_numeral("さんぜん"), Some(3000));
        assert_eq!(parse_kana_compound_numeral("にじゅっ"), Some(20));
        assert_eq!(parse_kana_compound_numeral("はっぴゃっ"), Some(800));
        assert_eq!(parse_kana_compound_numeral("ろっぴゃっ"), Some(600));
        assert_eq!(parse_kana_compound_numeral("じゅっちょう"), Some(10_000_000_000_000));

        let c1 = parse_kana_numeral_counter("さんじゅっぷん").unwrap();
        assert_eq!(c1[0].0, "30分");
        let c8 = parse_kana_numeral_counter("にしゅるい").unwrap();
        assert_eq!(c8[0].0, "2種類");
        let c9 = parse_kana_numeral_counter("ろっぴゃっかい").unwrap();
        assert_eq!(c9[0].0, "600回");
        let c2 = parse_kana_numeral_counter("さんびき").unwrap();
        assert_eq!(c2[0].0, "3匹");
        let c3 = parse_kana_numeral_counter("いっさつ").unwrap();
        assert_eq!(c3[0].0, "1冊");
        let c4 = parse_kana_numeral_counter("しがつついたち").unwrap();
        assert_eq!(c4[0].0, "4月1日");
        let c5 = parse_kana_numeral_counter("くがつここのか").unwrap();
        assert_eq!(c5[0].0, "9月9日");
        let c6 = parse_kana_numeral_counter("いちがつにじゅうよっか").unwrap();
        assert_eq!(c6[0].0, "1月24日");
        let c7 = parse_kana_numeral_counter("にじゅうよっか").unwrap();
        assert_eq!(c7[0].0, "24日");
        assert_eq!(parse_kana_numeral_counter("じっし"), None);

        let cands = format_numeral_candidates(12_000);
        let surfs: Vec<&str> = cands.iter().map(|(s, _)| s.as_str()).collect();
        assert_eq!(surfs, vec!["12000", "12,000", "1万2000", "一万二千"]);
        let cands_500m = format_numeral_candidates(5_000_000);
        assert_eq!(cands_500m[0].0, "500万");
    }

    #[test]
    fn merges_yon_juu_go_even_with_juu_heavy_misclassification() {
        let mut results = vec![ConversionResult {
            segments: vec![
                seg("じそく", BaseRole::Noun, &["時速"]),
                seg("よん", BaseRole::Numeral, &["4", "四"]),
                seg("じゅう", BaseRole::Counter, &["重"]),
                seg("ご", BaseRole::Numeral, &["5", "五"]),
                seg("きろめーとる", BaseRole::Counter, &["km"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut results);
        assert_eq!(results[0].top_conversion(), "時速45km");
        assert_eq!(results[0].segments[1].candidates[1].0, "四十五");
    }

    #[test]
    fn merges_juu_go_and_promotes_ku_before_counter() {
        let mut results = vec![ConversionResult {
            segments: vec![
                seg("く", BaseRole::Numeral, &["く", "九", "9"]),
                seg("がつ", BaseRole::Counter, &["月"]),
                seg("じゅう", BaseRole::Numeral, &["十"]),
                seg("ご", BaseRole::Numeral, &["5", "五"]),
                seg("にち", BaseRole::Counter, &["日"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut results);
        assert_eq!(results[0].top_conversion(), "9月15日");
    }

    #[test]
    fn merges_san_jup_pun_to_30_fun() {
        let mut results = vec![ConversionResult {
            segments: vec![
                seg("さん", BaseRole::Numeral, &["3", "三"]),
                seg("じゅっ", BaseRole::Adv, &["じゅっ", "10"]),
                seg("ぷん", BaseRole::Counter, &["分"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut results);
        assert_eq!(results[0].top_conversion(), "30分");
    }

    #[test]
    fn merges_digit_plus_ten_counter_without_breaking_particle_ni() {
        let mut r1 = vec![ConversionResult {
            segments: vec![
                seg("に", BaseRole::CaseParticle, &["に"]),
                seg("じゅっぷん", BaseRole::Counter, &["10分", "十分"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r1);
        assert_eq!(r1[0].top_conversion(), "20分");

        let mut r2 = vec![ConversionResult {
            segments: vec![
                seg("えき", BaseRole::Noun, &["駅"]),
                seg("に", BaseRole::CaseParticle, &["に"]),
                seg("じゅっぷん", BaseRole::Counter, &["10分", "十分"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r2);
        assert_eq!(r2[0].top_conversion(), "駅に10分");
    }

    #[test]
    fn kanji_numeral_formatting_works() {
        assert_eq!(to_kanji_numeral(15), "十五");
        assert_eq!(to_kanji_numeral(45), "四十五");
        assert_eq!(to_kanji_numeral(300), "三百");
        assert_eq!(to_kanji_numeral(2026), "二千二十六");
    }

    #[test]
    fn parses_compound_sokuon_and_yon_counters() {
        let c51 = parse_kana_numeral_counter("ごじゅういっぷん").unwrap();
        assert_eq!(c51[0].0, "51分");
        let c24 = parse_kana_numeral_counter("にじゅうよんぷん").unwrap();
        assert_eq!(c24[0].0, "24分");
        let c36 = parse_kana_numeral_counter("さんじゅうろっぷん").unwrap();
        assert_eq!(c36[0].0, "36分");
        let c48 = parse_kana_numeral_counter("よんじゅうはっさい").unwrap();
        assert_eq!(c48[0].0, "48歳");
        let c3tsu = parse_kana_numeral_counter("みっつ").unwrap();
        assert_eq!(c3tsu[0].0, "3つ");
        let c2tsu = parse_kana_numeral_counter("ふたつ").unwrap();
        assert_eq!(c2tsu[0].0, "二つ");

        let mut dec = vec![ConversionResult {
            segments: vec![
                seg("よん", BaseRole::Numeral, &["4", "四"]),
                seg("てん", BaseRole::Counter, &["点"]),
                seg("いち", BaseRole::Numeral, &["1", "一"]),
                seg("ばい", BaseRole::Counter, &["倍"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut dec);
        assert_eq!(dec[0].top_conversion(), "4.1倍");
    }

    #[test]
    fn normalizes_decimal_digit_slash_date_and_wago_day_me() {
        let mut r_dec = vec![ConversionResult {
            segments: vec![
                seg("いち", BaseRole::Numeral, &["1", "一"]),
                seg(".", BaseRole::Symbol, &["."]),
                seg("に", BaseRole::CaseParticle, &["に", "2"]),
                seg("m", BaseRole::Noun, &["m"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_dec);
        assert_eq!(r_dec[0].top_conversion(), "1.2m");

        let mut r_slash = vec![ConversionResult {
            segments: vec![
                seg("5", BaseRole::Numeral, &["5"]),
                seg("/", BaseRole::Symbol, &["/"]),
                seg("とおか", BaseRole::Person, &["十香", "十花"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_slash);
        assert_eq!(r_slash[0].top_conversion(), "5/10日");

        let mut r_me = vec![ConversionResult {
            segments: vec![
                seg("【", BaseRole::Symbol, &["【"]),
                seg("みっ", BaseRole::Numeral, &["みっ", "3"]),
                seg("かめ", BaseRole::Noun, &["亀", "カメ"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_me);
        assert_eq!(r_me[0].top_conversion(), "【3日目");

        let mut r_zz = vec![ConversionResult {
            segments: vec![
                seg("いち", BaseRole::Numeral, &["1"]),
                seg("ぜろ", BaseRole::Numeral, &["0"]),
                seg("：", BaseRole::Symbol, &["："]),
                seg("ぜろ", BaseRole::Numeral, &["0"]),
                seg("ぜろ", BaseRole::Numeral, &["0"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_zz);
        assert_eq!(r_zz[0].top_conversion(), "10：00");

        let mut r_rokuni = vec![ConversionResult {
            segments: vec![
                seg("、", BaseRole::Symbol, &["、"]),
                seg("ろく", BaseRole::Numeral, &["6", "ろく"]),
                seg("に", BaseRole::Numeral, &["2", "に"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_rokuni);
        assert_eq!(r_rokuni[0].segments.len(), 3);

        let mut r_juppct = vec![ConversionResult {
            segments: vec![
                seg("じゅっ", BaseRole::Adv, &["じゅっ", "10"]),
                seg("ぱーせんと", BaseRole::Counter, &["パーセント", "%"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_juppct);
        assert_eq!(r_juppct[0].top_conversion(), "10パーセント");

        let mut r_shuu = vec![ConversionResult {
            segments: vec![
                seg("しゅう", BaseRole::TempNoun, &["週"]),
                seg("に", BaseRole::Numeral, &["に", "2"]),
                seg("5", BaseRole::Numeral, &["5"]),
                seg("ぱーせんと", BaseRole::Counter, &["%"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_shuu);
        assert_eq!(r_shuu[0].top_conversion(), "週に5%");

        let mut r_range = vec![ConversionResult {
            segments: vec![
                seg("ようか", BaseRole::Numeral, &["8日", "八日"]),
                seg("から", BaseRole::CaseParticle, &["から"]),
                seg("とうか", BaseRole::Noun, &["投下", "透過"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_range);
        assert_eq!(r_range[0].top_conversion(), "8日から10日");

        let mut r_age = vec![ConversionResult {
            segments: vec![
                seg("よん", BaseRole::Numeral, &["4", "四"]),
                seg("じっさい", BaseRole::TempNoun, &["実際", "10歳"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_age);
        assert_eq!(r_age[0].top_conversion(), "40歳");

        let mut r_wara = vec![ConversionResult {
            segments: vec![
                seg("(", BaseRole::Symbol, &["("]),
                seg("わら", BaseRole::Noun, &["わら", "藁"]),
                seg(")", BaseRole::Symbol, &[")"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_wara);
        assert_eq!(r_wara[0].top_conversion(), "(笑)");

        let mut r_koko = vec![ConversionResult {
            segments: vec![
                seg("じゅうにがつ", BaseRole::Counter, &["12月"]),
                seg("ここ", BaseRole::Pronoun, &["ここ"]),
                seg("の", BaseRole::CaseParticle, &["の"]),
                seg("か", BaseRole::TopicParticle, &["か"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_koko);
        assert_eq!(r_koko[0].top_conversion(), "12月9日");

        let mut r_hyp = vec![ConversionResult {
            segments: vec![
                seg("さん", BaseRole::Numeral, &["3"]),
                seg("ろく", BaseRole::Numeral, &["6"]),
                seg("-", BaseRole::Symbol, &["-"]),
                seg("に", BaseRole::CaseParticle, &["に", "2"]),
                seg("ぜろ", BaseRole::Numeral, &["0", "ゼロ"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_hyp);
        assert_eq!(r_hyp[0].top_conversion(), "36-20");

        let mut r_ten2 = vec![ConversionResult {
            segments: vec![
                seg("にじゅうに", BaseRole::Numeral, &["22"]),
                seg("てん", BaseRole::Counter, &["点"]),
                seg("に", BaseRole::CaseParticle, &["に", "2"]),
                seg("みりめーとる", BaseRole::Counter, &["ミリメートル"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_ten2);
        assert_eq!(r_ten2[0].top_conversion(), "22.2ミリメートル");

        let mut r_tsuitachi = vec![ConversionResult {
            segments: vec![
                seg("は", BaseRole::TopicParticle, &["は"]),
                seg("つい", BaseRole::Adv, &["つい"]),
                seg("たち", BaseRole::Suffix, &["たち"]),
                seg("じゅうはち", BaseRole::Numeral, &["18"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_tsuitachi);
        assert_eq!(r_tsuitachi[0].top_conversion(), "は1日18");

        let mut r_oku = vec![ConversionResult {
            segments: vec![
                seg("さんじゅうおく", BaseRole::Numeral, &["30億", "3000000000"]),
                seg("えん", BaseRole::Counter, &["円"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_oku);
        assert_eq!(r_oku[0].top_conversion(), "30億円");
        assert_eq!(format_numeral_candidates(20_000)[0].0, "2万");

        let mut r_kakan = vec![ConversionResult {
            segments: vec![
                seg("この", BaseRole::Adnominal, &["この"]),
                seg("ふつ", BaseRole::Numeral, &["仏", "2"]),
                seg("かかん", BaseRole::Counter, &["日間"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_kakan);
        assert_eq!(r_kakan[0].top_conversion(), "この2日間");

        let mut r_dec_man = vec![ConversionResult {
            segments: vec![
                seg("18", BaseRole::Numeral, &["18"]),
                seg(".", BaseRole::Symbol, &["."]),
                seg("4", BaseRole::Numeral, &["4"]),
                seg("まん", BaseRole::Numeral, &["万"]),
                seg("えん", BaseRole::Counter, &["円"]),
            ],
            eos_conn_cost: 0,
            total_cost: 1000,
        }];
        normalize_numeral_results(&mut r_dec_man);
        assert_eq!(r_dec_man[0].top_conversion(), "18.4万円");
    }
}
