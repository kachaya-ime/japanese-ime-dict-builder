//! 品詞 ID 集約・HMM を一切経由せず、`counts/*_readings.tsv`（＋任意の Sudachi 辞書）から
//! 直接 Stage (2) 表記ゆれグループ辞書（`span_dict.db`）を生成する CLI ツール。
//!
//! - 読み単位で全品詞を横断して表記の出現回数を合算し、読み全体ベースの `priority`（上限 10,000）を付与する。
//! - 各表記には 327 品詞 ID の代わりに **1 バイトの粗い役割フラグ（`RoleFlag`）** のみを付与する。
//!
//! 例:
//! ```bash
//! cargo run --release --bin span-dict-builder -- \
//!   counts/zenz_readings.tsv counts/jawiki_readings.tsv counts/fineweb_readings.tsv \
//!   --output output/span_dict.db
//! ```

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use sudachi::dic::subset::InfoSubset;

use japanese_ime_dict_builder::span_dict::{
    BaseRole, MAX_ROLES_6BIT, RoleFlag, SpanCandidateRow, compute_reading_priorities, write_span_dict_db,
};
use japanese_ime_dict_builder::variants::{
    is_katakana_reading, katakana_to_hiragana, load_dictionary, resolve_config_path,
};

#[derive(Parser, Debug)]
#[command(name = "span-dict-builder", version, about)]
struct Cli {
    /// 入力 readings.tsv（corpus-counter 出力の 9 列 TSV、複数指定可）
    inputs: Vec<PathBuf>,

    /// 出力 SQLite DB パス
    #[arg(short = 'o', long, default_value = "artifacts/span_dict.db")]
    output: PathBuf,

    /// 許容する最大 Mode B 分割数（既定: 1）
    #[arg(long, default_value_t = 1)]
    max_split_b: usize,

    /// 1 読みあたりに保持する最大表記候補数（0 = 無制限、既定: 32）
    #[arg(long, default_value_t = 32)]
    max_cands_per_reading: usize,

    /// 採用する最小出現回数（既定: 1）
    #[arg(long, default_value_t = 1)]
    min_count: u64,

    /// `priority` 算出用の対数スケール係数（既定: 180.0、PPMI と同一単位）
    #[arg(long, default_value_t = 180.0)]
    priority_log_scale: f64,

    /// Sudachi システム辞書 (system.dic) のパス（省略時は自動検出し、base_form 付与と未出現辞書語取込を行う）
    #[arg(short = 'l', long)]
    dict: Option<PathBuf>,

    /// Sudachi 設定 JSON ファイルのパス
    #[arg(short = 'r', long)]
    config_file: Option<PathBuf>,

    /// Sudachi 辞書からの base_form 付与・未出現語取込を無効化する
    #[arg(long)]
    no_sudachi_dict: bool,
}

struct SurfaceAgg {
    total_count: u64,
    best_role_count: u64,
    role_flag: u8,
    role_counts: [u64; MAX_ROLES_6BIT],
    base_form: String,
}

impl Default for SurfaceAgg {
    fn default() -> Self {
        Self {
            total_count: 0,
            best_role_count: 0,
            role_flag: 0,
            role_counts: [0; MAX_ROLES_6BIT],
            base_form: String::new(),
        }
    }
}

impl SurfaceAgg {
    fn compute_role_mask(&self) -> u64 {
        let mut mask = 1u64 << (self.role_flag & 0x3F);
        if self.total_count == 0 {
            return mask;
        }
        // 表記の総出現回数の 1% 以上を占める BaseRole は正当な用法としてマスクに含める
        let min_thr = (self.total_count / 100).max(1);
        for (k, &c) in self.role_counts.iter().enumerate() {
            if c >= min_thr {
                mask |= 1u64 << k;
            }
        }
        mask
    }
}

/// 表層がカタカナのみで構成される助詞・助動詞ノイズ（例: `ヲ`, `モ`, `ノ`, `テ`, `ケド`, `デス`, `マス`）を判定する。
/// 地名・助数詞的用法のある `ヶ` / `ヵ` は除外対象外とする。
fn is_katakana_only_func_word(pos0: &str, surface: &str) -> bool {
    if !matches!(pos0, "助詞" | "助動詞")
        || surface.is_empty()
        || matches!(surface, "ヶ" | "ヵ")
    {
        return false;
    }
    surface.chars().all(|c| {
        matches!(c, 'ァ'..='ヶ' | 'ー' | '\u{FF66}'..='\u{FF9F}')
    })
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let inputs = if cli.inputs.is_empty() {
        let mut defaults = Vec::new();
        for name in [
            "counts/zenz_readings.tsv",
            "counts/jawiki_readings.tsv",
            "counts/fineweb_readings.tsv",
        ] {
            let p = PathBuf::from(name);
            if p.exists() {
                defaults.push(p);
            }
        }
        if defaults.is_empty() {
            bail!("入力 readings.tsv が見つかりませんでした。引数で指定してください。");
        }
        defaults
    } else {
        cli.inputs.clone()
    };

    let started = Instant::now();
    // reading -> (surface -> SurfaceAgg)
    let mut agg: HashMap<String, HashMap<String, SurfaceAgg>> = HashMap::with_capacity(256 * 1024);
    let mut rows_read = 0usize;
    let mut rows_kept = 0usize;

    for path in &inputs {
        let file = File::open(path)
            .with_context(|| format!("入力TSVを開けませんでした: {}", path.display()))?;
        let mut reader = BufReader::with_capacity(512 * 1024, file);
        let mut line = String::new();
        let mut line_no = 0usize;

        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            line_no += 1;
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                continue;
            }
            if line_no == 1 && trimmed.starts_with("reading\t") {
                continue;
            }
            rows_read += 1;

            // reading\tsurface\tleft_id\tright_id\tpos\tsplit_a\tsplit_b\tsplit_c\tcount
            let mut cols = trimmed.split('\t');
            let Some(raw_reading) = cols.next() else { continue };
            let Some(surface) = cols.next() else { continue };
            let _left_id = cols.next();
            let _right_id = cols.next();
            let Some(pos_str) = cols.next() else { continue };
            let _split_a = cols.next();
            let Some(split_b_str) = cols.next() else { continue };
            let _split_c = cols.next();
            let Some(count_str) = cols.next() else { continue };

            if !is_katakana_reading(raw_reading) {
                continue;
            }
            let Ok(split_b) = split_b_str.parse::<usize>() else { continue };
            if split_b > cli.max_split_b {
                continue;
            }
            let Ok(count) = count_str.parse::<u64>() else { continue };
            if count == 0 {
                continue;
            }

            let pos_parts: Vec<String> = pos_str.split(',').map(|s| s.to_string()).collect();
            let role = RoleFlag::from_sudachi_pos(&pos_parts, surface);
            let hira = katakana_to_hiragana(raw_reading);
            if hira.is_empty() {
                continue;
            }
            // 1〜2 文字の短いひらがな読みに対する純英字ノイズ（例: ざ -> THE）、
            // スペースを含む純 ASCII 複数語（例: Johann Sebastian Bach）、
            // およびカタカナのみの助詞（例: ヲ/モ/ノ/テ/ケド/マデ）を除外
            if (hira.chars().count() <= 2 && surface.bytes().all(|b| b.is_ascii_alphabetic()))
                || (surface.is_ascii() && surface.contains(' '))
                || is_katakana_only_func_word(
                    pos_parts.first().map(String::as_str).unwrap_or(""),
                    surface,
                )
            {
                continue;
            }

            let surf_map = agg.entry(hira).or_default();
            let entry = surf_map.entry(surface.to_string()).or_default();
            entry.total_count = entry.total_count.saturating_add(count);
            let b_idx = (role.base() as usize).min(MAX_ROLES_6BIT - 1);
            entry.role_counts[b_idx] = entry.role_counts[b_idx].saturating_add(count);
            if count > entry.best_role_count {
                entry.best_role_count = count;
                // 最頻 BaseRole を採用しつつ、既に観測された属性ビット（上位 2 bit）も保持
                let prev_attrs = entry.role_flag & 0xC0;
                entry.role_flag = role.as_u8() | prev_attrs;
            } else {
                entry.role_flag |= role.as_u8() & 0xC0;
            }
            rows_kept += 1;
        }
        eprintln!(
            "読み込み完了: {} (累計 {} 行読込 / {} 行採用, {:.1}s)",
            path.display(),
            rows_read,
            rows_kept,
            started.elapsed().as_secs_f64()
        );
    }

    // Sudachi system.dic から base_form（辞書形）を付与し、未出現の辞書登録語も取り込む
    if !cli.no_sudachi_dict {
        let resolved_config = resolve_config_path(cli.config_file.as_deref())?;
        let (dict, dict_path) = load_dictionary(cli.dict.as_deref(), resolved_config.as_deref(), None)?;
        let lexicon = dict.lexicon();
        let grammar = dict.grammar();
        let subset = InfoSubset::POS_ID
            | InfoSubset::SPLIT_B
            | InfoSubset::HEADWORD
            | InfoSubset::READING_FORM
            | InfoSubset::DICTIONARY_FORM;
        let mut base_forms_set = 0usize;
        let mut unseen_added = 0usize;

        for word_id_res in lexicon.word_ids() {
            let Ok(wid) = word_id_res else {
                continue;
            };
            let Ok(info) = lexicon.get_word_info_subset(wid, subset) else {
                continue;
            };
            let split_b = info.b_unit_split().len().max(1);
            if split_b > cli.max_split_b {
                continue;
            }
            let raw_reading = info.reading_form(lexicon);
            if !is_katakana_reading(raw_reading) {
                continue;
            }
            let surface = info.headword(lexicon);
            if surface.is_empty() {
                continue;
            }
            let hira = katakana_to_hiragana(raw_reading);
            if hira.is_empty() {
                continue;
            }
            if hira.chars().count() <= 2 && surface.bytes().all(|b| b.is_ascii_alphabetic()) {
                continue;
            }
            let dict_form = info.dictionary_form(lexicon);
            let bf = if !dict_form.is_empty() && dict_form != surface {
                dict_form.to_string()
            } else {
                String::new()
            };

            if let Some(surf_map) = agg.get_mut(&hira)
                && let Some(entry) = surf_map.get_mut(surface)
            {
                if entry.base_form.is_empty() && !bf.is_empty() {
                    entry.base_form = bf;
                    base_forms_set += 1;
                }
                continue;
            }

            // 未出現の Sudachi 辞書登録語（count = 0）を取り込む
            // ただし未出現の純 ASCII 英語（長文英語・スペース含み英語等）はカタカナ誤変換ノイズになるため除外
            if cli.min_count <= 1
                && !(surface.is_ascii() && (surface.contains(' ') || surface.len() >= 4))
            {
                let pos_id = info.pos_id();
                let pos_vec: Vec<String> = grammar
                    .pos_list
                    .get(pos_id as usize)
                    .cloned()
                    .unwrap_or_default();
                if is_katakana_only_func_word(
                    pos_vec.first().map(String::as_str).unwrap_or(""),
                    surface,
                ) {
                    continue;
                }
                let role = RoleFlag::from_sudachi_pos(&pos_vec, surface);
                let surf_map = agg.entry(hira).or_default();
                surf_map.entry(surface.to_string()).or_insert(SurfaceAgg {
                    total_count: 0,
                    best_role_count: 0,
                    role_flag: role.as_u8(),
                    role_counts: [0; MAX_ROLES_6BIT],
                    base_form: bf,
                });
                unseen_added += 1;
            }
        }
        eprintln!(
            "Sudachi辞書統合完了 ({}): base_form {} 件付与 / 未出現辞書語 {} 件追加 ({:.1}s)",
            dict_path.display(),
            base_forms_set,
            unseen_added,
            started.elapsed().as_secs_f64()
        );
    }

    // Sudachi (UniDic) の語彙素代表読み固定により常用読み・慣用読み側の出現カウントが
    // 0 または極小になる定番語を補完する（`(常用/別読み, 表層, 代表読み)`）
    const UNIDIC_READING_ALIASES: &[(&str, &str, &str)] = &[
        // 基本語
        ("にほん", "日本", "にっぽん"),
        ("わたし", "私", "わたくし"),
        ("あした", "明日", "あす"),
        ("なに", "何", "なん"),
        // 「日本」複合語（にっぽん <-> にほん）
        ("ぜんにほん", "全日本", "ぜんにっぽん"),
        ("にしにほん", "西日本", "にしにっぽん"),
        ("きたにほん", "北日本", "きたにっぽん"),
        ("みなみにほん", "南日本", "みなみにっぽん"),
        ("しんにほん", "新日本", "しんにっぽん"),
        ("だいにほん", "大日本", "だいにっぽん"),
        ("にほんこく", "日本国", "にっぽんこく"),
        ("にほんぐん", "日本軍", "にっぽんぐん"),
        ("にほんはつ", "日本初", "にっぽんはつ"),
        ("にっぽんばし", "日本橋", "にほんばし"),
        ("にほんばしえき", "日本橋駅", "にっぽんばしえき"),
        ("にっぽんじん", "日本人", "にほんじん"),
        // 「〜所」（しょ -> じょ）
        ("けんきゅうじょ", "研究所", "けんきゅうしょ"),
        ("とりひきじょ", "取引所", "とりひきしょ"),
        ("さいばんじょ", "裁判所", "さいばんしょ"),
        ("そうだんじょ", "相談所", "そうだんしょ"),
        ("せいさくじょ", "製作所", "せいさくしょ"),
        // 時間・日付
        ("さくじつ", "昨日", "きのう"),
        ("こんねん", "今年", "ことし"),
        ("まいげつ", "毎月", "まいつき"),
        ("はんねん", "半年", "はんとし"),
        ("ごにち", "後日", "ごじつ"),
        ("よくとし", "翌年", "よくねん"),
        // 定番の読みゆれ（標準的な別読みのみ。誤読・非標準読みは除外）
        ("がいしゃ", "会社", "かいしゃ"),
        ("せこう", "施工", "しこう"),
        ("りやく", "利益", "りえき"),
        ("ないそく", "内側", "うちがわ"),
        ("うわて", "上手", "じょうず"),
        ("からい", "辛い", "つらい"),
        ("からく", "辛く", "つらく"),
        ("すく", "空く", "あく"),
        ("はいれる", "入れる", "いれる"),
        ("ではいり", "出入り", "でいり"),
        ("なにじん", "何人", "なんにん"),
        ("なにびと", "何人", "なんにん"),
        ("なんぴと", "何人", "なんにん"),
        ("けい", "軽", "かるい"),
    ];
    for &(common_rd, surf, src_rd) in UNIDIC_READING_ALIASES {
        let src_info = agg.get(src_rd).and_then(|m| m.get(surf)).map(|e| {
            (e.total_count, e.best_role_count, e.role_flag, e.role_counts, e.base_form.clone())
        });
        if let Some((src_total, src_best, src_rf, src_rc, src_bf)) = src_info
            && src_total > 0
        {
            let surf_map = agg.entry(common_rd.to_string()).or_default();
            let entry = surf_map.entry(surf.to_string()).or_insert(SurfaceAgg {
                total_count: 0,
                best_role_count: 0,
                role_flag: src_rf,
                role_counts: src_rc,
                base_form: src_bf,
            });
            if entry.total_count < src_total {
                entry.total_count = src_total;
                if entry.best_role_count < src_best {
                    entry.best_role_count = src_best;
                    entry.role_flag = src_rf;
                }
                for (dst, &s) in entry.role_counts.iter_mut().zip(src_rc.iter()) {
                    *dst = (*dst).max(s);
                }
            }
        }
    }

    // 連濁助数詞エイリアス（単独 1 位は奪わず、数詞直後の Counter ブースト +1400 で勝てる下位カウントを付与）
    const RENDAKU_COUNTER_ALIASES: &[(&str, &str, &str)] = &[("ぐみ", "組", "くみ")];
    for &(rendaku_rd, surf, src_rd) in RENDAKU_COUNTER_ALIASES {
        let src_info = agg
            .get(src_rd)
            .and_then(|m| m.get(surf))
            .map(|e| (e.role_flag, e.role_counts, e.base_form.clone()));
        if let Some((src_rf, src_rc, src_bf)) = src_info {
            let surf_map = agg.entry(rendaku_rd.to_string()).or_default();
            let top_count = surf_map.values().map(|e| e.total_count).max().unwrap_or(1);
            let target_count = (top_count / 4).max(1);
            let entry = surf_map.entry(surf.to_string()).or_insert(SurfaceAgg {
                total_count: 0,
                best_role_count: 0,
                role_flag: src_rf,
                role_counts: src_rc,
                base_form: src_bf,
            });
            if entry.total_count < target_count {
                entry.total_count = target_count;
                entry.best_role_count = target_count;
                entry.role_flag = src_rf;
                for (dst, &s) in entry.role_counts.iter_mut().zip(src_rc.iter()) {
                    *dst = (*dst).max(s);
                }
            }
        }
    }

    // 変換ポリシー: 読み間違い（誤読・非標準読み）に対しては一切候補を出さない。
    // Sudachi 辞書（sudachidict_full / system.dic）の複数読みエントリを独自に照合し、
    // 一般的な標準読み（国語辞典・文化庁「国語に関する世論調査」等で本来読みと区別される語）に基づき
    // 手元 DB に実在した `(誤読, 表層)` ペアのみを選定して完全に除外する。
    // ※複合語後半の連濁（例: 知識不足の「ぶそく」）や専門分野の標準読み（例: 施工の「せこう」）は対象外。
    const MISREADING_BLOCKLIST: &[(&str, &str)] = &[
        ("じゅうふく", "重複"),     // 正: ちょうふく
        ("はっそく", "発足"),       // 正: ほっそく
        ("そうきゅう", "早急"),     // 正: さっきゅう
        ("だいがえ", "代替"),       // 正: だいたい
        ("てんぷ", "貼付"),         // 正: ちょうふ
        ("ひっしゅ", "必須"),       // 正: ひっす
        ("ぶんぴ", "分泌"),         // 正: ぶんぴつ
        ("てっかく", "的確"),       // 正: てきかく
        ("いそん", "依存"),         // 正: いぞん
        ("そうさつ", "相殺"),       // 正: そうさい
        ("もんじょ", "文書"),       // 正: ぶんしょ
        ("きぞん", "既存"),         // 正: きぞん
        ("せこう", "施行"),         // 正: しこう
        ("きょうそん", "共存"),     // 正: きょうぞん
        ("まぬかれる", "免れる"),   // 正: まぬがれる
        ("おもんばかる", "慮る"),   // 正: おもんぱかる
        ("ろうせつ", "漏洩"),       // 正: ろうえい
        ("ずざん", "杜撰"),         // 正: ずさん
        ("でつぞう", "捏造"),       // 正: ねつぞう
        ("ようだい", "容態"),       // 正: ようたい
        ("ゆずう", "融通"),         // 正: ゆうずう
        ("ぞうよう", "雑用"),       // 正: ざつよう
        ("じょごん", "助言"),       // 正: じょげん
        ("じゅうふん", "十分"),     // 正: じゅうぶん
        ("ゆいつ", "唯一"),         // 正: ゆいいつ
        ("けして", "決して"),       // 正: けっして
        ("ぐわい", "具合"),         // 正: ぐあい
        ("とおほく", "東北"),       // 正: とうほく
        ("しょじゃく", "書籍"),     // 正: しょせき
        ("れつど", "レツド"),       // 促音欠落ノイズ（最前列ど真ん中 -> 最善レツド真ん中 防止）
    ];
    for &(bad_rd, surf) in MISREADING_BLOCKLIST {
        if let Some(surf_map) = agg.get_mut(bad_rd) {
            surf_map.remove(surf);
            if surf_map.is_empty() {
                agg.remove(bad_rd);
            }
        }
    }

    // 「きごう」の読みに対する記号エントリ（1 文字記号および `(笑)` 等）のみを除外し、
    // 「記号」「揮毫」などの一般名詞・サ変名詞は残す。
    if let Some(surf_map) = agg.get_mut("きごう") {
        surf_map.retain(|_, v| BaseRole::from_u8(v.role_flag & 0x3F) != BaseRole::Symbol);
        if surf_map.is_empty() {
            agg.remove("きごう");
        }
    }

    // Sudachi 辞書に既存登録されている和語日付（`ついたち -> 1日/一日`, `はつか -> 20日`）は、
    // コーパス上で `1`+`日` 等に分割集計されるため稀語（朔/ハツカ）より下位になりやすい。
    // 新規エントリーは追加せず、既存エントリーの優先度カウントのみを上位へ補正する。
    for &(rd, primary, secondary_opt) in &[
        ("ついたち", "1日", Some("一日")),
        ("はつか", "20日", None),
        ("ぷんかん", "分間", None),
    ] {
        if let Some(surf_map) = agg.get_mut(rd) {
            let top_count = surf_map.values().map(|e| e.total_count).max().unwrap_or(0);
            if top_count > 0 {
                if let Some(e1) = surf_map.get_mut(primary)
                    && e1.total_count <= top_count
                {
                    e1.total_count = top_count.saturating_mul(2).max(top_count + 1);
                }
                if let Some(sec) = secondary_opt
                    && let Some(e2) = surf_map.get_mut(sec)
                    && e2.total_count < top_count
                {
                    e2.total_count = top_count;
                }
            }
        }
    }

    // 全読みの総出現回数を算出して読みユニグラム対数確率を計算
    let mut grand_total: u128 = 0;
    for surf_map in agg.values() {
        for v in surf_map.values() {
            grand_total += v.total_count as u128;
        }
    }
    let denom = (grand_total as f64) + (agg.len() as f64).max(1.0);

    // 文脈に依存せず平仮名表記が望ましい高頻度副詞・慣用表現（平仮名優先ポリシー）
    // ランタイム補正ではなく DB 構築時の priority 相対差（+650 相当）として焼き込む。
    const PREFER_KANA_ADVERB_READINGS: &[&str] = &[
        "ぜひ",
        "たくさん",
        "いろいろ",
        "ほとんど",
        "すべて",
        "すでに",
        "さらに",
        "おそらく",
        "もちろん",
        "やはり",
        "まったく",
        "せっかく",
        "わざわざ",
        "あらかじめ",
        "おすすめ",
        "ありがとう",
        "まず",
        "ちょうど",
        "もったい",
        "すごく",
        "たぶん",
        "すぐ",
        "いくつ",
        "なかなか",
        "ひどい",
        "ひどく",
        "ひどかっ",
        "まさに",
        "だいぶ",
        "まさか",
        "いかに",
        "いかにも",
        "おかげ",
        "おいしい",
        "たっぷり",
        "しっかり",
        "すっかり",
        "すっきり",
        "ゆっくり",
        "はっきり",
        "ので",
        "において",
        "における",
        "であって",
        "とともに",
        "かえって",
        "あえて",
        "ほぼ",
        "ついに",
        "とうとう",
        "そろそろ",
        "どんどん",
        "だんだん",
        "ますます",
    ];
    const PREFER_KANA_ADVERB_BONUS: u64 = 650;

    // 読みごとに総出現回数降順ソートして reading-wide priority と unigram_lp を算出
    let mut final_map: HashMap<String, (f64, Vec<SpanCandidateRow>)> =
        HashMap::with_capacity(agg.len());
    for (reading, surf_map) in agg {
        let reading_total: u64 = surf_map.values().map(|v| v.total_count).sum();
        let unigram_lp = (((reading_total as f64) + 1.0) / denom).ln();

        let mut items: Vec<(String, u64, RoleFlag, u64, String)> = surf_map
            .into_iter()
            .filter(|(_, v)| v.total_count >= cli.min_count || (cli.min_count <= 1 && v.total_count == 0))
            .map(|(surf, v)| {
                let mask = v.compute_role_mask();
                (surf, v.total_count, RoleFlag::from_u8(v.role_flag), mask, v.base_form)
            })
            .collect();
        if items.is_empty() {
            continue;
        }
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if cli.max_cands_per_reading > 0 && items.len() > cli.max_cands_per_reading {
            items.truncate(cli.max_cands_per_reading);
        }
        let counts: Vec<u64> = items.iter().map(|x| x.1).collect();
        let pris = compute_reading_priorities(&counts, cli.priority_log_scale);

        let mut rows: Vec<SpanCandidateRow> = items
            .into_iter()
            .zip(pris)
            .map(|((surface, _, role_flag, role_mask, base_form), priority)| SpanCandidateRow {
                surface,
                priority,
                role_flag,
                role_mask,
                base_form,
            })
            .collect();

        if PREFER_KANA_ADVERB_READINGS.contains(&reading.as_str())
            && rows.iter().any(|r| r.surface == reading)
        {
            let mut max_raw: u64 = 0;
            for r in &mut rows {
                if r.surface == reading {
                    r.priority = r.priority.saturating_add(PREFER_KANA_ADVERB_BONUS);
                    r.role_flag = RoleFlag::from_u8(r.role_flag.as_u8() | RoleFlag::ATTR_PREFER_KANA);
                }
                max_raw = max_raw.max(r.priority);
            }
            let shift = max_raw.saturating_sub(japanese_ime_dict_builder::span_dict::MAX_SPAN_PRIORITY);
            if shift > 0 {
                for r in &mut rows {
                    r.priority = r.priority.saturating_sub(shift);
                }
            }
            rows.sort_by(|a, b| {
                b.priority
                    .cmp(&a.priority)
                    .then_with(|| (b.surface == reading).cmp(&(a.surface == reading)))
                    .then_with(|| a.surface.cmp(&b.surface))
            });
        }

        final_map.insert(reading, (unigram_lp, rows));
    }

    let (num_readings, num_cands, max_chars) = write_span_dict_db(&cli.output, &final_map)?;
    eprintln!(
        "完了: {} を生成 ({} 読み / {} 候補 / 最大読み長 {} 文字, {:.1}s)",
        cli.output.display(),
        num_readings,
        num_cands,
        max_chars,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
