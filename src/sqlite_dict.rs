//! Stage (3) PPMI / Interpolated Kneser-Ney リランカー用 SQLite DB の構築・推論、
//! および 3 段階 IME エンジン共通の設定（[EngineConfig]・[DecoderStyleRules]）を提供するモジュール。

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use flate2::Compression;
use flate2::write::GzEncoder;
use rusqlite::{Connection, OpenFlags, params};
use sha2::{Digest, Sha256};

use crate::models::{ConversionResult, ConversionSegment, MAX_DICT_PRIORITY};

pub const PPMI_SCHEMA_VERSION: u32 = 2;
const IO_BUF_SIZE: usize = 256 * 1024;

/// Options for building a standalone PPMI reranker SQLite DB (`output/reranker_dict.db`).
#[derive(Debug, Clone)]
pub struct PpmiSqliteBuildOptions {
    /// Input co-occurrence TSV(s) (`word1\tword2\tcount`). Multiple files are summed by key.
    pub cooc_paths: Vec<PathBuf>,
    /// Optional directed case-frame TSV(s) (`arg\tparticle\tpred\tcount`; 3-col `arg:particle\tpred\tcount` also accepted).
    pub case_frames_paths: Vec<PathBuf>,
    /// Optional directed adjacent word-bigram TSV(s) (`>prev\tnext\tcount`).
    pub bigrams_paths: Vec<PathBuf>,
    /// Optional directed adjacent word-trigram TSV(s) (`>>prev2:prev1\tnext\tcount`).
    pub trigrams_paths: Vec<PathBuf>,
    /// Optional segmentation training TSV (`reading\tBMES\t6bit_role`) to compute and store the 25x25 BaseRole transition PMI table in `meta`.
    pub role_trans_tsv: Option<PathBuf>,
    /// Minimum co-occurrence count to read from TSV (default: `1`).
    pub min_count: u64,
    /// Optional separate minimum count for directed bigrams (defaults to `min_count`).
    pub bigram_min_count: Option<u64>,
    /// Optional separate minimum count for directed trigrams (defaults to `bigram_min_count` or `min_count`).
    pub trigram_min_count: Option<u64>,
    /// Scale factor for PPMI score (`round(pmi * scale)`, default: `100.0`).
    pub scale: f64,
    /// Optional global/per-word top filtering options for undirected co-occurrences.
    pub filter: crate::ppmi::PpmiFilterOptions,
    /// Optional global/per-word top filtering options for directed case frames.
    pub case_filter: crate::ppmi::PpmiFilterOptions,
    /// Optional global/per-word top filtering options for directed bigrams.
    pub bigram_filter: crate::ppmi::PpmiFilterOptions,
    /// Optional global/per-word top filtering options for directed trigrams.
    pub trigram_filter: crate::ppmi::PpmiFilterOptions,
    /// Scoring method for directed case frames (default: `BigramScoring::Ppmi`).
    pub case_scoring: crate::ppmi::BigramScoring,
    /// Scoring method for directed bigrams (default: `BigramScoring::Ppmi`).
    pub bigram_scoring: crate::ppmi::BigramScoring,
    /// Kneser-Ney discount parameter `D` (used when `bigram_scoring == BigramScoring::KneserNey`).
    pub kn_discount: f64,
    pub out_path: PathBuf,
    pub vacuum: bool,
    pub write_sha256: bool,
    pub write_gzip: bool,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PpmiSqliteBuildStats {
    pub num_ppmi_pairs: usize,
    pub num_cooc_pairs: usize,
    pub num_case_pairs: usize,
    pub num_bigram_pairs: usize,
    pub num_trigram_pairs: usize,
    pub db_sha256: Option<String>,
    pub sha256_path: Option<PathBuf>,
    pub gz_path: Option<PathBuf>,
    pub gz_bytes: Option<u64>,
}

/// Derives the `.sha256.txt` path for a DB path (e.g. `variants/system_dict.db` -> `variants/system_dict.sha256.txt`).
pub fn sha256_path_for_db(db_path: &Path) -> PathBuf {
    db_path.with_extension("sha256.txt")
}

/// Derives the `.gz` path for a DB path (e.g. `variants/system_dict.db` -> `variants/system_dict.db.gz`).
pub fn gzip_path_for_db(db_path: &Path) -> PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push(".gz");
    PathBuf::from(os)
}

/// Streams `db_path` in a single pass, computing its SHA-256 hex digest and optionally writing
/// a gzip-compressed copy to `gz_path`.
pub fn hash_and_optionally_gzip(
    db_path: &Path,
    gz_path: Option<&Path>,
) -> Result<(String, Option<u64>)> {
    let mut reader = File::open(db_path)
        .with_context(|| format!("生成済みDBを開けませんでした: {}", db_path.display()))?;
    let mut hasher = Sha256::new();
    let mut encoder = match gz_path {
        Some(p) => {
            let out = File::create(p)
                .with_context(|| format!("gzipファイルを作成できませんでした: {}", p.display()))?;
            Some(GzEncoder::new(
                BufWriter::with_capacity(IO_BUF_SIZE, out),
                Compression::default(),
            ))
        }
        None => None,
    };

    let mut buf = vec![0u8; IO_BUF_SIZE];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        hasher.update(chunk);
        if let Some(enc) = encoder.as_mut() {
            enc.write_all(chunk)?;
        }
    }

    let gz_bytes = if let Some(enc) = encoder {
        let mut writer = enc.finish()?;
        writer.flush()?;
        let p = gz_path.expect("gz_path present");
        Some(fs::metadata(p).map(|m| m.len()).unwrap_or(0))
    } else {
        None
    };

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }

    Ok((hex, gz_bytes))
}

/// Builds a standalone SQLite PPMI reranker DB (`output/reranker_dict.db`) from a co-occurrence TSV
/// and an optional directed case-frame TSV (`arg\tparticle\tpred\tcount`).
pub fn build_ppmi_sqlite_dict(options: &PpmiSqliteBuildOptions) -> Result<PpmiSqliteBuildStats> {
    let cooc_pairs = crate::ppmi::compute_ppmi_from_cooc_tsvs_with_options(
        &options.cooc_paths,
        options.min_count,
        options.scale,
        options.filter,
    )?;
    let case_pairs = if !options.case_frames_paths.is_empty() {
        match options.case_scoring {
            crate::ppmi::BigramScoring::Ppmi => {
                crate::ppmi::compute_ppmi_from_cooc_tsvs_with_options(
                    &options.case_frames_paths,
                    options.min_count,
                    options.scale,
                    options.case_filter,
                )?
            }
            crate::ppmi::BigramScoring::KneserNey => {
                crate::ppmi::compute_kneser_ney_bigram_from_tsvs_with_options(
                    &options.case_frames_paths,
                    options.min_count,
                    options.scale,
                    options.kn_discount,
                    options.case_filter,
                )?
            }
        }
    } else {
        Vec::new()
    };
    let bigram_pairs = if !options.bigrams_paths.is_empty() {
        let bg_min = options.bigram_min_count.unwrap_or(options.min_count);
        match options.bigram_scoring {
            crate::ppmi::BigramScoring::Ppmi => {
                crate::ppmi::compute_ppmi_from_cooc_tsvs_with_options(
                    &options.bigrams_paths,
                    bg_min,
                    options.scale,
                    options.bigram_filter,
                )?
            }
            crate::ppmi::BigramScoring::KneserNey => {
                crate::ppmi::compute_kneser_ney_bigram_from_tsvs_with_options(
                    &options.bigrams_paths,
                    bg_min,
                    options.scale,
                    options.kn_discount,
                    options.bigram_filter,
                )?
            }
        }
    } else {
        Vec::new()
    };

    let trigram_pairs = if !options.trigrams_paths.is_empty() {
        let tg_min = options
            .trigram_min_count
            .or(options.bigram_min_count)
            .unwrap_or(options.min_count);
        crate::ppmi::compute_kneser_ney_trigram_from_tsvs_with_options(
            &options.trigrams_paths,
            tg_min,
            options.scale,
            options.kn_discount,
            options.trigram_filter,
        )?
    } else {
        Vec::new()
    };

    if let Some(parent) = options.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    if options.out_path.exists() {
        fs::remove_file(&options.out_path).with_context(|| {
            format!(
                "既存のPPMI SQLite DBを削除できませんでした: {}",
                options.out_path.display()
            )
        })?;
    }

    let mut db = Connection::open(&options.out_path).with_context(|| {
        format!(
            "PPMI SQLite DBを作成できませんでした: {}",
            options.out_path.display()
        )
    })?;

    db.execute_batch(
        "PRAGMA page_size = 4096;
         PRAGMA journal_mode = OFF;
         PRAGMA synchronous = OFF;
         PRAGMA temp_store = MEMORY;
         PRAGMA cache_size = -65536;

         CREATE TABLE meta (
             key   TEXT PRIMARY KEY,
             value TEXT NOT NULL
         ) WITHOUT ROWID;

         CREATE TABLE vocab (
             w  TEXT PRIMARY KEY,
             id INTEGER NOT NULL
         ) WITHOUT ROWID;

         CREATE TABLE rerank_scores (
             id1   INTEGER NOT NULL,
             id2   INTEGER NOT NULL,
             score INTEGER NOT NULL,
             PRIMARY KEY (id1, id2)
         ) WITHOUT ROWID;",
    )?;

    let num_cooc_pairs = cooc_pairs.len();
    let num_case_pairs = case_pairs.len();
    let num_bigram_pairs = bigram_pairs.len();
    let num_trigram_pairs = trigram_pairs.len();

    // 1. 全語彙の出現頻度を集計し、高頻度語ほど小さい整数 ID（SQLite varint 1〜2 byte）を割り当てる
    let mut vocab_freq: HashMap<String, u32> = HashMap::new();
    for (w1, w2, _) in cooc_pairs
        .iter()
        .chain(case_pairs.iter())
        .chain(bigram_pairs.iter())
        .chain(trigram_pairs.iter())
    {
        *vocab_freq.entry(w1.clone()).or_insert(0) += 1;
        *vocab_freq.entry(w2.clone()).or_insert(0) += 1;
    }
    let mut vocab_list: Vec<(String, u32)> = vocab_freq.into_iter().collect();
    vocab_list.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let num_vocab = vocab_list.len();
    let mut word_to_id: HashMap<String, i64> = HashMap::with_capacity(num_vocab);
    for (idx, (w, _)) in vocab_list.into_iter().enumerate() {
        word_to_id.insert(w, idx as i64);
    }

    // 2. 全ペアを (min(id1, id2), max(id1, id2), score) へ変換し、キー順ソート＆重複排除
    let mut id_pairs: Vec<(i64, i64, i32)> =
        Vec::with_capacity(num_cooc_pairs + num_case_pairs + num_bigram_pairs + num_trigram_pairs);
    for (w1, w2, score) in cooc_pairs
        .into_iter()
        .chain(case_pairs.into_iter())
        .chain(bigram_pairs.into_iter())
        .chain(trigram_pairs.into_iter())
    {
        let i1 = word_to_id[&w1];
        let i2 = word_to_id[&w2];
        let (lo, hi) = if i1 <= i2 { (i1, i2) } else { (i2, i1) };
        id_pairs.push((lo, hi, score));
    }
    // 同一ペアが複数ソースに存在した場合は後勝ち（既存の INSERT OR REPLACE と同一挙動）
    id_pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut deduped_pairs: Vec<(i64, i64, i32)> = Vec::with_capacity(id_pairs.len());
    for p in id_pairs {
        if let Some(last) = deduped_pairs.last_mut()
            && last.0 == p.0
            && last.1 == p.1
        {
            last.2 = p.2;
        } else {
            deduped_pairs.push(p);
        }
    }
    let num_ppmi_pairs = deduped_pairs.len();

    // vocab テーブルも PRIMARY KEY (w) 昇順で投入して B-Tree ページ充填率を最大化
    let mut vocab_sorted: Vec<(String, i64)> = word_to_id.into_iter().collect();
    vocab_sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    {
        let tx = db.transaction()?;
        {
            let mut stmt = tx.prepare("INSERT INTO meta (key, value) VALUES (?1, ?2)")?;
            stmt.execute(params!["schema_version", PPMI_SCHEMA_VERSION.to_string()])?;
            stmt.execute(params!["num_vocab", num_vocab.to_string()])?;
            stmt.execute(params!["num_pairs", num_ppmi_pairs.to_string()])?;
            stmt.execute(params!["num_cooc_pairs", num_cooc_pairs.to_string()])?;
            stmt.execute(params!["num_case_pairs", num_case_pairs.to_string()])?;
            stmt.execute(params!["num_bigram_pairs", num_bigram_pairs.to_string()])?;
            stmt.execute(params!["num_trigram_pairs", num_trigram_pairs.to_string()])?;
            let bigram_scoring_str = match options.bigram_scoring {
                crate::ppmi::BigramScoring::Ppmi => "ppmi",
                crate::ppmi::BigramScoring::KneserNey => "kn",
            };
            stmt.execute(params!["bigram_scoring", bigram_scoring_str])?;
            stmt.execute(params!["score_scale", options.scale.to_string()])?;
            if let Some(ref seg_tsv) = options.role_trans_tsv {
                let table = compute_base_role_trans_pmi_from_seg_tsv(seg_tsv)?;
                stmt.execute(params!["role_trans_pmi", serialize_role_trans_pmi(&table)])?;
            }
        }
        {
            let mut stmt = tx.prepare("INSERT INTO vocab (w, id) VALUES (?1, ?2)")?;
            for (w, id) in vocab_sorted {
                stmt.execute(params![w, id])?;
            }
        }
        {
            let mut stmt = tx.prepare(
                "INSERT INTO rerank_scores (id1, id2, score) VALUES (?1, ?2, ?3)",
            )?;
            for (id1, id2, score) in deduped_pairs {
                stmt.execute(params![id1, id2, score])?;
            }
        }
        tx.commit()?;
    }

    db.execute_batch("ANALYZE;")?;
    if options.vacuum {
        db.execute_batch("VACUUM;")?;
    }
    drop(db);

    let mut stats = PpmiSqliteBuildStats {
        num_ppmi_pairs,
        num_cooc_pairs,
        num_case_pairs,
        num_bigram_pairs,
        num_trigram_pairs,
        ..Default::default()
    };
    if options.write_sha256 || options.write_gzip {
        let gz_target = options.write_gzip.then(|| gzip_path_for_db(&options.out_path));
        let (hex, gz_bytes) = hash_and_optionally_gzip(&options.out_path, gz_target.as_deref())?;
        stats.db_sha256 = Some(hex.clone());
        if options.write_sha256 {
            let sha_target = sha256_path_for_db(&options.out_path);
            fs::write(&sha_target, format!("{hex}\n")).with_context(|| {
                format!(
                    "SHA-256ファイルを書き込めませんでした: {}",
                    sha_target.display()
                )
            })?;
            stats.sha256_path = Some(sha_target);
        }
        if let Some(p) = gz_target {
            stats.gz_path = Some(p);
            stats.gz_bytes = gz_bytes;
        }
    }

    Ok(stats)
}

/// 既定フォールバック用の隣接 `BaseRole` (25x25) 遷移 PMI × 100 テーブル。
/// リランカー DB の `meta` (`key = 'role_trans_pmi'`) に格納されている場合は DB 側の値を優先する。
pub const BASE_ROLE_TRANS_PMI: [[i16; 25]; 25] = [
    [-124, -230, -141, -600, -106,  138,  104,  126,  145,  -41, -234, -207,   84,  -48,  -87, -192,   83, -564, -141,   94,  -75,   49,    3,   18, -102], //  0 OtherParticle
    [-200, -600,   65, -600,   31,  -72,  145, -600,  -28,   11,  285,  276,  112,   71,   51, -421,   79, -600, -319,  -11, -188, -117, -161,  -86, -213], //  1 CaseParticle
    [-154, -170, -194, -600, -102,  -23,  -12, -316,   44,  151,   33,   46,  137,  154,  140, -338,   38, -600, -284,  -22,  -72,   41,  -82,  -37,  150], //  2 TopicParticle
    [-202, -377,  -14, -600,  171, -134,    5, -600,  -81,   36,   52,  -13,   15,   32,   25, -372,  -22, -600, -392, -159, -337, -218, -276, -232,   32], //  3 ConjParticle
    [ -32, -245, -202,  195,  100,  -47,  -84,  169,   -3, -152, -247, -240,  -28, -179, -179, -366,  -98, -297, -218, -273, -231,  -22, -142,  -48,   73], //  4 Aux
    [  86,  127,   30, -600, -113,   -5,  -41, -600, -181, -368, -361, -383, -228, -209, -335,   38, -166,   83, -116, -133, -177, -275, -140,  -99,   43], //  5 Noun
    [   5,   95,  -12, -600,  127,  -39,  -29, -600, -158, -463, -534, -442, -224, -394, -285,   13, -258,   35, -119, -226, -574, -518, -451, -380,  -71], //  6 SahenNoun
    [  -5,  234,  133, -565,   -9, -397, -373, -600, -283, -244, -417, -379, -366, -289, -308, -304, -378, -412, -600, -454, -509, -509, -472, -538,  -28], //  7 FormalNoun
    [ 170,  150,  121, -564, -211, -132,  -68, -600,   -3,  -17,  -97,  -47,  -49,   10,   -5,  -94,  -17,   12, -286,   50, -310,  -56, -130, -222,  -52], //  8 TempNoun
    [  82,  204,  243, -558, -217, -404, -539, -600,   -3, -145, -352, -323, -299,  -63, -272, -298, -335,  136, -378, -239, -553, -464, -273, -438, -194], //  9 Pronoun
    [ -17, -206, -151,   59,   95,   22,  -17,  386,   75, -157, -463, -433,   70, -260, -109, -372,  -68, -326,  -88, -195, -215,  231, -157, -188,  -65], // 10 Verb
    [-374, -472, -221,  400,  124, -266, -213, -600, -284, -292, -324, -327, -199, -253, -343, -307, -269,   31, -419, -411, -503, -388, -260, -390, -132], // 11 VerbRenyou
    [ -44, -226, -227,  -63,  180,  -19,  -18,   37,  -33, -190,  -73,  -53,   -7, -165, -256, -105,  -59,   27, -218, -322, -440, -362, -243, -275, -122], // 12 Adj
    [-109,  -84,  -56, -600,  -30,   16,   66, -574,   65,  143,  141,  156,  199,  198,  131, -201,  220, -252, -147,   -7,   28,   27,  -21,  -42,  -78], // 13 Adv
    [-390, -600, -378, -600, -600,  179,   67,  256,  310,  -58, -319, -311,  181, -167,  -94, -315,  -12, -600,   34,  -38, -383, -297,  -64, -175, -422], // 14 Adnominal
    [-324, -600,   83, -303, -477,   39,   14, -475,   93,  331, -184, -163,   14,   62,  360,   37,   20, -600, -276,  -62,   -7,   20,  -43,   -4,  127], // 15 Conjunction
    [-365, -564, -498, -600, -241,  107,  184, -477,  -42, -379, -106,  235,   70, -226, -600, -380,  218, -400,  -76,  290, -154, -128,   -9,  -71, -310], // 16 Prefix
    [ 183,   91,    5, -433, -123,  -78, -128, -339,  -69, -274, -300, -267, -155,  -57, -269,  -37,  -43,  157, -146, -141, -141, -314,  -25, -164,   45], // 17 Suffix
    [  63,  134,   18, -600, -270, -132, -123, -600,   87, -411, -272, -230, -316, -268, -387,  -47,  -96,   69,  -54,  356, -131, -110, -199, -143,  -10], // 18 Counter
    [-196, -290, -323, -600, -600, -110, -317, -600, -327, -535, -550, -535, -436, -317, -464, -332, -176,  349,  400,  107, -541, -573, -324, -265, -273], // 19 Numeral
    [  -8,   78, -308, -600, -600,   41, -178, -600, -288, -517, -600, -600, -264, -282, -487,   16, -111,   78, -123,  -41,  346, -272, -105,   24,  -89], // 20 Place
    [ 294,    9, -193, -600, -600,   60, -112, -600, -174, -553, -600, -514, -321, -211, -588,  -31, -153,   30, -240, -214, -302, -175, -197,   37, -199], // 21 Country
    [ 105,    9,  -89, -600, -378,    9, -116, -600, -173, -197, -393, -474, -332,  -78, -236, -198,  -76,  193, -211, -140, -274, -438,  400,  -74,   25], // 22 Person
    [ 114,    6, -101, -600, -443,   11, -115, -600, -121, -277, -535, -509, -285, -200, -224,  -33, -130,   96, -127,  173,   83, -280,  -76,  188,   92], // 23 Proper
    [-184,  -90,  135, -600, -315,   58,  -25, -395,  102,  212, -126, -116,   43,  178,  209,  230,  130, -366, -205,   91,  170,  214,  188,  213, -169], // 24 Symbol
];

/// 動的サイズ（1..=64 クラス）対応の隣接 `BaseRole` 遷移 PMI × 100 テーブル。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleTransTable {
    pub num_roles: usize,
    pub scores: Vec<i16>,
}

impl RoleTransTable {
    /// 既定フォールバック（25x25）テーブルを生成する。
    pub fn default_25() -> Self {
        let mut scores = Vec::with_capacity(25 * 25);
        for row in &BASE_ROLE_TRANS_PMI {
            scores.extend_from_slice(row);
        }
        Self {
            num_roles: 25,
            scores,
        }
    }

    #[inline]
    pub fn get(&self, prev: usize, cur: usize) -> i16 {
        if prev < self.num_roles && cur < self.num_roles {
            self.scores[prev * self.num_roles + cur]
        } else {
            0
        }
    }
}

/// `seg-data-builder` 形式 TSV（`reading\tBMES\t6bit_role`）から動的サイズ（N×N、最大 64×64）の
/// `BaseRole` 遷移 PMI × 100 テーブルを集計する。
pub fn compute_base_role_trans_pmi_from_seg_tsv(path: &Path) -> Result<RoleTransTable> {
    use std::io::BufRead as _;

    let file = File::open(path).with_context(|| {
        format!(
            "BaseRole 遷移集計用の教師データ TSV を開けませんでした: {}",
            path.display()
        )
    })?;
    let reader = BufReader::with_capacity(IO_BUF_SIZE, file);
    const MAX_ROLES: usize = 64;
    let mut trans = vec![0u64; MAX_ROLES * MAX_ROLES];
    let mut row_sums = [0u64; MAX_ROLES];
    let mut col_sums = [0u64; MAX_ROLES];
    let mut total: u64 = 0;
    let mut max_role_seen: usize = 0;

    let decode_role = |b: u8| -> Option<usize> {
        match b {
            b'0'..=b'9' => Some((b - b'0') as usize),
            b'A'..=b'Z' => Some(10 + (b - b'A') as usize),
            b'a'..=b'z' => Some(36 + (b - b'a') as usize),
            b'-' => Some(62),
            b'_' => Some(63),
            _ => None,
        }
    };

    for line in reader.lines() {
        let line = line?;
        let mut it = line.split('\t');
        let _reading = it.next();
        let Some(bmes) = it.next() else {
            continue;
        };
        let Some(roles) = it.next() else {
            continue;
        };
        let bmes_b = bmes.as_bytes();
        let roles_b = roles.as_bytes();
        if bmes_b.len() != roles_b.len() {
            continue;
        }
        let mut prev: Option<usize> = None;
        for (&bm, &rc) in bmes_b.iter().zip(roles_b.iter()) {
            if bm == b'B' || bm == b'S' {
                if let Some(r) = decode_role(rc) {
                    if r > max_role_seen {
                        max_role_seen = r;
                    }
                    if let Some(pr) = prev {
                        trans[pr * MAX_ROLES + r] += 1;
                        row_sums[pr] += 1;
                        col_sums[r] += 1;
                        total += 1;
                    }
                    prev = Some(r);
                } else {
                    prev = None;
                }
            }
        }
    }

    let num_roles = (max_role_seen + 1).clamp(crate::span_dict::NUM_ACTIVE_ROLES, MAX_ROLES);
    let mut scores = vec![0i16; num_roles * num_roles];
    if total == 0 {
        return Ok(RoleTransTable { num_roles, scores });
    }
    let denom_marg = (total as f64) + (num_roles as f64);
    for p in 0..num_roles {
        let denom_cond = (row_sums[p] as f64) + (num_roles as f64);
        for c in 0..num_roles {
            let p_cond = (trans[p * MAX_ROLES + c] as f64 + 1.0) / denom_cond;
            let p_marg = (col_sums[c] as f64 + 1.0) / denom_marg;
            let pmi100 = ((p_cond / p_marg).log2() * 100.0).round() as i32;
            scores[p * num_roles + c] = pmi100.clamp(-600, 400) as i16;
        }
    }
    Ok(RoleTransTable { num_roles, scores })
}

/// 動的サイズ N×N `BaseRole` 遷移 PMI テーブルを `meta` 格納用のカンマ区切り文字列へ変換する。
pub fn serialize_role_trans_pmi(table: &RoleTransTable) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(table.scores.len() * 5);
    for (idx, &v) in table.scores.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(&mut out, "{v}");
    }
    out
}

/// `meta` (`role_trans_pmi`) のカンマ区切り文字列から動的サイズ N×N（1..=64）の遷移テーブルを復元する。
pub fn parse_role_trans_pmi(s: &str) -> Option<RoleTransTable> {
    let mut scores = Vec::new();
    for tok in s.split(',') {
        let v: i16 = tok.trim().parse().ok()?;
        scores.push(v);
        if scores.len() > 64 * 64 {
            return None;
        }
    }
    let len = scores.len();
    let n = (len as f64).sqrt().round() as usize;
    if (1..=64).contains(&n) && n * n == len {
        Some(RoleTransTable {
            num_roles: n,
            scores,
        })
    } else {
        None
    }
}

/// Standalone SQLite-backed PPMI candidate reranker (`output/reranker_dict.db`).
/// Operates independently of `span_dict.db` as a pluggable post-SpanExpand reranker.
pub struct PpmiReranker {
    conn_db: Connection,
    vocab_cache: std::cell::RefCell<HashMap<String, Option<i64>>>,
    score_cache: std::cell::RefCell<HashMap<(i64, i64), Option<i64>>>,
    role_trans_pmi: RoleTransTable,
    pub num_pairs: usize,
    pub context_window: usize,
    pub path_ppmi_weight: i64,
    pub case_frame_weight: i64,
    pub bigram_weight: i64,
    pub trigram_weight: i64,
    pub rank_penalty: i64,
    pub priority_gap_weight: i64,
    pub surface_beam_width: usize,
    pub path_priority_weight: i64,
    pub min_rerank_priority: u64,
    pub role_trans_weight: i64,
    pub path_role_trans_weight: i64,
    pub left_topic_weight: i64,
    pub style_rules: DecoderStyleRules,
}

impl PpmiReranker {
    pub fn open(path: &Path) -> Result<Self> {
        let conn_db = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("PPMI SQLite DBを開けませんでした: {}", path.display()))?;

        let _ = conn_db.execute_batch(
            "PRAGMA mmap_size = 268435456;
             PRAGMA cache_size = -65536;
             PRAGMA journal_mode = OFF;
             PRAGMA synchronous = OFF;
             PRAGMA temp_store = MEMORY;",
        );

        let has_tables: bool = conn_db
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='vocab')
                    AND EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='rerank_scores')",
                [],
                |row| row.get(0),
            )
            .unwrap_or(false);
        if !has_tables {
            bail!(
                "指定されたDBに v2 スキーマ（vocab / rerank_scores テーブル）が存在しません: {}",
                path.display()
            );
        }

        let num_pairs: usize = conn_db
            .query_row(
                "SELECT value FROM meta WHERE key = 'num_pairs'",
                [],
                |row| row.get::<_, String>(0),
            )
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);

        let role_trans_pmi: RoleTransTable = conn_db
            .query_row(
                "SELECT value FROM meta WHERE key = 'role_trans_pmi'",
                [],
                |row| row.get::<_, String>(0),
            )
            .ok()
            .and_then(|v| parse_role_trans_pmi(&v))
            .unwrap_or_else(RoleTransTable::default_25);

        let cfg = EngineConfig::load_or_default(None);
        let style_rules = DecoderStyleRules::load_or_default(None);
        Ok(Self {
            conn_db,
            vocab_cache: std::cell::RefCell::new(HashMap::with_capacity(4096)),
            score_cache: std::cell::RefCell::new(HashMap::with_capacity(8192)),
            role_trans_pmi,
            num_pairs,
            context_window: cfg.context_window,
            path_ppmi_weight: cfg.path_ppmi_weight,
            case_frame_weight: cfg.case_frame_weight,
            bigram_weight: cfg.bigram_weight,
            trigram_weight: cfg.trigram_weight,
            rank_penalty: cfg.rank_penalty,
            priority_gap_weight: cfg.priority_gap_weight,
            surface_beam_width: cfg.surface_beam_width,
            path_priority_weight: cfg.path_priority_weight,
            min_rerank_priority: 0,
            role_trans_weight: Self::DEFAULT_ROLE_TRANS_WEIGHT,
            path_role_trans_weight: 0,
            left_topic_weight: Self::DEFAULT_LEFT_TOPIC_WEIGHT,
            style_rules,
        })
    }

    /// 推論時の内容語ベース参照ウィンドウ幅の既定値（共起集計 `window=2` 辞書に対して最良）
    pub const DEFAULT_CONTEXT_WINDOW: usize = 4;
    /// パス間リランキング時の PPMI 重みの既定値
    pub const DEFAULT_PATH_PPMI_WEIGHT: i64 = 6;
    /// 有向格フレーム共起 (`arg:particle -> pred`) の重み係数の既定値
    pub const DEFAULT_CASE_FRAME_WEIGHT: i64 = 2;
    /// 有向・隣接単語バイグラム (`>prev -> next`) の重み係数の既定値
    pub const DEFAULT_BIGRAM_WEIGHT: i64 = 1;
    /// 有向・隣接単語トライグラム (`>>prev2:prev1 -> next`) の重み係数の既定値
    pub const DEFAULT_TRIGRAM_WEIGHT: i64 = 1;
    /// 元の頻度順位ペナルティの既定値
    pub const DEFAULT_RANK_PENALTY: i64 = 350;
    /// priority 差分（対数頻度比）ペナルティ重みの既定値（1 = priority を PPMI 単位で直接加算、0 = 従来順位ペナルティ）
    pub const DEFAULT_PRIORITY_GAP_WEIGHT: i64 = 1;
    /// パス内表記ビーム探索のビーム幅の既定値（0 または 1 = 従来 2-pass 貪欲法、>= 2 = ビーム探索）
    pub const DEFAULT_SURFACE_BEAM_WIDTH: usize = 0;
    /// パス間リランキング時の選択表記 priority ギャップペナルティ重み（0 = 無効）
    pub const DEFAULT_PATH_PRIORITY_WEIGHT: i64 = 0;
    /// 隣接 `BaseRole` (N×N) 遷移 PMI テーブルの重みの既定値（100 = x1.0、40 = x0.4）
    pub const DEFAULT_ROLE_TRANS_WEIGHT: i64 = 40;
    /// 左文脈の長距離トピック共起（`recent_content` 外の `left_content_all`）の重みの既定値（100 = x1.0）
    pub const DEFAULT_LEFT_TOPIC_WEIGHT: i64 = 75;

    /// 内容語ベースの参照ウィンドウ幅を変更する（既定: 4）。
    pub fn with_context_window(mut self, window: usize) -> Self {
        self.context_window = window.max(1);
        self
    }

    /// パス間リランキング時の PPMI 重みを変更する（既定: 4）。
    pub fn with_path_ppmi_weight(mut self, weight: i64) -> Self {
        self.path_ppmi_weight = weight.max(0);
        self
    }

    /// 有向格フレーム共起の重みを変更する（既定: 2）。
    pub fn with_case_frame_weight(mut self, weight: i64) -> Self {
        self.case_frame_weight = weight.max(0);
        self
    }

    /// 有向・隣接単語バイグラムの重みを変更する（既定: 1）。
    pub fn with_bigram_weight(mut self, weight: i64) -> Self {
        self.bigram_weight = weight.max(0);
        self
    }

    /// 有向・隣接単語トライグラムの重みを変更する（既定: 1）。
    pub fn with_trigram_weight(mut self, weight: i64) -> Self {
        self.trigram_weight = weight.max(0);
        self
    }

    /// 元の頻度順位ペナルティを変更する（既定: 300）。
    pub fn with_rank_penalty(mut self, penalty: i64) -> Self {
        self.rank_penalty = penalty.max(0);
        self
    }

    /// priority 差分（対数頻度比）ペナルティ重みを変更する（0 で従来方式）。
    pub fn with_priority_gap_weight(mut self, weight: i64) -> Self {
        self.priority_gap_weight = weight.max(0);
        self
    }

    /// 隣接 `BaseRole` (25x25) 遷移 PMI テーブルの重みを変更する（100 = x1.0、0 = 無効）。
    pub fn with_role_trans_weight(mut self, weight: i64) -> Self {
        self.role_trans_weight = weight.max(0);
        self
    }

    /// パス間リランキング時の隣接 `BaseRole` 遷移 PMI 重みを変更する（100 = x1.0、0 = 無効）。
    pub fn with_path_role_trans_weight(mut self, weight: i64) -> Self {
        self.path_role_trans_weight = weight.max(0);
        self
    }

    /// 左文脈の長距離トピック共起の重みを変更する（100 = x1.0、0 = 無効）。
    pub fn with_left_topic_weight(mut self, weight: i64) -> Self {
        self.left_topic_weight = weight.max(0);
        self
    }

    /// パス内表記ビーム探索のビーム幅を変更する（0 または 1 で従来 2-pass 貪欲法）。
    pub fn with_surface_beam_width(mut self, width: usize) -> Self {
        self.surface_beam_width = width;
        self
    }

    /// パス間リランキング時の選択表記 priority ギャップペナルティ重みを変更する。
    pub fn with_path_priority_weight(mut self, weight: i64) -> Self {
        self.path_priority_weight = weight.max(0);
        self
    }

    /// `EngineConfig` からパラメータを一括設定する。
    pub fn with_engine_config(mut self, config: &EngineConfig) -> Self {
        self.context_window = config.context_window;
        self.path_ppmi_weight = config.path_ppmi_weight;
        self.case_frame_weight = config.case_frame_weight;
        self.bigram_weight = config.bigram_weight;
        self.trigram_weight = config.trigram_weight;
        self.rank_penalty = config.rank_penalty;
        self.priority_gap_weight = config.priority_gap_weight;
        self.surface_beam_width = config.surface_beam_width;
        self.path_priority_weight = config.path_priority_weight;
        self
    }

    /// PPMI 昇格対象とする最小 priority 閾値を設定する（0 = 無制限）。
    pub fn with_min_rerank_priority(mut self, min_prio: u64) -> Self {
        self.min_rerank_priority = min_prio;
        self
    }

    /// `vocab` テーブルに登録された全語彙を集合として読み込む。
    pub fn load_vocab(&self) -> Result<std::collections::HashSet<String>> {
        let mut vocab = std::collections::HashSet::with_capacity(200_000);
        let mut stmt = self.conn_db.prepare("SELECT w FROM vocab")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            vocab.insert(row.get::<_, String>(0)?);
        }
        Ok(vocab)
    }

    /// `InputConnection.getTextBeforeCursor(...)` 等から取得したカーソル左側の生文字列から、
    /// Sudachi を使わずに `rerank_scores` の語彙のみで左文脈トークン列を軽量抽出する（Pure Kotlin 移植用参照実装）。
    ///
    /// - 直近の文区切り（`\n`, `\r`, `。`, `！`, `？`, `!`, `?`）より右側・末尾最大 64 文字を対象とする。
    /// - 末尾から左へ逆方向最長一致（最大 8 文字）で `rerank_scores` 登録語および主要助詞（`の/を/が/に/で/へ/と/から/は/も`）を抽出し、
    ///   内容語が `max_content_tokens` 個集まった時点で終了する。
    pub fn extract_left_context(
        &self,
        text_before_cursor: &str,
        max_content_tokens: usize,
    ) -> Vec<String> {
        use crate::ppmi::{CLASS_NUMERAL, is_japanese_surface};

        if text_before_cursor.is_empty() || max_content_tokens == 0 {
            return Vec::new();
        }

        // 直近の文区切りより右側のみを切り出す
        let after_boundary = match text_before_cursor
            .rfind(|c: char| matches!(c, '\n' | '\r' | '。' | '！' | '？' | '!' | '?'))
        {
            Some(idx) => {
                let ch = text_before_cursor[idx..].chars().next().unwrap();
                &text_before_cursor[idx + ch.len_utf8()..]
            }
            None => text_before_cursor,
        };
        let trimmed = after_boundary.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }

        // 末尾最大 128 文字に制限（長距離トピック語も回収する）
        let chars: Vec<char> = trimmed.chars().collect();
        let start_char = chars.len().saturating_sub(128);
        let tail_chars = &chars[start_char..];
        let mut offsets: Vec<usize> = Vec::with_capacity(tail_chars.len() + 1);
        let tail_str: String = tail_chars.iter().collect();
        for (b, _) in tail_str.char_indices() {
            offsets.push(b);
        }
        offsets.push(tail_str.len());

        let Ok(mut stmt) = self
            .conn_db
            .prepare_cached("SELECT 1 FROM vocab WHERE w = ?1 OR w = ?2 LIMIT 1")
        else {
            return Vec::new();
        };
        let mut has_vocab = |word: &str| -> bool {
            let bg_key = crate::ppmi::format_bigram_key(word);
            stmt.query_row(params![word, bg_key], |row| row.get::<_, i64>(0))
                .is_ok()
        };

        let is_digit_char = |c: char| c.is_ascii_digit() || ('０'..='９').contains(&c);

        let mut rev_tokens: Vec<String> = Vec::new();
        let mut content_count = 0usize;
        let mut end = tail_chars.len();
        const MAX_WORD_CHARS: usize = 8;

        while end > 0 && content_count < max_content_tokens {
            // 1) 末尾が 2 文字助詞「から」
            if end >= 2 && tail_chars[end - 2] == 'か' && tail_chars[end - 1] == 'ら' {
                // 直前に語がある・または単独なら助詞として採用（ただし語彙「から…」の一部でない場合）
                rev_tokens.push("から".to_string());
                end -= 2;
                continue;
            }
            // 2) 末尾が 1 文字の格助詞・係助詞
            let last_ch = tail_chars[end - 1];
            if matches!(last_ch, 'の' | 'を' | 'が' | 'に' | 'で' | 'へ' | 'と' | 'は' | 'も') {
                // まず 2 文字以上の語彙（例: 「もの」「こと」等）が末尾一致しないか確認
                let mut matched_longer: Option<(usize, &str)> = None;
                let max_l = end.min(MAX_WORD_CHARS);
                for len in (2..=max_l).rev() {
                    let sub = &tail_str[offsets[end - len]..offsets[end]];
                    if is_japanese_surface(sub) && has_vocab(sub) {
                        matched_longer = Some((len, sub));
                        break;
                    }
                }
                if let Some((len, sub)) = matched_longer {
                    rev_tokens.push(sub.to_string());
                    content_count += 1;
                    end -= len;
                } else {
                    rev_tokens.push(last_ch.to_string());
                    end -= 1;
                }
                continue;
            }
            // 3) 数字の連続 -> <数詞>
            if is_digit_char(last_ch) {
                let mut s = end - 1;
                while s > 0 && is_digit_char(tail_chars[s - 1]) {
                    s -= 1;
                }
                rev_tokens.push(CLASS_NUMERAL.to_string());
                content_count += 1;
                end = s;
                continue;
            }
            // 4) 逆方向最長一致（最大 8 文字 -> 1 文字）
            let max_l = end.min(MAX_WORD_CHARS);
            let mut found: Option<(usize, &str)> = None;
            for len in (1..=max_l).rev() {
                let sub = &tail_str[offsets[end - len]..offsets[end]];
                if is_japanese_surface(sub) && has_vocab(sub) {
                    found = Some((len, sub));
                    break;
                }
            }
            if let Some((len, sub)) = found {
                rev_tokens.push(sub.to_string());
                content_count += 1;
                end -= len;
            } else {
                end -= 1;
            }
        }

        rev_tokens.reverse();
        // 先頭（左端）に内容語を伴わない孤立助詞が残った場合は除去する
        let first_content = rev_tokens.iter().position(|t| {
            !matches!(
                t.as_str(),
                "の" | "を" | "が" | "に" | "で" | "へ" | "と" | "から" | "は" | "も"
            )
        });
        match first_content {
            Some(0) => rev_tokens,
            Some(idx) => rev_tokens.split_off(idx),
            None => rev_tokens,
        }
    }

    pub fn rerank(&self, results: &mut [ConversionResult]) -> Result<()> {
        self.rerank_with_left_context(results, &[])
    }

    pub fn rerank_with_left_context(
        &self,
        results: &mut [ConversionResult],
        left_context: &[String],
    ) -> Result<()> {
        use crate::ppmi::{
            CoocPosClass, format_bigram_key, format_case_key, format_trigram_key,
            is_case_particle_surface, is_class_token, is_japanese_surface,
        };
        use crate::span_dict::{BaseRole, RoleFlag};

        #[inline]
        fn is_left_particle(tok: &str) -> bool {
            matches!(tok, "の" | "を" | "が" | "に" | "で" | "へ" | "と" | "から" | "は" | "も")
        }

        let rank_penalty: i64 = self.rank_penalty;
        let priority_gap_weight: i64 = self.priority_gap_weight;
        let surface_beam_width: usize = self.surface_beam_width;
        let path_priority_weight: i64 = self.path_priority_weight;
        let min_rerank_priority: u64 = self.min_rerank_priority;
        let role_trans_weight: i64 = self.role_trans_weight;
        let path_role_trans_weight: i64 = self.path_role_trans_weight;
        let left_topic_weight: i64 = self.left_topic_weight;
        let role_trans_pmi = &self.role_trans_pmi;
        /// PPMI を照会する最大候補数（旧 Mozc 互換ラティスは品詞別のため 8、スパン展開は全品詞合算のため 20）
        const MAX_RERANK_CANDIDATES: usize = 8;
        const MAX_SPAN_RERANK_CANDIDATES: usize = 20;
        /// 先頭候補からの priority 差がこの値を超える低頻度候補は、逆転不能なため SQLite 照会を省略する
        const MAX_SPAN_PRIORITY_GAP: u64 = 1600;
        /// ひらがな優先語（ATTR_PREFER_KANA: ため/よう/もの/こと 等）は PPMI/バイグラム対象外で 0 点になるため、
        /// 漢字側（為/様/物/事 等）の過剰昇格を抑えるためのベースライン補正
        const KANA_PREFER_PROTECT_BONUS: i64 = 250;
        // 内容語ベースの参照ウィンドウ幅（既定 4、`with_context_window` で変更可能）
        let context_window: usize = self.context_window;
        // パス間リランキング時の PPMI 重み（adjusted_cost = total_cost - path_ppmi_sum * path_ppmi_weight）
        let path_ppmi_weight: i64 = self.path_ppmi_weight;
        // 有向格フレーム共起 (`arg:particle -> pred`) の重み係数
        let case_frame_weight: i64 = self.case_frame_weight;
        // 有向・隣接単語バイグラム (`>prev -> next`) の重み係数
        let bigram_weight: i64 = self.bigram_weight;
        // 有向・隣接単語トライグラム (`>>prev2:prev1 -> next`) の重み係数
        let trigram_weight: i64 = self.trigram_weight;
        /// 左文脈に既出の内容語表記が再登場したときのキャッシュブースト（PPMI 1 ペア相当）
        const LEFT_REPEAT_BONUS: i64 = 400;

        // 左文脈から内容語列（ウィンドウ共起用）、末尾 2 トークン（2-gram / 3-gram 用）、
        // および末尾の `[内容語, 格助詞]` スロット（左文脈→新入力先頭述語の格フレーム用）を抽出
        let left_content_all: Vec<String> = left_context
            .iter()
            .filter(|t| !t.is_empty() && !is_left_particle(t))
            .cloned()
            .collect();
        let left_surface_set: std::collections::HashSet<&str> = left_content_all
            .iter()
            .map(String::as_str)
            .filter(|t| !is_class_token(t))
            .collect();
        // 長距離トピック共起用（重複排除済み・最大 16 語・新しい語を優先）
        let mut left_topic_words: Vec<&str> = Vec::new();
        {
            let mut seen_topic: std::collections::HashSet<&str> = std::collections::HashSet::new();
            for tok in left_content_all.iter().rev() {
                let s = tok.as_str();
                if !is_class_token(s) && seen_topic.insert(s) {
                    left_topic_words.push(s);
                    if left_topic_words.len() >= 16 {
                        break;
                    }
                }
            }
        }
        let left_tail: &[String] = if left_content_all.len() > context_window {
            &left_content_all[left_content_all.len() - context_window..]
        } else {
            &left_content_all
        };
        let left_bg_tokens: Vec<(String, bool)> = left_context
            .iter()
            .filter(|t| !t.is_empty())
            .map(|t| {
                let is_surf = !is_left_particle(t) && !is_class_token(t);
                (t.clone(), is_surf)
            })
            .collect();
        let left_bg_1: Option<(String, bool)> = left_bg_tokens.last().cloned();
        let left_bg_2: Option<(String, bool)> = if left_bg_tokens.len() >= 2 {
            Some(left_bg_tokens[left_bg_tokens.len() - 2].clone())
        } else {
            None
        };
        let left_trailing_case: Option<(String, String)> = if left_bg_tokens.len() >= 2 {
            let (p_tok, _) = &left_bg_tokens[left_bg_tokens.len() - 1];
            let (a_tok, _) = &left_bg_tokens[left_bg_tokens.len() - 2];
            if is_case_particle_surface(p_tok) && !is_left_particle(a_tok) {
                Some((a_tok.clone(), p_tok.clone()))
            } else {
                None
            }
        } else {
            None
        };

        let mut vocab_stmt = self
            .conn_db
            .prepare_cached("SELECT id FROM vocab WHERE w = ?1")?;
        let mut score_stmt = self
            .conn_db
            .prepare_cached("SELECT score FROM rerank_scores WHERE id1 = ?1 AND id2 = ?2")?;
        let mut vocab_cache = self.vocab_cache.borrow_mut();
        let mut score_cache = self.score_cache.borrow_mut();
        if vocab_cache.len() > 32_768 {
            vocab_cache.clear();
        }
        if score_cache.len() > 65_536 {
            score_cache.clear();
        }
        let mut lookup_cached = |a: &str, b: &str| -> Option<i64> {
            let id_a = if let Some(&cached) = vocab_cache.get(a) {
                cached
            } else {
                let v = vocab_stmt
                    .query_row(params![a], |row| row.get::<_, i64>(0))
                    .ok();
                vocab_cache.insert(a.to_string(), v);
                v
            }?;
            let id_b = if let Some(&cached) = vocab_cache.get(b) {
                cached
            } else {
                let v = vocab_stmt
                    .query_row(params![b], |row| row.get::<_, i64>(0))
                    .ok();
                vocab_cache.insert(b.to_string(), v);
                v
            }?;
            let key = if id_a <= id_b { (id_a, id_b) } else { (id_b, id_a) };
            if let Some(&cached) = score_cache.get(&key) {
                return cached;
            }
            let val = score_stmt
                .query_row(params![key.0, key.1], |row| row.get::<_, i64>(0))
                .ok()
                .filter(|&s| s > 0);
            score_cache.insert(key, val);
            val
        };

        /// 用言セグメント `seg_idx` に係りうる `内容語 + 格助詞` スロット `(arg, particle)` を最大 3 件探す。
        /// 補助記号・記号・接続詞・他の述語（サ変名詞を除く純粋用言）で探索を打ち切る。
        /// 入力先頭が格助詞 (`j == 0`) の場合は `left_tail` の末尾語を項 `arg` として引き継ぎ、
        /// 文頭到達時に `left_trailing_case`（カーソル左側末尾の `[内容語, 格助詞]`）があればそれも引き継ぐ。
        fn find_preceding_case_slots<'a>(
            segments: &'a [ConversionSegment],
            context_tokens: &'a [Option<String>],
            left_tail: &'a [String],
            left_trailing_case: Option<(&'a str, &'a str)>,
            seg_idx: usize,
        ) -> Vec<(&'a str, &'a str)> {
            let mut out: Vec<(&'a str, &'a str)> = Vec::new();
            let mut j = seg_idx;
            let mut reached_start = true;
            while j > 0 && out.len() < 3 {
                j -= 1;
                let s = &segments[j];
                let sb = s.role.base();
                if sb.is_clause_boundary() || sb.is_strict_predicate() {
                    reached_start = false;
                    break;
                }
                let surf = s.top_surface();
                if s.role.is_case_particle(surf) {
                    if j > 0 {
                        if let Some(ref arg) = context_tokens[j - 1] {
                            out.push((arg.as_str(), surf));
                        }
                    } else if let Some(arg) = left_tail.last().filter(|t| !t.is_empty()) {
                        out.push((arg.as_str(), surf));
                    }
                }
            }
            if reached_start
                && out.len() < 3
                && let Some((arg, particle)) = left_trailing_case
            {
                out.push((arg, particle));
            }
            out
        }
        let left_trailing_case_ref: Option<(&str, &str)> = left_trailing_case
            .as_ref()
            .map(|(a, p)| (a.as_str(), p.as_str()));

        // `config/decoder_style_rules.json` の `verb_style_by_context` に基づき、
        // 文脈に応じて対象動詞の 1 位候補を切り替える（元の表記も 2 位以降に保持）。
        let verb_style_cfg = &self.style_rules.verb_style_by_context;
        let apply_verb_style_by_context = |segments: &mut [ConversionSegment]| {
            if verb_style_cfg.target_pos_prefix.is_empty() {
                return;
            }
            let n = segments.len();
            for seg_idx in 1..n {
                let prev_base = segments[seg_idx - 1].role.base();
                let prev_surf = segments[seg_idx - 1].top_surface();
                let is_case_particle = prev_base == BaseRole::CaseParticle;
                let is_te_particle = prev_base == BaseRole::ConjParticle
                    && matches!(prev_surf, "て" | "で");
                if !is_case_particle && !is_te_particle {
                    continue;
                }
                let prev_is_wo = prev_surf == "を";
                let seg = &mut segments[seg_idx];
                let role_is_verb_or_aux = seg.role.base().is_verb_or_aux()
                    || seg
                        .candidate_roles
                        .values()
                        .any(|&rf| RoleFlag::from_u8(rf).base().is_verb_or_aux());
                if !role_is_verb_or_aux || seg.candidates.len() < 2 {
                    continue;
                }
                // ユーザー学習語（priority > MAX_DICT_PRIORITY）は上書きしない
                if seg.candidates[0].1 > MAX_DICT_PRIORITY {
                    continue;
                }

                if is_case_particle && seg.candidates[0].0 == seg.reading {
                    // 本動詞用法: 2位以降の最初の対象漢字候補を 1 位へ昇格
                    if let Some(kanji_idx) = seg
                        .candidates
                        .iter()
                        .enumerate()
                        .skip(1)
                        .find_map(|(idx, (surf, _))| {
                            if !is_japanese_surface(surf) || surf == &seg.reading {
                                return None;
                            }
                            let base = seg.ppmi_key_for(surf);
                            let ok = verb_style_cfg
                                .main_verb_kanji_any_case
                                .iter()
                                .any(|v| v == base)
                                || (!prev_is_wo
                                    && verb_style_cfg
                                        .main_verb_kanji_non_wo
                                        .iter()
                                        .any(|v| v == base));
                            ok.then_some(idx)
                        })
                    {
                        let chosen = seg.candidates.remove(kanji_idx);
                        seg.candidates.insert(0, chosen);
                    }
                } else if is_te_particle && seg.candidates[0].0 != seg.reading {
                    // 補助動詞用法（「〜てみる」「〜ておく」「〜ていく」「〜てくる」「〜てあげる」等）:
                    // ひらがな表記を 1 位へ昇格（元の漢字表記は 2 位に保持）
                    let top_base = seg.ppmi_key_for(&seg.candidates[0].0);
                    let is_aux_hiragana_verb = verb_style_cfg
                        .aux_verb_hiragana_after_te
                        .iter()
                        .any(|v| v == top_base);
                    if is_aux_hiragana_verb
                        && let Some(hira_idx) = seg
                            .candidates
                            .iter()
                            .enumerate()
                            .skip(1)
                            .position(|(_, (s, _))| s == &seg.reading)
                            .map(|i| i + 1)
                    {
                        let chosen = seg.candidates.remove(hira_idx);
                        seg.candidates.insert(0, chosen);
                    }
                }
            }
        };

        let mut path_scores: Vec<(i64, usize)> = Vec::with_capacity(results.len());

        for (path_idx, res) in results.iter_mut().enumerate() {
            let n = res.segments.len();
            if n == 0 {
                path_scores.push((res.total_cost, path_idx));
                continue;
            }
            if n < 2 && left_tail.is_empty() && left_bg_tokens.is_empty() {
                apply_verb_style_by_context(&mut res.segments);
                path_scores.push((res.total_cost, path_idx));
                continue;
            }
            let mut content_indices: Vec<usize> = Vec::with_capacity(n);
            let mut context_tokens: Vec<Option<String>> = Vec::with_capacity(n);
            for (idx, s) in res.segments.iter().enumerate() {
                let tok = match s.role.base().cooc_class() {
                    CoocPosClass::Exclude => None,
                    CoocPosClass::Class(cls) => {
                        if !s.candidate_roles.is_empty() && cls != crate::ppmi::CLASS_NUMERAL {
                            s.candidates
                                .first()
                                .map(|c| s.ppmi_key_for(&c.0))
                                .filter(|key| is_japanese_surface(key))
                                .map(str::to_string)
                                .or_else(|| Some(cls.to_string()))
                        } else {
                            Some(cls.to_string())
                        }
                    }
                    CoocPosClass::Surface => s
                        .candidates
                        .first()
                        .map(|c| s.ppmi_key_for(&c.0))
                        .filter(|key| is_japanese_surface(key))
                        .map(str::to_string),
                };
                let has_span_surface_cand = !s.candidate_roles.is_empty()
                    && s.candidates.len() >= 2
                    && s.candidates
                        .iter()
                        .take(6)
                        .any(|(sf, _)| s.role_for(sf).base().is_surface_content());
                if tok.is_some() || has_span_surface_cand {
                    content_indices.push(idx);
                }
                context_tokens.push(tok);
            }

            let has_particle_for_bigram = bigram_weight > 0
                && n >= 2
                && res
                    .segments
                    .iter()
                    .any(|s| s.role.base().is_bigram_particle());
            if content_indices.is_empty()
                || (content_indices.len() < 2
                    && left_tail.is_empty()
                    && left_bg_tokens.is_empty()
                    && !has_particle_for_bigram)
            {
                apply_verb_style_by_context(&mut res.segments);
                path_scores.push((res.total_cost, path_idx));
                continue;
            }

            // 用言セグメントごとの直前格スロット (`arg:particle`) を最大 3 件事前抽出
            let mut case_slots: Vec<Vec<(String, bool)>> = vec![Vec::new(); n];
            for &seg_idx in &content_indices {
                let s = &res.segments[seg_idx];
                let has_span_pred = s.role.can_pred()
                    || s.candidates
                        .iter()
                        .take(6)
                        .any(|(sf, _)| s.role_for(sf).can_pred());
                if has_span_pred {
                    case_slots[seg_idx] = find_preceding_case_slots(
                        &res.segments,
                        &context_tokens,
                        left_tail,
                        left_trailing_case_ref,
                        seg_idx,
                    )
                    .into_iter()
                    .map(|(arg, particle)| (format_case_key(arg, particle), is_class_token(arg)))
                    .collect();
                }
            }

            // 隣接単語バイグラム用トークンを事前抽出（(token, is_surface)）
            let mut init_bg_tokens: Vec<Option<(String, bool)>> =
                if (bigram_weight > 0 || trigram_weight > 0) && (n >= 2 || !left_bg_tokens.is_empty()) {
                res.segments
                    .iter()
                    .map(|s| match s.role.base().cooc_class() {
                        CoocPosClass::Surface => s
                            .candidates
                            .first()
                            .map(|c| s.ppmi_key_for(&c.0))
                            .filter(|k| is_japanese_surface(k))
                            .map(|k| (k.to_string(), true)),
                        CoocPosClass::Class(cls) => {
                            if !s.candidate_roles.is_empty() && cls != crate::ppmi::CLASS_NUMERAL {
                                s.candidates
                                    .first()
                                    .map(|c| s.ppmi_key_for(&c.0))
                                    .filter(|k| is_japanese_surface(k))
                                    .map(|k| (k.to_string(), true))
                                    .or_else(|| Some((cls.to_string(), false)))
                            } else {
                                Some((cls.to_string(), false))
                            }
                        }
                        CoocPosClass::Exclude => {
                            if s.role.base().is_bigram_particle() {
                                Some((s.top_surface().to_string(), false))
                            } else {
                                None
                            }
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };

            // 1. パス内の各セグメント候補を文脈 PPMI ＋ 格フレーム PPMI ＋ 隣接バイグラムで並べ替え
            if surface_beam_width >= 2 {
                // 前方ビーム探索によるパス内表記列の同時最適化
                #[derive(Clone)]
                struct BeamState {
                    score: i64,
                    choices: Vec<usize>,
                    recent_content: Vec<(String, Option<&'static str>)>,
                    prev2_bg: Option<(String, Option<&'static str>, bool)>,
                    prev_bg: Option<(String, Option<&'static str>, bool)>,
                    prev_role: Option<u8>,
                }

                let init_recent: Vec<(String, Option<&'static str>)> = left_tail
                    .iter()
                    .rev()
                    .take(context_window)
                    .rev()
                    .map(|t| (t.clone(), None))
                    .collect();

                // 各セグメントが用言のとき、直前の格助詞と項セグメント位置を最大 3 件事前特定
                #[derive(Clone)]
                enum BeamCaseSource {
                    Segment(usize, String),
                    LeftLast(String),
                    Fixed(String),
                }
                let mut pred_case_sources: Vec<Vec<BeamCaseSource>> = vec![Vec::new(); n];
                for seg_idx in 0..n {
                    let s_cur = &res.segments[seg_idx];
                    let has_span_pred = s_cur.role.can_pred()
                        || s_cur
                            .candidates
                            .iter()
                            .take(6)
                            .any(|(sf, _)| s_cur.role_for(sf).can_pred());
                    if !has_span_pred {
                        continue;
                    }
                    let mut j = seg_idx;
                    let mut reached_start = true;
                    while j > 0 && pred_case_sources[seg_idx].len() < 3 {
                        j -= 1;
                        let s = &res.segments[j];
                        let sb = s.role.base();
                        if sb.is_clause_boundary() || sb.is_strict_predicate() {
                            reached_start = false;
                            break;
                        }
                        if s.role.is_case_particle(s.top_surface()) {
                            let particle = s.top_surface().to_string();
                            if j > 0 && context_tokens[j - 1].is_some() {
                                pred_case_sources[seg_idx]
                                    .push(BeamCaseSource::Segment(j - 1, particle));
                            } else if j == 0 && !left_tail.is_empty() {
                                pred_case_sources[seg_idx].push(BeamCaseSource::LeftLast(particle));
                            }
                        }
                    }
                    if reached_start
                        && pred_case_sources[seg_idx].len() < 3
                        && let Some((arg, particle)) = left_trailing_case_ref
                    {
                        pred_case_sources[seg_idx]
                            .push(BeamCaseSource::Fixed(format_case_key(arg, particle)));
                    }
                }

                let init_prev_role: Option<u8> = left_bg_1.as_ref().and_then(|(t, is_surf)| {
                    if is_case_particle_surface(t) {
                        Some(BaseRole::CaseParticle as u8)
                    } else if matches!(t.as_str(), "は" | "も") {
                        Some(BaseRole::TopicParticle as u8)
                    } else if t == crate::ppmi::CLASS_NUMERAL {
                        Some(BaseRole::Numeral as u8)
                    } else if *is_surf {
                        Some(BaseRole::Noun as u8)
                    } else {
                        None
                    }
                });
                let mut beam: Vec<BeamState> = vec![BeamState {
                    score: 0,
                    choices: Vec::with_capacity(n),
                    recent_content: init_recent,
                    prev2_bg: left_bg_2.as_ref().map(|(t, s)| (t.clone(), None, *s)),
                    prev_bg: left_bg_1.as_ref().map(|(t, s)| (t.clone(), None, *s)),
                    prev_role: init_prev_role,
                }];

                for seg_idx in 0..n {
                    let seg = &res.segments[seg_idx];
                    let pos_class = seg.role.base().cooc_class();
                    let has_per_cand_roles = !seg.candidate_roles.is_empty();
                    let is_learned = seg
                        .candidates
                        .first()
                        .is_some_and(|c| c.1 > MAX_DICT_PRIORITY);
                    let branch_limit = if !is_learned
                        && seg.candidates.len() >= 2
                        && (has_per_cand_roles || matches!(pos_class, CoocPosClass::Surface))
                    {
                        let cap = if has_per_cand_roles {
                            MAX_SPAN_RERANK_CANDIDATES
                        } else {
                            MAX_RERANK_CANDIDATES
                        };
                        let raw_limit = seg.candidates.len().min(cap);
                        if has_per_cand_roles && priority_gap_weight > 0 {
                            let top_prio = seg.candidates[0]
                                .1
                                .min(MAX_DICT_PRIORITY);
                            let mut eff = 1usize;
                            while eff < raw_limit {
                                let p = seg.candidates[eff]
                                    .1
                                    .min(MAX_DICT_PRIORITY);
                                if top_prio.saturating_sub(p) > MAX_SPAN_PRIORITY_GAP {
                                    break;
                                }
                                eff += 1;
                            }
                            eff
                        } else {
                            raw_limit
                        }
                    } else {
                        1.min(seg.candidates.len())
                    };

                    let mut next_beam: Vec<BeamState> =
                        Vec::with_capacity(beam.len() * branch_limit.max(1));

                    for state in &beam {
                        if branch_limit == 0 {
                            let mut ns = state.clone();
                            ns.choices.push(0);
                            ns.prev2_bg = ns.prev_bg.take();
                            ns.prev_role = None;
                            next_beam.push(ns);
                            continue;
                        }

                        // このビーム状態における格スロットキー（最大 3 件）を解決
                        let case_keys: Vec<String> = pred_case_sources[seg_idx]
                            .iter()
                            .filter_map(|src| match src {
                                BeamCaseSource::Segment(arg_idx, particle) => {
                                    let arg_seg = &res.segments[*arg_idx];
                                    let ch = state.choices[*arg_idx];
                                    let arg_tok = arg_seg.candidates.get(ch).and_then(|c| {
                                        let base = arg_seg.role_for(&c.0).base();
                                        if base == BaseRole::Numeral {
                                            Some(crate::ppmi::CLASS_NUMERAL.to_string())
                                        } else if base.is_surface_content() || base.is_proper_noun() {
                                            let k = arg_seg.ppmi_key_for(&c.0);
                                            is_japanese_surface(k)
                                                .then(|| k.to_string())
                                                .or_else(|| base.class_token().map(str::to_string))
                                        } else {
                                            None
                                        }
                                    });
                                    arg_tok.map(|a| format_case_key(&a, particle))
                                }
                                BeamCaseSource::LeftLast(particle) => {
                                    left_tail.last().map(|a| format_case_key(a, particle))
                                }
                                BeamCaseSource::Fixed(key) => Some(key.clone()),
                            })
                            .collect();

                        for cand_idx in 0..branch_limit {
                            let cand = &seg.candidates[cand_idx];
                            let mut delta: i64 = 0;

                            // 1) 事前確率（priority）
                            if branch_limit >= 2 {
                                if priority_gap_weight > 0 {
                                    delta += (cand.1.min(MAX_DICT_PRIORITY) as i64)
                                        * priority_gap_weight;
                                } else {
                                    delta -= (cand_idx as i64) * rank_penalty;
                                }
                            }

                            let skip_rare = min_rerank_priority > 0
                                && cand_idx > 0
                                && cand.1 < min_rerank_priority;

                            // 2) 候補の RoleFlag に基づくトークン決定
                            let rf = seg.role_for(&cand.0);
                            let cur_role_idx = rf.base() as usize;
                            if role_trans_weight > 0
                                && let Some(pr) = state.prev_role
                            {
                                delta += (role_trans_pmi.get(pr as usize, cur_role_idx) as i64)
                                    * role_trans_weight
                                    / 100;
                            }
                            if rf.prefer_kana() && !is_japanese_surface(seg.ppmi_key_for(&cand.0)) {
                                delta += KANA_PREFER_PROTECT_BONUS;
                            }
                            let (cur_content_tok, cur_content_cls, allow_case_pred, cur_bg): (
                                Option<String>,
                                Option<&'static str>,
                                bool,
                                Option<(String, Option<&'static str>, bool)>,
                            ) = {
                                let base = rf.base();
                                let k = seg.ppmi_key_for(&cand.0);
                                let k_jp = is_japanese_surface(k);
                                let cls_opt = base.class_token();
                                let is_proper = base.is_proper_noun();
                                let content_tok = if base == BaseRole::Numeral {
                                    Some(crate::ppmi::CLASS_NUMERAL.to_string())
                                } else if (base.is_surface_content() || is_proper) && k_jp {
                                    Some(k.to_string())
                                } else if is_proper {
                                    cls_opt.map(str::to_string)
                                } else {
                                    None
                                };
                                let content_cls = if is_proper && k_jp { cls_opt } else { None };
                                let bg_tok = if (bigram_weight > 0 || trigram_weight > 0)
                                    && (n >= 2 || !left_bg_tokens.is_empty())
                                {
                                    if base == BaseRole::Numeral {
                                        Some((crate::ppmi::CLASS_NUMERAL.to_string(), None, false))
                                    } else if (base.is_surface_content() || is_proper) && k_jp {
                                        Some((k.to_string(), content_cls, true))
                                    } else if is_proper {
                                        cls_opt.map(|c| (c.to_string(), None, false))
                                    } else if base.is_bigram_particle() {
                                        Some((cand.0.clone(), None, false))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                (content_tok, content_cls, rf.can_pred(), bg_tok)
                            };

                            if !skip_rare {
                                // 3) ウィンドウ共起・格フレーム共起（表層優先＋固有名詞クラスフォールバック）
                                if let Some(ref cur_tok) = cur_content_tok {
                                    let cur_is_class_only = is_class_token(cur_tok);
                                    for (prev_tok, prev_cls) in &state.recent_content {
                                        if prev_tok == cur_tok {
                                            continue;
                                        }
                                        if cur_is_class_only && is_class_token(prev_tok) {
                                            continue;
                                        }
                                        let sc = lookup_cached(cur_tok.as_str(), prev_tok.as_str())
                                            .or_else(|| {
                                                cur_content_cls.and_then(|cc| {
                                                    lookup_cached(cc, prev_tok.as_str())
                                                })
                                            })
                                            .or_else(|| {
                                                prev_cls.and_then(|pc| {
                                                    lookup_cached(cur_tok.as_str(), pc)
                                                })
                                            });
                                        if let Some(sc) = sc {
                                            delta += sc;
                                        }
                                    }
                                    if !cur_is_class_only {
                                        if left_surface_set.contains(cur_tok.as_str()) {
                                            delta += LEFT_REPEAT_BONUS;
                                        }
                                        // 長距離トピック共起: recent_content に含まれない左文脈語との共起を加算
                                        if left_topic_weight > 0 && !left_topic_words.is_empty() {
                                            let mut topic_sum: i64 = 0;
                                            let mut topic_hits: usize = 0;
                                            for &t_word in &left_topic_words {
                                                if t_word == cur_tok.as_str()
                                                    || state
                                                        .recent_content
                                                        .iter()
                                                        .any(|(rt, _)| rt == t_word)
                                                {
                                                    continue;
                                                }
                                                let sc = lookup_cached(cur_tok.as_str(), t_word)
                                                    .or_else(|| {
                                                        cur_content_cls
                                                            .and_then(|cc| lookup_cached(cc, t_word))
                                                    });
                                                if let Some(sc) = sc {
                                                    topic_sum += sc;
                                                    topic_hits += 1;
                                                    if topic_hits >= 3 {
                                                        break;
                                                    }
                                                }
                                            }
                                            if topic_sum > 0 {
                                                delta += topic_sum * left_topic_weight / 100;
                                            }
                                        }
                                        if allow_case_pred {
                                            for ck in &case_keys {
                                                if let Some(cs) =
                                                    lookup_cached(ck.as_str(), cur_tok.as_str())
                                                {
                                                    delta += cs * case_frame_weight;
                                                }
                                            }
                                        }
                                    }
                                }

                                // 4) 有向隣接バイグラム・トライグラム（表層優先＋固有名詞クラスフォールバック）
                                if bigram_weight > 0
                                    && let (
                                        Some((p_tok, p_cls, p_surf)),
                                        Some((c_tok, c_cls, c_surf)),
                                    ) = (&state.prev_bg, &cur_bg)
                                    && (*p_surf || *c_surf)
                                {
                                    let bg_key = format_bigram_key(p_tok);
                                    let bs = lookup_cached(bg_key.as_str(), c_tok.as_str())
                                        .or_else(|| {
                                            c_cls.and_then(|cc| lookup_cached(bg_key.as_str(), cc))
                                        })
                                        .or_else(|| {
                                            p_cls.and_then(|pc| {
                                                let fbg = format_bigram_key(pc);
                                                lookup_cached(fbg.as_str(), c_tok.as_str())
                                            })
                                        });
                                    if let Some(bs) = bs {
                                        delta += bs * bigram_weight;
                                    }
                                }
                                if trigram_weight > 0
                                    && let (
                                        Some((p2_tok, _, p2_surf)),
                                        Some((p1_tok, _, _)),
                                        Some((c_tok, c_cls, c_surf)),
                                    ) = (&state.prev2_bg, &state.prev_bg, &cur_bg)
                                    && (*p2_surf || is_class_token(p2_tok))
                                    && (*c_surf || is_class_token(c_tok))
                                {
                                    let tg_key = format_trigram_key(p2_tok, p1_tok);
                                    let ts = lookup_cached(tg_key.as_str(), c_tok.as_str())
                                        .or_else(|| {
                                            c_cls.and_then(|cc| lookup_cached(tg_key.as_str(), cc))
                                        });
                                    if let Some(ts) = ts {
                                        delta += ts * trigram_weight;
                                    }
                                }
                            }

                            let mut next_recent = state.recent_content.clone();
                            if let Some(tok) = cur_content_tok {
                                if next_recent.len() >= context_window && context_window > 0 {
                                    next_recent.remove(0);
                                }
                                if context_window > 0 {
                                    next_recent.push((tok, cur_content_cls));
                                }
                            }
                            let mut next_choices = Vec::with_capacity(state.choices.len() + 1);
                            next_choices.extend_from_slice(&state.choices);
                            next_choices.push(cand_idx);

                            next_beam.push(BeamState {
                                score: state.score + delta,
                                choices: next_choices,
                                recent_content: next_recent,
                                prev2_bg: state.prev_bg.clone(),
                                prev_bg: cur_bg,
                                prev_role: Some(cur_role_idx as u8),
                            });
                        }
                    }

                    next_beam.sort_by(|a, b| {
                        b.score
                            .cmp(&a.score)
                            .then_with(|| a.choices.cmp(&b.choices))
                    });
                    next_beam.truncate(surface_beam_width);
                    beam = next_beam;
                }

                if let Some(best) = beam.first() {
                    for (seg_idx, &chosen_idx) in best.choices.iter().enumerate() {
                        if chosen_idx > 0 && chosen_idx < res.segments[seg_idx].candidates.len() {
                            let chosen = res.segments[seg_idx].candidates.remove(chosen_idx);
                            res.segments[seg_idx].candidates.insert(0, chosen);
                        }
                    }
                    // Step 2 の格フレーム計算用に context_tokens / case_slots を最新表記で更新
                    for &seg_idx in &content_indices {
                        let s = &res.segments[seg_idx];
                        context_tokens[seg_idx] = match s.role.base().cooc_class() {
                            CoocPosClass::Exclude => None,
                            CoocPosClass::Class(cls) => Some(cls.to_string()),
                            CoocPosClass::Surface => s
                                .candidates
                                .first()
                                .map(|c| s.ppmi_key_for(&c.0))
                                .filter(|key| is_japanese_surface(key))
                                .map(str::to_string),
                        };
                    }
                    for &seg_idx in &content_indices {
                        case_slots[seg_idx] = if res.segments[seg_idx].role.can_pred() {
                            find_preceding_case_slots(
                                &res.segments,
                                &context_tokens,
                                left_tail,
                                left_trailing_case_ref,
                                seg_idx,
                            )
                            .into_iter()
                            .map(|(arg, particle)| {
                                (format_case_key(arg, particle), is_class_token(arg))
                            })
                            .collect()
                        } else {
                            Vec::new()
                        };
                    }
                }
            } else {
            for pass in 0..2 {
                if pass == 1 {
                    for &seg_idx in &content_indices {
                        let s = &res.segments[seg_idx];
                        context_tokens[seg_idx] = match s.role.base().cooc_class() {
                            CoocPosClass::Exclude => None,
                            CoocPosClass::Class(cls) => Some(cls.to_string()),
                            CoocPosClass::Surface => s
                                .candidates
                                .first()
                                .map(|c| s.ppmi_key_for(&c.0))
                                .filter(|key| is_japanese_surface(key))
                                .map(str::to_string),
                        };
                    }
                    for &seg_idx in &content_indices {
                        case_slots[seg_idx] = if res.segments[seg_idx].role.can_pred() {
                            find_preceding_case_slots(
                                &res.segments,
                                &context_tokens,
                                left_tail,
                                left_trailing_case_ref,
                                seg_idx,
                            )
                            .into_iter()
                            .map(|(arg, particle)| {
                                (format_case_key(arg, particle), is_class_token(arg))
                            })
                            .collect()
                        } else {
                            Vec::new()
                        };
                    }
                    if (bigram_weight > 0 || trigram_weight > 0)
                        && (n >= 2 || !left_bg_tokens.is_empty())
                    {
                        for (idx, s) in res.segments.iter().enumerate() {
                            init_bg_tokens[idx] = match s.role.base().cooc_class() {
                                CoocPosClass::Surface => s
                                    .candidates
                                    .first()
                                    .map(|c| s.ppmi_key_for(&c.0))
                                    .filter(|k| is_japanese_surface(k))
                                    .map(|k| (k.to_string(), true)),
                                CoocPosClass::Class(cls) => Some((cls.to_string(), false)),
                                CoocPosClass::Exclude => {
                                    if s.role.base().is_bigram_particle() {
                                        Some((s.top_surface().to_string(), false))
                                    } else {
                                        None
                                    }
                                }
                            };
                        }
                    }
                }
                let mut any_top_changed = false;
                for (pos_in_content, &seg_idx) in content_indices.iter().enumerate() {
                let seg = &mut res.segments[seg_idx];
                let has_per_cand_roles = !seg.candidate_roles.is_empty();
                if seg.candidates.len() < 2
                    || (!has_per_cand_roles
                        && seg.role.base().cooc_class() != CoocPosClass::Surface)
                {
                    continue;
                }

                let start = pos_in_content.saturating_sub(context_window);
                let end = (pos_in_content + context_window + 1).min(content_indices.len());
                let mut local_ctx: Vec<&str> = Vec::with_capacity(end - start + left_tail.len());
                if pos_in_content < context_window && !left_tail.is_empty() {
                    let take_left = (context_window - pos_in_content).min(left_tail.len());
                    for tok in &left_tail[left_tail.len() - take_left..] {
                        if !tok.is_empty() {
                            local_ctx.push(tok.as_str());
                        }
                    }
                }
                for &other_seg_idx in &content_indices[start..end] {
                    if other_seg_idx == seg_idx {
                        continue;
                    }
                    if let Some(ref tok) = context_tokens[other_seg_idx] {
                        local_ctx.push(tok.as_str());
                    }
                }
                let seg_case_slots = &case_slots[seg_idx];
                let prev_bg_key: Option<String> = if bigram_weight > 0 {
                    if seg_idx > 0 {
                        init_bg_tokens
                            .get(seg_idx - 1)
                            .and_then(|o| o.as_ref())
                            .map(|(t, _)| format_bigram_key(t))
                    } else {
                        left_bg_1.as_ref().map(|(t, _)| format_bigram_key(t))
                    }
                } else {
                    None
                };
                let next_bg_tok: Option<&str> = if bigram_weight > 0 && seg_idx + 1 < n {
                    init_bg_tokens
                        .get(seg_idx + 1)
                        .and_then(|o| o.as_ref())
                        .map(|(t, _)| t.as_str())
                } else {
                    None
                };
                let prev_tg_key: Option<String> = if trigram_weight > 0 {
                    let (p2_opt, p1_opt) = match seg_idx {
                        0 => (left_bg_2.as_ref(), left_bg_1.as_ref()),
                        1 => (
                            left_bg_1.as_ref(),
                            init_bg_tokens.first().and_then(|o| o.as_ref()),
                        ),
                        _ => (
                            init_bg_tokens.get(seg_idx - 2).and_then(|o| o.as_ref()),
                            init_bg_tokens.get(seg_idx - 1).and_then(|o| o.as_ref()),
                        ),
                    };
                    match (p2_opt, p1_opt) {
                        (Some((p2, p2_surf)), Some((p1, _)))
                            if *p2_surf || is_class_token(p2) =>
                        {
                            Some(format_trigram_key(p2, p1))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let next_tg_pair: Option<(&str, &str)> = if trigram_weight > 0 && seg_idx + 2 < n {
                    match (
                        init_bg_tokens.get(seg_idx + 1).and_then(|o| o.as_ref()),
                        init_bg_tokens.get(seg_idx + 2).and_then(|o| o.as_ref()),
                    ) {
                        (Some((n1, _)), Some((n2, n2_surf)))
                            if *n2_surf || is_class_token(n2) =>
                        {
                            Some((n1.as_str(), n2.as_str()))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if local_ctx.is_empty()
                    && seg_case_slots.is_empty()
                    && prev_bg_key.is_none()
                    && next_bg_tok.is_none()
                    && prev_tg_key.is_none()
                    && next_tg_pair.is_none()
                    && left_surface_set.is_empty()
                {
                    continue;
                }

                let cap = if has_per_cand_roles {
                    MAX_SPAN_RERANK_CANDIDATES
                } else {
                    MAX_RERANK_CANDIDATES
                };
                let raw_limit = seg.candidates.len().min(cap);
                let limit = if has_per_cand_roles && priority_gap_weight > 0 && raw_limit > 1 {
                    let top_prio = seg.candidates[0]
                        .1
                        .min(MAX_DICT_PRIORITY);
                    let mut eff = 1usize;
                    while eff < raw_limit {
                        let p = seg.candidates[eff]
                            .1
                            .min(MAX_DICT_PRIORITY);
                        if top_prio.saturating_sub(p) > MAX_SPAN_PRIORITY_GAP {
                            break;
                        }
                        eff += 1;
                    }
                    eff
                } else {
                    raw_limit
                };
                let mut scored: Vec<(i64, usize)> = Vec::with_capacity(limit);
                let mut any_nonzero_ppmi = false;
                for (orig_idx, cand) in seg.candidates.iter().take(limit).enumerate() {
                    let mut total_ppmi: i64 = 0;
                    let key = seg.ppmi_key_for(&cand.0);
                    let skip_rare =
                        min_rerank_priority > 0 && orig_idx > 0 && cand.1 < min_rerank_priority;
                    let cand_role = if has_per_cand_roles {
                        seg.candidate_roles
                            .get(&cand.0)
                            .copied()
                            .map(crate::span_dict::RoleFlag::from_u8)
                    } else {
                        None
                    };
                    let is_proper_role = matches!(
                        cand_role.map(|r| r.base()),
                        Some(
                            crate::span_dict::BaseRole::Place
                                | crate::span_dict::BaseRole::Country
                                | crate::span_dict::BaseRole::Person
                                | crate::span_dict::BaseRole::Proper
                        )
                    );
                    let allow_window_ppmi = match cand_role {
                        Some(rf) => rf.base().is_surface_content() || is_proper_role,
                        None => true,
                    };
                    let allow_case_frame = match cand_role {
                        Some(rf) => rf.can_pred(),
                        None => true,
                    };
                    let class_key: Option<&str> = match cand_role.map(|r| r.base()) {
                        Some(crate::span_dict::BaseRole::Place) => Some(crate::ppmi::CLASS_PLACE),
                        Some(crate::span_dict::BaseRole::Country) => Some(crate::ppmi::CLASS_COUNTRY),
                        Some(crate::span_dict::BaseRole::Person) => Some(crate::ppmi::CLASS_PERSON),
                        Some(crate::span_dict::BaseRole::Proper) => Some(crate::ppmi::CLASS_PROPER),
                        Some(crate::span_dict::BaseRole::Numeral) => Some(crate::ppmi::CLASS_NUMERAL),
                        _ => None,
                    };
                    // 固有名詞は表層優先＋未ヒット時クラス代表フォールバック、数詞は常に <数詞>
                    let bg_primary_key = if is_proper_role {
                        key
                    } else {
                        class_key.unwrap_or(key)
                    };
                    let bg_fallback_key: Option<&str> = if is_proper_role { class_key } else { None };

                    if let Some(rf) = cand_role
                        && rf.prefer_kana()
                        && !is_japanese_surface(key)
                    {
                        total_ppmi += KANA_PREFER_PROTECT_BONUS;
                    }

                    if !skip_rare && is_japanese_surface(key) {
                        if allow_window_ppmi {
                            if left_surface_set.contains(key) {
                                total_ppmi += LEFT_REPEAT_BONUS;
                            }
                            for &ctx in &local_ctx {
                                if key == ctx {
                                    continue;
                                }
                                if let Some(score) = lookup_cached(key, ctx).or_else(|| {
                                    bg_fallback_key.and_then(|fc| lookup_cached(fc, ctx))
                                }) {
                                    total_ppmi += score;
                                }
                            }
                        }
                        if allow_case_frame {
                            for (case_key, _) in seg_case_slots {
                                if let Some(c_score) = lookup_cached(case_key.as_str(), key) {
                                    total_ppmi += c_score * case_frame_weight;
                                }
                            }
                        }
                        if let Some(ref pbg) = prev_bg_key
                            && let Some(b_score) = lookup_cached(pbg.as_str(), bg_primary_key)
                                .or_else(|| {
                                    bg_fallback_key.and_then(|fc| lookup_cached(pbg.as_str(), fc))
                                })
                        {
                            total_ppmi += b_score * bigram_weight;
                        }
                        if let Some(ntok) = next_bg_tok {
                            let cur_bg = format_bigram_key(bg_primary_key);
                            if let Some(b_score) = lookup_cached(cur_bg.as_str(), ntok).or_else(
                                || {
                                    bg_fallback_key.and_then(|fc| {
                                        let fbg = format_bigram_key(fc);
                                        lookup_cached(fbg.as_str(), ntok)
                                    })
                                },
                            ) {
                                total_ppmi += b_score * bigram_weight;
                            }
                        }
                        if let Some(ref ptg) = prev_tg_key
                            && let Some(t_score) = lookup_cached(ptg.as_str(), bg_primary_key)
                                .or_else(|| {
                                    bg_fallback_key.and_then(|fc| lookup_cached(ptg.as_str(), fc))
                                })
                        {
                            total_ppmi += t_score * trigram_weight;
                        }
                        if let Some((n1, n2)) = next_tg_pair {
                            let cur_tg = format_trigram_key(bg_primary_key, n1);
                            if let Some(t_score) = lookup_cached(cur_tg.as_str(), n2).or_else(|| {
                                bg_fallback_key.and_then(|fc| {
                                    let ftg = format_trigram_key(fc, n1);
                                    lookup_cached(ftg.as_str(), n2)
                                })
                            }) {
                                total_ppmi += t_score * trigram_weight;
                            }
                        }
                    }
                    if total_ppmi > 0 {
                        any_nonzero_ppmi = true;
                    }
                    let combined = if priority_gap_weight > 0 {
                        let prio = cand.1.min(MAX_DICT_PRIORITY) as i64;
                        total_ppmi + prio * priority_gap_weight
                    } else {
                        total_ppmi - (orig_idx as i64) * rank_penalty
                    };
                    scored.push((combined, orig_idx));
                }

                if !any_nonzero_ppmi {
                    continue;
                }

                scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                if scored.first().is_some_and(|&(_, idx)| idx != 0) {
                    any_top_changed = true;
                }
                let mut reordered: Vec<(String, u64)> = Vec::with_capacity(seg.candidates.len());
                for (_, idx) in scored {
                    reordered.push(seg.candidates[idx].clone());
                }
                for cand in seg.candidates.iter().skip(limit) {
                    reordered.push(cand.clone());
                }
                seg.candidates = reordered;
                }
                if !any_top_changed {
                    break;
                }
            }
            }

            // 1.5. 文脈依存の本動詞漢字化・補助動詞ひらがな化（「映画を見る」「食べてみる」「書いておいて」等）
            apply_verb_style_by_context(&mut res.segments);

            // 2. パス間リランキング用スコア算出（副作用防止のため Surface 同士のみ対象。
            //    1文字漢字接尾辞による「ご近所さん→ご近所山」「店員さん→店員山」「投資し→投資紙」等の
            //    不当な別品詞パス逆転を防ぐため、接尾辞は Step 1 の同音選択のみで使用し Step 2 からは除外する）
            let mut final_surfaces: Vec<Option<String>> = Vec::with_capacity(content_indices.len());
            for &seg_idx in &content_indices {
                let s = &res.segments[seg_idx];
                let tok = s.candidates.first().and_then(|c| {
                    let base = s.role_for(&c.0).base();
                    match base {
                        BaseRole::Suffix
                        | BaseRole::Counter
                        | BaseRole::Numeral
                        | BaseRole::OtherParticle
                        | BaseRole::CaseParticle
                        | BaseRole::TopicParticle
                        | BaseRole::ConjParticle
                        | BaseRole::Aux
                        | BaseRole::AuxVerb
                        | BaseRole::Interjection
                        | BaseRole::Symbol => None,
                        _ => {
                            let key = s.ppmi_key_for(&c.0);
                            is_japanese_surface(key).then(|| key.to_string())
                        }
                    }
                });
                final_surfaces.push(tok);
            }

            // 複合名詞キー（隣接する連続名詞セグメントの結合: 例「中継」+「先」->「中継先」）の抽出
            let mut compound_surfaces: Vec<String> = Vec::new();
            if content_indices.len() >= 2 {
                for window in content_indices.windows(2) {
                    let idx1 = window[0];
                    let idx2 = window[1];
                    if idx2 == idx1 + 1 {
                        let s1 = &res.segments[idx1];
                        let s2 = &res.segments[idx2];
                        let r1 = s1.role.base();
                        let r2 = s2.role.base();
                        if (r1.is_common_noun() || r1.is_proper_noun()) && (r2.is_common_noun() || r2.is_proper_noun())
                            && let (Some(c1), Some(c2)) = (s1.candidates.first(), s2.candidates.first())
                        {
                            let comp = format!("{}{}", c1.0, c2.0);
                            if is_japanese_surface(&comp) {
                                compound_surfaces.push(comp);
                            }
                        }
                    }
                }
            }

            let mut path_ppmi_sum: i64 = 0;
            // 複合名詞キーからの PPMI 共起加算（例:「中継先」x「天候」）
            for comp_key in &compound_surfaces {
                for opt_t in &final_surfaces {
                    if let Some(t_cur) = opt_t {
                        if t_cur != comp_key {
                            if let Some(score) = lookup_cached(comp_key.as_str(), t_cur.as_str()) {
                                path_ppmi_sum += score;
                            }
                        }
                    }
                }
            }
            // 格フレーム共起（Surface 主語/目的語 × 用言のみ）
            for (pos_in_content, &seg_idx) in content_indices.iter().enumerate() {
                if let Some(ref pred) = final_surfaces[pos_in_content] {
                    for (case_key, is_cls) in &case_slots[seg_idx] {
                        if !*is_cls
                            && let Some(c_score) = lookup_cached(case_key.as_str(), pred.as_str())
                        {
                            path_ppmi_sum += c_score * case_frame_weight;
                        }
                    }
                }
            }
            // 左文脈の既出語キャッシュブースト（Surface 同士のみ）
            if !left_surface_set.is_empty() {
                for opt_t in &final_surfaces {
                    if let Some(t_cur) = opt_t
                        && left_surface_set.contains(t_cur.as_str())
                    {
                        path_ppmi_sum += LEFT_REPEAT_BONUS;
                    }
                }
            }
            // 左文脈とのペア（Surface 同士のみ）
            if !left_tail.is_empty() {
                let l_len = left_tail.len();
                for (i, opt_t) in final_surfaces.iter().enumerate().take(context_window) {
                    let Some(t_cur) = opt_t else {
                        continue;
                    };
                    let take_left = (context_window - i).min(l_len);
                    for l_tok in &left_tail[l_len - take_left..] {
                        if l_tok.is_empty() || is_class_token(l_tok) || l_tok == t_cur {
                            continue;
                        }
                        if let Some(score) = lookup_cached(l_tok.as_str(), t_cur.as_str()) {
                            path_ppmi_sum += score;
                        }
                    }
                }
            }
            let search_window = context_window.max(8);
            for i in 0..final_surfaces.len() {
                let Some(ref t1) = final_surfaces[i] else {
                    continue;
                };
                let end = (i + search_window + 1).min(final_surfaces.len());
                for j in (i + 1)..end {
                    let Some(ref t2) = final_surfaces[j] else {
                        continue;
                    };
                    if t1 == t2 {
                        continue;
                    }
                    if let Some(score) = lookup_cached(t1.as_str(), t2.as_str()) {
                        path_ppmi_sum += score;
                    }
                }
            }

            // 有向・隣接単語バイグラム・トライグラム（左文脈末尾 2 トークンからの接続を含む）
            if (bigram_weight > 0 || trigram_weight > 0) && (n >= 2 || !left_bg_tokens.is_empty()) {
                let bg_tokens: Vec<Option<(String, bool)>> = res
                    .segments
                    .iter()
                    .map(|s| {
                        s.candidates.first().and_then(|c| {
                            let base = s.role_for(&c.0).base();
                            if base == BaseRole::Numeral {
                                Some((crate::ppmi::CLASS_NUMERAL.to_string(), false))
                            } else if base.is_bigram_particle() {
                                Some((c.0.clone(), false))
                            } else if base.is_surface_content() || base.is_proper_noun() {
                                let k = s.ppmi_key_for(&c.0);
                                is_japanese_surface(k)
                                    .then(|| (k.to_string(), true))
                                    .or_else(|| base.class_token().map(|cls| (cls.to_string(), false)))
                            } else {
                                None
                            }
                        })
                    })
                    .collect();

                // 左文脈との境界接続: left_1 -> seg[0] (2-gram), left_2:left_1 -> seg[0] (3-gram), left_1:seg[0] -> seg[1] (3-gram)
                if bigram_weight > 0
                    && let (Some((p_tok, p_surf)), Some((c_tok, c_surf))) =
                        (&left_bg_1, bg_tokens.first().and_then(|o| o.as_ref()))
                    && (*p_surf || *c_surf)
                {
                    let bg_key = format_bigram_key(p_tok);
                    if let Some(b_score) = lookup_cached(bg_key.as_str(), c_tok.as_str()) {
                        path_ppmi_sum += b_score * bigram_weight;
                    }
                }
                if trigram_weight > 0
                    && let (
                        Some((p2_tok, p2_surf)),
                        Some((p1_tok, _)),
                        Some((c_tok, c_surf)),
                    ) = (
                        &left_bg_2,
                        &left_bg_1,
                        bg_tokens.first().and_then(|o| o.as_ref()),
                    )
                    && (*p2_surf || is_class_token(p2_tok))
                    && (*c_surf || is_class_token(c_tok))
                {
                    let tg_key = format_trigram_key(p2_tok, p1_tok);
                    if let Some(t_score) = lookup_cached(tg_key.as_str(), c_tok.as_str()) {
                        path_ppmi_sum += t_score * trigram_weight;
                    }
                }
                if trigram_weight > 0
                    && n >= 2
                    && let (
                        Some((p2_tok, p2_surf)),
                        Some((p1_tok, _)),
                        Some((c_tok, c_surf)),
                    ) = (
                        &left_bg_1,
                        bg_tokens.first().and_then(|o| o.as_ref()),
                        bg_tokens.get(1).and_then(|o| o.as_ref()),
                    )
                    && (*p2_surf || is_class_token(p2_tok))
                    && (*c_surf || is_class_token(c_tok))
                {
                    let tg_key = format_trigram_key(p2_tok, p1_tok);
                    if let Some(t_score) = lookup_cached(tg_key.as_str(), c_tok.as_str()) {
                        path_ppmi_sum += t_score * trigram_weight;
                    }
                }
                for i in 0..(n - 1) {
                    if bigram_weight > 0
                        && let (Some((p_tok, p_surf)), Some((c_tok, c_surf))) =
                            (&bg_tokens[i], &bg_tokens[i + 1])
                        && (*p_surf || *c_surf)
                    {
                        let bg_key = format_bigram_key(p_tok);
                        if let Some(b_score) = lookup_cached(bg_key.as_str(), c_tok.as_str()) {
                            path_ppmi_sum += b_score * bigram_weight;
                        }
                    }
                    if trigram_weight > 0
                        && i >= 1
                        && let (
                            Some((p2_tok, p2_surf)),
                            Some((p1_tok, _)),
                            Some((c_tok, c_surf)),
                        ) = (&bg_tokens[i - 1], &bg_tokens[i], &bg_tokens[i + 1])
                        && (*p2_surf || is_class_token(p2_tok))
                        && (*c_surf || is_class_token(c_tok))
                    {
                        let tg_key = format_trigram_key(p2_tok, p1_tok);
                        if let Some(t_score) = lookup_cached(tg_key.as_str(), c_tok.as_str()) {
                            path_ppmi_sum += t_score * trigram_weight;
                        }
                    }
                }
            }

            let path_priority_gap_sum: i64 = if path_priority_weight > 0 {
                res.segments
                    .iter()
                    .filter_map(|s| s.candidates.first())
                    .map(|(_, p)| {
                        (MAX_DICT_PRIORITY as i64
                            - (*p).min(MAX_DICT_PRIORITY) as i64)
                            .max(0)
                    })
                    .sum()
            } else {
                0
            };

            let path_role_trans_sum: i64 = if path_role_trans_weight > 0 && n >= 2 {
                let mut sum = 0i64;
                for i in 0..(n - 1) {
                    let s0 = &res.segments[i];
                    let s1 = &res.segments[i + 1];
                    let r0 = s0
                        .candidates
                        .first()
                        .map(|c| s0.role_for(&c.0).base() as usize)
                        .unwrap_or(s0.role.base() as usize);
                    let r1 = s1
                        .candidates
                        .first()
                        .map(|c| s1.role_for(&c.0).base() as usize)
                        .unwrap_or(s1.role.base() as usize);
                    sum += role_trans_pmi.get(r0, r1) as i64;
                }
                sum
            } else {
                0
            };

            let adjusted_cost = res.total_cost
                - path_ppmi_sum * path_ppmi_weight
                - path_role_trans_sum * path_role_trans_weight / 100
                + path_priority_gap_sum * path_priority_weight;
            path_scores.push((adjusted_cost, path_idx));
        }

        // 3. adjusted_cost 昇順で N-best パスを再ソート
        if results.len() >= 2 {
            path_scores.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let original: Vec<ConversionResult> = results.to_vec();
            for (dst, (_, src_idx)) in results.iter_mut().zip(path_scores.into_iter()) {
                *dst = original[src_idx].clone();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn role_trans_pmi_compute_and_meta_roundtrip() {
        let dir = tempdir().unwrap();
        let tsv_path = dir.path().join("seg.tsv");
        // Adnom(E=14) -> TempN(8) が多発、Noun(5) -> CaseP(1) が多発
        let mut content = String::new();
        for _ in 0..50 {
            content.push_str("そのた\tBES\tEE8\n");
            content.push_str("いぬが\tBES\t551\n");
            content.push_str("きた\tSS\tA4\n");
            content.push_str("みて\tSS\tB3\n");
        }
        std::fs::write(&tsv_path, content).unwrap();

        let table = compute_base_role_trans_pmi_from_seg_tsv(&tsv_path).unwrap();
        assert_eq!(table.num_roles, crate::span_dict::NUM_ACTIVE_ROLES);
        assert!(table.get(14, 8) > table.get(14, 4));
        assert!(table.get(5, 1) > table.get(5, 3));

        let serialized = serialize_role_trans_pmi(&table);
        let parsed = parse_role_trans_pmi(&serialized).unwrap();
        assert_eq!(parsed, table);

        // 27 クラス（'P'=25, 'Q'=26）の動的サイズ集計・パースも検証
        let tsv27_path = dir.path().join("seg27.tsv");
        let mut c27 = String::new();
        for _ in 0..30 {
            c27.push_str("てい\tSS\t3P\n");
            c27.push_str("、あ\tSS\tOQ\n");
        }
        std::fs::write(&tsv27_path, c27).unwrap();
        let table27 = compute_base_role_trans_pmi_from_seg_tsv(&tsv27_path).unwrap();
        assert_eq!(table27.num_roles, 27);
        assert!(table27.get(3, 25) > table27.get(3, 26));
        assert_eq!(
            parse_role_trans_pmi(&serialize_role_trans_pmi(&table27)).unwrap(),
            table27
        );
    }

    #[test]
    fn rerank_with_left_context_connects_bigram_trigram_and_trailing_case() {
        let dir = tempdir().unwrap();
        let ppmi_path = dir.path().join("ppmi.db");
        let db = Connection::open(&ppmi_path).unwrap();
        db.execute_batch(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
             CREATE TABLE vocab (w TEXT PRIMARY KEY, id INTEGER NOT NULL) WITHOUT ROWID;
             CREATE TABLE rerank_scores (id1 INTEGER NOT NULL, id2 INTEGER NOT NULL, score INTEGER NOT NULL, PRIMARY KEY (id1, id2)) WITHOUT ROWID;
             INSERT INTO meta VALUES ('schema_version', '2');
             INSERT INTO meta VALUES ('num_pairs', '3');",
        )
        .unwrap();
        // 1) 3-gram: >>工場:の -> 稼働率
        // 2) 格フレーム: 熱:を -> 測る
        // 3) 2-gram: >昨日 -> 行く
        let mut next_id = 0i64;
        let mut vocab_map: HashMap<String, i64> = HashMap::new();
        let mut intern = |w: &str| -> i64 {
            if let Some(&id) = vocab_map.get(w) {
                return id;
            }
            let id = next_id;
            next_id += 1;
            vocab_map.insert(w.to_string(), id);
            db.execute("INSERT INTO vocab (w, id) VALUES (?1, ?2)", params![w, id])
                .unwrap();
            id
        };
        for (a, b, score) in [
            (">>工場:の", "稼働率", 600i64),
            ("熱:を", "測る", 500i64),
            (">昨日", "行く", 600i64),
        ] {
            let i1 = intern(a);
            let i2 = intern(b);
            let (lo, hi) = if i1 <= i2 { (i1, i2) } else { (i2, i1) };
            db.execute(
                "INSERT INTO rerank_scores (id1, id2, score) VALUES (?1, ?2, ?3)",
                params![lo, hi, score],
            )
            .unwrap();
        }
        drop(db);

        let reranker = PpmiReranker::open(&ppmi_path)
            .unwrap()
            .with_surface_beam_width(0);

        let make_single = |reading: &str, role: crate::span_dict::BaseRole, cands: Vec<(&str, u64)>| {
            vec![ConversionResult {
                total_cost: 1000,
                eos_conn_cost: 0,
                segments: vec![ConversionSegment {
                    reading: reading.to_string(),
                    role: crate::span_dict::RoleFlag::from_base(role),
                    emit_cost: 500,
                    conn_cost: 0,
                    candidates: cands
                        .into_iter()
                        .map(|(s, p)| (s.to_string(), p))
                        .collect(),
                    candidate_base_forms: HashMap::new(),
                    candidate_roles: HashMap::new(),
                    is_unk: false,
                }],
            }]
        };

        // 1) 左文脈 ["工場", "の"] + 新入力 "かどうりつ" -> KN 3-gram で "稼働率" が 1 位に昇格
        let mut r1 = make_single(
            "かどうりつ",
            crate::span_dict::BaseRole::Noun,
            vec![("可動率", 9500), ("稼働率", 9300)],
        );
        reranker
            .rerank_with_left_context(&mut r1, &["工場".to_string(), "の".to_string()])
            .unwrap();
        assert_eq!(r1[0].top_conversion(), "稼働率");

        // 2) 左文脈 ["熱", "を"] + 新入力 "はかる" -> 末尾助詞格フレームで "測る" が 1 位に昇格
        let mut r2 = make_single(
            "はかる",
            crate::span_dict::BaseRole::Verb,
            vec![("図る", 9500), ("測る", 9300)],
        );
        reranker
            .rerank_with_left_context(&mut r2, &["熱".to_string(), "を".to_string()])
            .unwrap();
        assert_eq!(r2[0].top_conversion(), "測る");

        // 3) 左文脈 ["昨日"] + 新入力 "いく" -> KN 2-gram で "行く" が 1 位に昇格
        let mut r3 = make_single(
            "いく",
            crate::span_dict::BaseRole::Verb,
            vec![("幾", 9500), ("行く", 9300)],
        );
        reranker
            .rerank_with_left_context(&mut r3, &["昨日".to_string()])
            .unwrap();
        assert_eq!(r3[0].top_conversion(), "行く");
    }

    #[test]
    fn extract_left_context_tokenizes_without_sudachi_using_rerank_scores_vocab() {
        let dir = tempdir().unwrap();
        let ppmi_path = dir.path().join("ppmi.db");
        let db = Connection::open(&ppmi_path).unwrap();
        db.execute_batch(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
             CREATE TABLE vocab (w TEXT PRIMARY KEY, id INTEGER NOT NULL) WITHOUT ROWID;
             CREATE TABLE rerank_scores (id1 INTEGER NOT NULL, id2 INTEGER NOT NULL, score INTEGER NOT NULL, PRIMARY KEY (id1, id2)) WITHOUT ROWID;
             INSERT INTO meta VALUES ('schema_version', '2');
             INSERT INTO meta VALUES ('num_pairs', '4');",
        )
        .unwrap();
        let mut next_id = 0i64;
        let mut vocab_map: HashMap<String, i64> = HashMap::new();
        let mut intern = |w: &str| -> i64 {
            if let Some(&id) = vocab_map.get(w) {
                return id;
            }
            let id = next_id;
            next_id += 1;
            vocab_map.insert(w.to_string(), id);
            db.execute("INSERT INTO vocab (w, id) VALUES (?1, ?2)", params![w, id])
                .unwrap();
            id
        };
        for (w1, w2, score) in [
            (">工場", "の", 200i64),
            (">昨日", "は", 200i64),
            ("熱", "測る", 300i64),
            ("稼働率", "改善", 400i64),
        ] {
            let i1 = intern(w1);
            let i2 = intern(w2);
            let (lo, hi) = if i1 <= i2 { (i1, i2) } else { (i2, i1) };
            db.execute(
                "INSERT INTO rerank_scores (id1, id2, score) VALUES (?1, ?2, ?3)",
                params![lo, hi, score],
            )
            .unwrap();
        }
        drop(db);

        let reranker = PpmiReranker::open(&ppmi_path).unwrap();

        // 前の文は無視され、最終文から逆方向最長一致＋助詞が抽出される
        let ctx1 = reranker.extract_left_context("前の文です。昨日は工場の", 4);
        assert_eq!(ctx1, vec!["昨日", "は", "工場", "の"]);

        // 末尾助詞「を」と直前の内容語「熱」が抽出される
        let ctx2 = reranker.extract_left_context("すぐに熱を", 4);
        assert_eq!(ctx2, vec!["熱", "を"]);

        // 数字は <数詞> クラスに変換される
        let ctx3 = reranker.extract_left_context("2026年の工場", 4);
        assert_eq!(ctx3, vec!["<数詞>", "の", "工場"]);
    }
}

/// External engine / reranker configuration loaded from `config/engine_config.json`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub context_window: usize,
    pub path_ppmi_weight: i64,
    pub case_frame_weight: i64,
    pub bigram_weight: i64,
    pub trigram_weight: i64,
    pub rank_penalty: i64,
    pub priority_gap_weight: i64,
    pub surface_beam_width: usize,
    pub path_priority_weight: i64,
    pub max_rerank_candidates: usize,
    pub dynamic_compound_numeral_cost: i32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            context_window: 4,
            path_ppmi_weight: 6,
            case_frame_weight: 2,
            bigram_weight: 1,
            trigram_weight: 1,
            rank_penalty: 350,
            priority_gap_weight: 1,
            surface_beam_width: 0,
            path_priority_weight: 0,
            max_rerank_candidates: 8,
            dynamic_compound_numeral_cost: 8500,
        }
    }
}

impl EngineConfig {
    /// Loads engine parameters from an explicit JSON path or `config/engine_config.json`.
    pub fn load_or_default(explicit: Option<&Path>) -> Self {
        let path = explicit.map(Path::to_path_buf).or_else(|| {
            let p = Path::new("config/engine_config.json");
            if p.is_file() {
                Some(p.to_path_buf())
            } else {
                None
            }
        });

        if let Some(p) = path {
            if let Ok(file) = File::open(&p) {
                if let Ok(cfg) = serde_json::from_reader(BufReader::new(file)) {
                    return cfg;
                }
            }
        }
        Self::default()
    }
}

/// デコーダ・リランカー実行時の特別ルール設定（`config/decoder_style_rules.json`）。
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct DecoderStyleRules {
    pub verb_style_by_context: VerbStyleByContextConfig,
    pub ascii_numeral_injection: AsciiNumeralInjectionConfig,
    pub top1_variant_interleave: Top1VariantInterleaveConfig,
    pub number_rewriter: NumberRewriterConfig,
    pub transliteration_rewriter: TransliterationRewriterConfig,
    pub symbol_rewriter: SymbolRewriterConfig,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct NumberRewriterConfig {
    pub enabled: bool,
    pub max_extra_candidates: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TransliterationRewriterConfig {
    pub enabled: bool,
    pub max_input_chars: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SymbolRewriterConfig {
    pub enabled: bool,
    pub entries: HashMap<String, Vec<String>>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct VerbStyleByContextConfig {
    pub target_pos_prefix: String,
    pub main_verb_kanji_any_case: Vec<String>,
    pub main_verb_kanji_non_wo: Vec<String>,
    pub aux_verb_hiragana_after_te: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AsciiNumeralInjectionConfig {
    pub enabled: bool,
    pub emit_cost: i32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Top1VariantInterleaveConfig {
    pub max_variants: usize,
    pub include_pair_swaps: bool,
    pub include_third_candidate: bool,
}

impl Default for VerbStyleByContextConfig {
    fn default() -> Self {
        Self {
            target_pos_prefix: "動詞-非自立可能".into(),
            main_verb_kanji_any_case: vec!["見る".into(), "置く".into(), "上げる".into()],
            main_verb_kanji_non_wo: vec!["行く".into(), "来る".into(), "出る".into()],
            aux_verb_hiragana_after_te: vec![
                "見る".into(),
                "置く".into(),
                "行く".into(),
                "来る".into(),
                "上げる".into(),
                "呉れる".into(),
                "貰う".into(),
                "仕舞う".into(),
                "居る".into(),
                "有る".into(),
                "在る".into(),
                "おる".into(),
                "折る".into(),
                "頂く".into(),
                "下さる".into(),
                "致す".into(),
            ],
        }
    }
}

impl Default for AsciiNumeralInjectionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            emit_cost: 5_000,
        }
    }
}

impl Default for Top1VariantInterleaveConfig {
    fn default() -> Self {
        Self {
            max_variants: 3,
            include_pair_swaps: true,
            include_third_candidate: true,
        }
    }
}

impl Default for NumberRewriterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_extra_candidates: 2,
        }
    }
}

impl Default for TransliterationRewriterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_input_chars: 16,
        }
    }
}

impl Default for SymbolRewriterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            entries: HashMap::new(),
        }
    }
}

impl Default for DecoderStyleRules {
    fn default() -> Self {
        Self {
            verb_style_by_context: VerbStyleByContextConfig::default(),
            ascii_numeral_injection: AsciiNumeralInjectionConfig::default(),
            top1_variant_interleave: Top1VariantInterleaveConfig::default(),
            number_rewriter: NumberRewriterConfig::default(),
            transliteration_rewriter: TransliterationRewriterConfig::default(),
            symbol_rewriter: SymbolRewriterConfig::default(),
        }
    }
}

impl DecoderStyleRules {
    /// 明示パスまたは `config/decoder_style_rules.json` から特別ルールを読み込む。
    pub fn load_or_default(explicit: Option<&Path>) -> Self {
        let path = explicit.map(Path::to_path_buf).or_else(|| {
            let p = Path::new("config/decoder_style_rules.json");
            if p.is_file() {
                Some(p.to_path_buf())
            } else {
                None
            }
        });

        if let Some(p) = path
            && let Ok(file) = File::open(&p)
            && let Ok(cfg) = serde_json::from_reader(BufReader::new(file))
        {
            return cfg;
        }
        Self::default()
    }
}
