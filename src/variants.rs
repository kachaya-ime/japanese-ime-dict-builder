//! Sudachi 辞書の自動検出・読み込み、品詞フォーマット、かな文字種判定・変換、
//! 入力テキストファイル収集など、パイプライン全体で共有するユーティリティ群。
//!
//! ## 主な提供機能
//! - [`load_dictionary`]: 組み込み Sudachi 設定（`pathRewritePlugin` 無効化）および環境変数・Python `sudachidict_*` から `system.dic` を自動検出してロード
//! - [`is_katakana_reading`] / [`katakana_to_hiragana`]: かな漢字変換用の読み文字種チェックとひらがな正規化
//! - [`format_pos`]: Sudachi の 6 階層品詞文字列フォーマット（末尾の `*` も保持）
//! - [`collect_text_files`] / [`indices_sorted_by_size_desc`]: ディレクトリ・グロブ展開と並列処理向けサイズ降順ソート
//!
//! ## 改造ポイント
//! - 読みとして許可する文字種（現在は `ァ`〜`ヶ` と長音 `ー`）を広げたい場合: [`is_katakana_reading`] と [`katakana_to_hiragana`]
//! - Sudachi 辞書の自動検索パスを増やしたい場合: [`resolve_dictionary_path`]

use std::cmp::Ordering;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use sudachi::config::Config;
use sudachi::dic::dictionary::JapaneseDictionary;

/// Returns true if `s` is non-empty and consists solely of katakana convertible
/// to hiragana (`U+30A1`..=`U+30F6`: `ァ`..`ヶ`) and the prolonged sound mark (`ー`).
pub fn is_katakana_reading(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|ch| ('\u{30A1}'..='\u{30F6}').contains(&ch) || ch == 'ー')
}

/// Converts fullwidth katakana (`U+30A1`..=`U+30F4`: `ァ`..`ヴ`) to hiragana
/// (`U+3041`..=`U+3094`: `ぁ`..`ゔ`), preserving `ヵ`/`ヶ`, the prolonged sound mark (`ー`),
/// and any other characters unchanged.
pub fn katakana_to_hiragana(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ('\u{30A1}'..='\u{30F4}').contains(&ch) {
            let hira = char::from_u32((ch as u32) - 0x60).unwrap_or(ch);
            out.push(hira);
        } else {
            out.push(ch);
        }
    }
    out
}

/// Formats Sudachi 6-level POS components up to `pos_depth` (1..=6).
/// When `pos_depth` covers all components (6), all 6 fields including `*` are preserved
/// in standard Sudachi format (e.g. `名詞,普通名詞,一般,*,*,*`).
/// For shallower depths (`1..=5`), trailing `*` placeholders are trimmed.
pub fn format_pos(components: &[String], pos_depth: usize) -> String {
    let depth = pos_depth.clamp(1, components.len().max(1));
    let mut slice = &components[..depth.min(components.len())];
    if depth < components.len() {
        while slice.len() > 1 && slice.last().is_some_and(|s| s == "*") {
            slice = &slice[..slice.len() - 1];
        }
    }
    slice.join(",")
}

/// Resolves a Sudachi system dictionary path using explicit path, `SUDACHI_DICT`,
/// local resource folders, or installed Python `sudachidict_*` packages.
pub fn resolve_dictionary_path(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        bail!("指定されたSudachi辞書ファイルが見つかりません: {}", p.display());
    }

    if let Ok(env_path) = std::env::var("SUDACHI_DICT") {
        let p = PathBuf::from(&env_path);
        if p.is_file() {
            return Ok(p);
        }
    }

    for candidate in [
        PathBuf::from("resources/system.dic"),
        PathBuf::from("resources/system_full.dic"),
        PathBuf::from("resources/system_core.dic"),
        PathBuf::from("system.dic"),
    ] {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    if let Some(py_dict) = find_python_sudachidict() {
        return Ok(py_dict);
    }

    bail!(
        "Sudachi辞書ファイル (system.dic) が見つかりませんでした。\
         -l / --dict オプションまたは環境変数 SUDACHI_DICT で system.dic のパスを指定してください。"
    )
}

fn find_python_sudachidict() -> Option<PathBuf> {
    // 1. Direct probe of common Windows / virtualenv Python site-packages paths
    let mut site_dirs: Vec<PathBuf> = Vec::new();
    for env_var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(root) = std::env::var(env_var) {
            let base = PathBuf::from(root);
            site_dirs.push(base.join("Lib").join("site-packages"));
            site_dirs.push(base.join("lib").join("site-packages"));
        }
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let py_root = PathBuf::from(local_app_data).join("Programs").join("Python");
        if let Ok(entries) = fs::read_dir(py_root) {
            let mut dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("Lib").join("site-packages"))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            dirs.reverse();
            site_dirs.extend(dirs);
        }
    }

    for pkg in ["sudachidict_full", "sudachidict_core", "sudachidict_small"] {
        for site in &site_dirs {
            let candidate = site.join(pkg).join("resources").join("system.dic");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    // 2. Fallback: ask `python` / `python3` if available in PATH
    for py in ["python", "python3"] {
        let script = "import importlib.util, pathlib\nfor p in ('sudachidict_full','sudachidict_core','sudachidict_small'):\n s=importlib.util.find_spec(p)\n if s and s.origin:\n  d=pathlib.Path(s.origin).parent/'resources'/'system.dic'\n  if d.is_file():\n   print(d)\n   break";
        if let Ok(out) = Command::new(py).args(["-c", script]).output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }

    None
}

/// Resolves a Sudachi configuration JSON file path using explicit path,
/// `SUDACHI_CONFIG` environment variable, or local `config/` folders.
pub fn resolve_config_path(explicit: Option<&Path>) -> Result<Option<PathBuf>> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(Some(p.to_path_buf()));
        }
        bail!("指定されたSudachi設定ファイルが見つかりません: {}", p.display());
    }

    if let Ok(env_path) = std::env::var("SUDACHI_CONFIG") {
        let p = PathBuf::from(&env_path);
        if p.is_file() {
            return Ok(Some(p));
        }
    }

    for candidate in [
        PathBuf::from("config/sudachi_no_yomigana.json"),
        PathBuf::from("sudachi.json"),
    ] {
        if candidate.is_file() {
            return Ok(Some(candidate));
        }
    }

    Ok(None)
}

pub fn load_dictionary(
    dict_path: Option<&Path>,
    config_file: Option<&Path>,
    resource_dir: Option<&Path>,
) -> Result<(JapaneseDictionary, PathBuf)> {
    let resolved_dict = resolve_dictionary_path(dict_path)?;
    let resolved_config = resolve_config_path(config_file)?;
    let cfg_path = match resolved_config {
        Some(p) => p,
        None => bail!("Sudachi設定ファイル (config/sudachi_no_yomigana.json) が見つかりませんでした。"),
    };

    let config = Config::new(
        Some(cfg_path.clone()),
        resource_dir.map(Path::to_path_buf),
        Some(resolved_dict.clone()),
    )
    .with_context(|| {
        format!(
            "Sudachi設定の読み込みに失敗しました (config: {}, dict: {})",
            cfg_path.display(),
            resolved_dict.display()
        )
    })?;
    let dict = JapaneseDictionary::from_cfg(&config).with_context(|| {
        format!(
            "Sudachi辞書の初期化に失敗しました: {}",
            resolved_dict.display()
        )
    })?;
    Ok((dict, resolved_dict))
}

/// Resolves input text paths (directories -> sorted `.txt` files, globs -> sorted matches, files as-is).
pub fn collect_text_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for path in inputs {
        if path.is_dir() {
            let mut dir_files = Vec::new();
            for entry in fs::read_dir(path).with_context(|| {
                format!("ディレクトリを読み込めませんでした: {}", path.display())
            })? {
                let entry = entry?;
                let p = entry.path();
                if p.is_file() && has_txt_ext(&p) {
                    dir_files.push(p);
                }
            }
            dir_files.sort();
            for item in dir_files {
                if !files.contains(&item) {
                    files.push(item);
                }
            }
        } else if !path.exists()
            && let Some(pattern) = path.to_str()
            && (pattern.contains('*') || pattern.contains('?') || pattern.contains('['))
        {
            let mut matched = Vec::new();
            for entry in glob::glob(pattern)
                .with_context(|| format!("不正なワイルドカードパターンです: {pattern}"))?
            {
                let p = entry.with_context(|| {
                    format!("ワイルドカード展開中の読み込みエラー: {pattern}")
                })?;
                if p.is_file() {
                    matched.push(p);
                }
            }
            if matched.is_empty() {
                bail!("ワイルドカードに一致するファイルが見つかりませんでした: {pattern}");
            }
            matched.sort();
            for item in matched {
                if !files.contains(&item) {
                    files.push(item);
                }
            }
        } else if !files.contains(path) {
            files.push(path.clone());
        }
    }
    Ok(files)
}

fn has_txt_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("txt"))
}

/// Helper to sort file indices by descending file size for better parallel load balancing.
pub fn indices_sorted_by_size_desc(sizes: &[u64]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..sizes.len()).collect();
    indices.sort_by(|&a, &b| {
        sizes[b]
            .cmp(&sizes[a])
            .then_with(|| a.cmp(&b))
            .then(Ordering::Equal)
    });
    indices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_pos_with_depth_and_preserves_all_six_levels() {
        let noun = vec![
            "名詞".to_string(),
            "普通名詞".to_string(),
            "一般".to_string(),
            "*".to_string(),
            "*".to_string(),
            "*".to_string(),
        ];
        assert_eq!(format_pos(&noun, 1), "名詞");
        assert_eq!(format_pos(&noun, 2), "名詞,普通名詞");
        assert_eq!(format_pos(&noun, 3), "名詞,普通名詞,一般");
        assert_eq!(format_pos(&noun, 6), "名詞,普通名詞,一般,*,*,*");

        let adv = vec![
            "副詞".to_string(),
            "*".to_string(),
            "*".to_string(),
            "*".to_string(),
            "*".to_string(),
            "*".to_string(),
        ];
        assert_eq!(format_pos(&adv, 2), "副詞");
        assert_eq!(format_pos(&adv, 6), "副詞,*,*,*,*,*");
    }

    #[test]
    fn converts_katakana_to_hiragana_and_validates_kana_readings() {
        assert_eq!(katakana_to_hiragana("コンピューター"), "こんぴゅーたー");
        assert_eq!(katakana_to_hiragana("ヴぁ"), "ゔぁ");
        assert_eq!(katakana_to_hiragana("3ヶゲツ"), "3ヶげつ");
        assert!(is_katakana_reading("コンピューター"));
        assert!(!is_katakana_reading(""));
        assert!(!is_katakana_reading("ひらがな"));
        assert!(!is_katakana_reading("ABC"));
    }

    #[test]
    fn sorts_indices_by_descending_size_with_stable_tie_break() {
        assert_eq!(indices_sorted_by_size_desc(&[10, 50, 50, 20]), vec![1, 2, 3, 0]);
    }

    #[test]
    fn resolves_local_config_file_if_present() {
        let resolved = resolve_config_path(None).unwrap();
        assert!(resolved.is_some());
        assert!(resolved.unwrap().exists());
    }
}
