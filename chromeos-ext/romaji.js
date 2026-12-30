// Minimal Romaji -> Hiragana converter for ChromeOS IME composition.

const ROMAJI_TABLE = {
  // 3-char digraphs
  kya: "きゃ", kyu: "きゅ", kyo: "きょ",
  sha: "しゃ", shu: "しゅ", sho: "しょ",
  sya: "しゃ", syu: "しゅ", syo: "しょ",
  cha: "ちゃ", chu: "ちゅ", cho: "ちょ",
  tya: "ちゃ", tyu: "ちゅ", tyo: "ちょ",
  nya: "にゃ", nyu: "にゅ", nyo: "にょ",
  hya: "ひゃ", hyu: "ひゅ", hyo: "ひょ",
  mya: "みゃ", myu: "みゅ", myo: "みょ",
  rya: "りゃ", ryu: "りゅ", ryo: "りょ",
  gya: "ぎゃ", gyu: "ぎゅ", gyo: "ぎょ",
  jya: "じゃ", jyu: "じゅ", jyo: "じょ",
  bya: "びゃ", byu: "びゅ", byo: "びょ",
  pya: "ぴゃ", pyu: "ぴゅ", pyo: "ぴょ",
  shi: "し", chi: "ち", tsu: "つ",
  xtsu: "っ", ltsu: "っ",
  // 2-char syllables
  ka: "か", ki: "き", ku: "く", ke: "け", ko: "こ",
  sa: "さ", si: "し", su: "す", se: "せ", so: "そ",
  ta: "た", ti: "ち", tu: "つ", te: "て", to: "と",
  na: "な", ni: "に", nu: "ぬ", ne: "ね", no: "の",
  ha: "は", hi: "ひ", hu: "ふ", he: "へ", ho: "ほ", fu: "ふ",
  ma: "ま", mi: "み", mu: "む", me: "め", mo: "も",
  ya: "や", yu: "ゆ", yo: "よ",
  ra: "ら", ri: "り", ru: "る", re: "れ", ro: "ろ",
  wa: "わ", wo: "を", nn: "ん",
  ga: "が", gi: "ぎ", gu: "ぐ", ge: "げ", go: "ご",
  za: "ざ", zi: "じ", zu: "ず", ze: "ぜ", zo: "ぞ",
  ja: "じゃ", ji: "じ", ju: "じゅ", je: "じぇ", jo: "じょ",
  da: "だ", di: "ぢ", du: "づ", de: "で", do: "ど",
  ba: "ば", bi: "び", bu: "ぶ", be: "べ", bo: "ぼ",
  pa: "ぱ", pi: "ぴ", pu: "ぷ", pe: "ぺ", po: "ぽ",
  fa: "ふぁ", fi: "ふぃ", fe: "ふぇ", fo: "ふぉ",
  xa: "ぁ", xi: "ぃ", xu: "ぅ", xe: "ぇ", xo: "ぉ",
  la: "ぁ", li: "ぃ", lu: "ぅ", le: "ぇ", lo: "ぉ",
  xy: "ゃ", xya: "ゃ", xyu: "ゅ", xyo: "ょ",
  // 1-char vowels & punctuation
  a: "あ", i: "い", u: "う", e: "え", o: "お",
  "-": "ー", ",": "、", ".": "。",
};

const VOWELS = new Set(["a", "i", "u", "e", "o"]);

/**
 * Converts a romaji buffer into { kana, pending }.
 * `pending` holds trailing incomplete consonants waiting for the next keystroke.
 */
export function romajiToHiragana(raw) {
  let kana = "";
  let i = 0;
  const s = raw.toLowerCase();

  while (i < s.length) {
    // Double consonant -> sokuon っ (except 'n')
    if (
      i + 1 < s.length &&
      s[i] === s[i + 1] &&
      s[i] >= "a" &&
      s[i] <= "z" &&
      !VOWELS.has(s[i]) &&
      s[i] !== "n"
    ) {
      kana += "っ";
      i += 1;
      continue;
    }

    // Check longest match (4 -> 3 -> 2 -> 1)
    let matched = false;
    for (let len = 4; len >= 1; len--) {
      if (i + len <= s.length) {
        const sub = s.slice(i, i + len);
        if (Object.prototype.hasOwnProperty.call(ROMAJI_TABLE, sub)) {
          // Defer trailing single 'n' until next char arrives
          if (sub === "n") continue;
          kana += ROMAJI_TABLE[sub];
          i += len;
          matched = true;
          break;
        }
      }
    }
    if (matched) continue;

    // 'n' followed by non-vowel/non-y/non-n -> ん
    if (s[i] === "n") {
      if (i + 1 < s.length && !VOWELS.has(s[i + 1]) && s[i + 1] !== "y" && s[i + 1] !== "n") {
        kana += "ん";
        i += 1;
        continue;
      }
      // Trailing 'n' stays pending
      break;
    }

    // Pass through non-ascii (already kana/kanji) or digits
    const ch = s[i];
    if (ch < "a" || ch > "z") {
      kana += ch;
      i += 1;
      continue;
    }

    // Incomplete consonant sequence stays pending
    break;
  }

  return { kana, pending: s.slice(i) };
}
