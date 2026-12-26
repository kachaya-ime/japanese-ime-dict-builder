package ime.engine

/**
 * 連続数詞の正規化・動的複合数詞解析・漢数字変換モジュール。
 * Rust `src/numeral.rs` と完全一致。
 */
object NumeralConverter {
    private sealed interface NumToken {
        data class Digit(val value: Long) : NumToken
        data class SmallUnit(val value: Long) : NumToken
        data class LargeUnit(val value: Long) : NumToken
        data class Compound(val value: Long) : NumToken
    }

    private val KANA_TOKENS: List<Pair<String, NumToken>> = listOf(
        "きゅう" to NumToken.Digit(9),
        "じゅう" to NumToken.SmallUnit(10),
        "じゅっ" to NumToken.SmallUnit(10),
        "ひゃく" to NumToken.SmallUnit(100),
        "びゃく" to NumToken.SmallUnit(100),
        "ぴゃく" to NumToken.SmallUnit(100),
        "ひゃっ" to NumToken.SmallUnit(100),
        "びゃっ" to NumToken.SmallUnit(100),
        "ぴゃっ" to NumToken.SmallUnit(100),
        "ちょう" to NumToken.LargeUnit(1_000_000_000_000L),
        "いち" to NumToken.Digit(1),
        "いっ" to NumToken.Digit(1),
        "さん" to NumToken.Digit(3),
        "よん" to NumToken.Digit(4),
        "ろく" to NumToken.Digit(6),
        "ろっ" to NumToken.Digit(6),
        "なな" to NumToken.Digit(7),
        "しち" to NumToken.Digit(7),
        "はち" to NumToken.Digit(8),
        "はっ" to NumToken.Digit(8),
        "じっ" to NumToken.SmallUnit(10),
        "せん" to NumToken.SmallUnit(1000),
        "ぜん" to NumToken.SmallUnit(1000),
        "まん" to NumToken.LargeUnit(10_000L),
        "おく" to NumToken.LargeUnit(100_000_000L),
        "に" to NumToken.Digit(2),
        "よ" to NumToken.Digit(4),
        "し" to NumToken.Digit(4),
        "ご" to NumToken.Digit(5),
        "く" to NumToken.Digit(9),
    )

    private val KANJI_DIGITS = charArrayOf('〇', '一', '二', '三', '四', '五', '六', '七', '八', '九')
    private val SMALL_UNITS = arrayOf(1000L to '千', 100L to '百', 10L to '十')
    private val LARGE_UNITS = arrayOf(
        1_000_000_000_000L to '兆',
        100_000_000L to '億',
        10_000L to '万',
    )

    private fun checkedMul(a: Long, b: Long): Long? {
        if (a == 0L || b == 0L) return 0L
        if (a > Long.MAX_VALUE / b) return null
        return a * b
    }

    private fun checkedAdd(a: Long, b: Long): Long? {
        if (a > Long.MAX_VALUE - b) return null
        return a + b
    }

    private fun parseSurfaceArabic(s: String): Long? {
        if (s.isEmpty()) return null
        var value = 0L
        for (c in s) {
            val d = when (c) {
                in '0'..'9' -> (c - '0').toLong()
                in '０'..'９' -> (c - '０').toLong()
                else -> return null
            }
            val mul = checkedMul(value, 10L) ?: return null
            value = checkedAdd(mul, d) ?: return null
        }
        return value
    }

    private fun parseSegNumToken(seg: ConversionSegment): NumToken? {
        if (seg.role.base != BaseRole.Numeral) return null
        when (seg.reading) {
            "ぜろ", "れい", "まる" -> return NumToken.Digit(0)
            "いち", "いっ" -> return NumToken.Digit(1)
            "に" -> return NumToken.Digit(2)
            "さん" -> return NumToken.Digit(3)
            "よん", "よ", "し" -> return NumToken.Digit(4)
            "ご" -> return NumToken.Digit(5)
            "ろく", "ろっ" -> return NumToken.Digit(6)
            "なな", "しち" -> return NumToken.Digit(7)
            "はち", "はっ" -> return NumToken.Digit(8)
            "きゅう", "く" -> return NumToken.Digit(9)
            "じゅう", "じゅっ", "じっ" -> return NumToken.SmallUnit(10)
            "ひゃく", "びゃく", "ぴゃく", "ひゃっ", "びゃっ", "ぴゃっ" -> return NumToken.SmallUnit(100)
            "せん", "ぜん" -> return NumToken.SmallUnit(1000)
            "まん" -> return NumToken.LargeUnit(10_000L)
            "おく" -> return NumToken.LargeUnit(100_000_000L)
            "ちょう" -> return NumToken.LargeUnit(1_000_000_000_000L)
        }
        for (cand in seg.candidates) {
            val v = parseSurfaceArabic(cand.surface)
            if (v != null) {
                return if (v <= 9L) NumToken.Digit(v) else NumToken.Compound(v)
            }
        }
        return null
    }

    private fun evalNumTokens(tokens: List<NumToken>): Long? {
        if (tokens.isEmpty()) return null
        if (tokens.all { it is NumToken.Digit }) {
            var acc = 0L
            for (t in tokens) {
                val d = (t as NumToken.Digit).value
                val mul = checkedMul(acc, 10L) ?: return null
                acc = checkedAdd(mul, d) ?: return null
            }
            return acc
        }

        var total = 0L
        var section = 0L
        var current: Long? = null

        for (tok in tokens) {
            when (tok) {
                is NumToken.Digit -> {
                    if (current != null) return null
                    current = tok.value
                }
                is NumToken.Compound -> {
                    if (current != null) return null
                    section = checkedAdd(section, tok.value) ?: return null
                }
                is NumToken.SmallUnit -> {
                    val coeff = current ?: 1L
                    current = null
                    if (coeff == 0L || coeff > 9L) return null
                    val prod = checkedMul(coeff, tok.value) ?: return null
                    section = checkedAdd(section, prod) ?: return null
                }
                is NumToken.LargeUnit -> {
                    if (current != null) {
                        section = checkedAdd(section, current) ?: return null
                        current = null
                    }
                    val mult = if (section == 0L) 1L else section
                    val prod = checkedMul(mult, tok.value) ?: return null
                    total = checkedAdd(total, prod) ?: return null
                    section = 0L
                }
            }
        }

        if (current != null) {
            section = checkedAdd(section, current) ?: return null
        }
        return checkedAdd(total, section)
    }

    /**
     * 整数値を一般的な漢数字表記へ変換する（例: `45` -> `"四十五"`, `300` -> `"三百"`）。
     */
    fun toKanjiNumeral(value: Long): String {
        if (value == 0L) return "零"
        var n = value
        val out = StringBuilder()

        fun formatUnder10000(vIn: Long) {
            var v = vIn
            for ((unit, ch) in SMALL_UNITS) {
                val d = v / unit
                v %= unit
                if (d > 0L) {
                    if (d > 1L) out.append(KANJI_DIGITS[d.toInt()])
                    out.append(ch)
                }
            }
            if (v > 0L) {
                out.append(KANJI_DIGITS[v.toInt()])
            }
        }

        for ((unit, ch) in LARGE_UNITS) {
            val block = n / unit
            n %= unit
            if (block > 0L) {
                formatUnder10000(block)
                out.append(ch)
            }
        }
        if (n > 0L) {
            formatUnder10000(n)
        }
        return out.toString()
    }

    /**
     * 数値 `value` から変換候補の表記バリエーション（半角数字・カンマ区切り・万/億混合・漢数字）を生成する。
     */
    fun formatNumeralCandidates(value: Long): List<Candidate> {
        val surfaces = ArrayList<String>(4)
        val arabic = value.toString()
        surfaces.add(arabic)

        if (value >= 1_000L) {
            val sb = StringBuilder(arabic.length + arabic.length / 3)
            val len = arabic.length
            for (idx in 0 until len) {
                if (idx > 0 && (len - idx) % 3 == 0) {
                    sb.append(',')
                }
                sb.append(arabic[idx])
            }
            val withComma = sb.toString()
            if (withComma !in surfaces) surfaces.add(withComma)
        }

        if (value >= 10_000L) {
            val sb = StringBuilder()
            var rem = value
            for ((unitVal, unitCh) in LARGE_UNITS) {
                if (rem >= unitVal) {
                    sb.append(rem / unitVal)
                    sb.append(unitCh)
                    rem %= unitVal
                }
            }
            if (rem > 0L) sb.append(rem)
            val mixed = sb.toString()
            if (mixed.isNotEmpty() && mixed !in surfaces) {
                if (value >= 10_000L && value % 10_000L == 0L) {
                    surfaces.add(0, mixed)
                } else {
                    surfaces.add(mixed)
                }
            }
        }

        val kanji = toKanjiNumeral(value)
        if (kanji !in surfaces) surfaces.add(kanji)

        return surfaces.mapIndexed { rank, s ->
            Candidate(s, (Candidate.MAX_DICT_PRIORITY - rank.toLong() * 200L).coerceAtLeast(0L))
        }
    }

    /**
     * ひらがなの複合数詞読み（例: `じゅうご`, `よんじゅうご`, `さんびゃく`, `いちまんにせん`）を
     * 内部数値（`Long`）へ解析する。単一トークン語や数詞以外の文字を含む場合は `null`。
     */
    fun parseKanaCompoundNumeral(reading: String): Long? {
        if (reading.length < 2) return null
        var pos = 0
        val parsed = ArrayList<NumToken>(6)
        while (pos < reading.length) {
            var matched = false
            for ((pat, tok) in KANA_TOKENS) {
                if (reading.startsWith(pat, pos)) {
                    val nextPos = pos + pat.length
                    if ((pat == "じっ" || pat == "じゅっ") &&
                        nextPos < reading.length &&
                        reading.substring(nextPos) != "ちょう"
                    ) {
                        continue
                    }
                    if ((pat == "ひゃっ" || pat == "びゃっ" || pat == "ぴゃっ") &&
                        nextPos < reading.length
                    ) {
                        continue
                    }
                    if (pat == "ぜん" && parsed.lastOrNull() != NumToken.Digit(3L)) {
                        continue
                    }
                    parsed.add(tok)
                    pos = nextPos
                    matched = true
                    break
                }
            }
            if (!matched) return null
        }

        if (parsed.size < 2) return null
        if (parsed.firstOrNull() is NumToken.LargeUnit) return null
        val hasUnit = parsed.any { it is NumToken.SmallUnit || it is NumToken.LargeUnit }
        if (!hasUnit) return null

        val value = evalNumTokens(parsed) ?: return null
        if (value >= 100_000_000_000_000L) return null
        return if (value >= 11L || (value >= 10L && parsed.size >= 2)) value else null
    }

    private enum class CounterPrefixKind {
        Sokuon,
        Rendaku3,
        HandakuonPun,
        HandakuonSan,
        Plain,
        SokuonOrPlain,
        Sokuon1810OrPlain,
        Month,
        Hour,
        Nin,
        Nen,
        Kyuu,
    }

    private fun parseSokuonNum(prefix: String, allowSix: Boolean): Long? = when (prefix) {
        "いっ" -> 1L
        "ろっ" -> if (allowSix) 6L else null
        "はっ" -> 8L
        "じゅっ", "じっ" -> 10L
        "ひゃっ" -> 100L
        else -> if (prefix.endsWith("いっ") ||
            (allowSix && prefix.endsWith("ろっ")) ||
            prefix.endsWith("はっ") ||
            prefix.endsWith("じゅっ") || prefix.endsWith("じっ") ||
            prefix.endsWith("ひゃっ") || prefix.endsWith("びゃっ") || prefix.endsWith("ぴゃっ")
        ) {
            parseKanaCompoundNumeral(prefix)
        } else {
            null
        }
    }

    private fun parsePlainNum(prefix: String): Long? = when (prefix) {
        "いち" -> 1L
        "に" -> 2L
        "さん" -> 3L
        "よん" -> 4L
        "ご" -> 5L
        "ろく" -> 6L
        "なな" -> 7L
        "はち" -> 8L
        "きゅう" -> 9L
        "じゅう" -> 10L
        else -> if (prefix.endsWith("じゅっ") || prefix.endsWith("じっ") ||
            prefix.endsWith("ひゃっ") || prefix.endsWith("びゃっ") || prefix.endsWith("ぴゃっ")
        ) {
            null
        } else {
            parseKanaCompoundNumeral(prefix)
        }
    }

    private fun parseRendaku3Num(prefix: String): Long? {
        if (prefix == "さん") return 3L
        if (prefix.endsWith("さん")) {
            val v = parseKanaCompoundNumeral(prefix) ?: return null
            if (v % 10L == 3L) return v
        }
        return null
    }

    private fun parseCounterPrefix(prefix: String, kind: CounterPrefixKind): Long? {
        if (prefix.isEmpty()) return null
        return when (kind) {
            CounterPrefixKind.Sokuon -> parseSokuonNum(prefix, true)
            CounterPrefixKind.Rendaku3 -> parseRendaku3Num(prefix)
            CounterPrefixKind.HandakuonPun -> parseSokuonNum(prefix, true)
                ?: parseRendaku3Num(prefix)
                ?: when {
                    prefix == "よん" -> 4L
                    prefix.endsWith("よん") -> parseKanaCompoundNumeral(prefix)?.takeIf { it % 10L == 4L }
                    else -> null
                }
            CounterPrefixKind.HandakuonSan -> parseSokuonNum(prefix, true) ?: parseRendaku3Num(prefix)
            CounterPrefixKind.Plain -> parsePlainNum(prefix)
            CounterPrefixKind.SokuonOrPlain -> parseSokuonNum(prefix, true) ?: parsePlainNum(prefix)
            CounterPrefixKind.Sokuon1810OrPlain -> parseSokuonNum(prefix, false) ?: parsePlainNum(prefix)
            CounterPrefixKind.Month -> when (prefix) {
                "いち" -> 1L; "に" -> 2L; "さん" -> 3L; "し" -> 4L; "ご" -> 5L; "ろく" -> 6L
                "しち" -> 7L; "はち" -> 8L; "く" -> 9L; "じゅう" -> 10L; "じゅういち" -> 11L; "じゅうに" -> 12L
                else -> null
            }
            CounterPrefixKind.Hour -> when (prefix) {
                "いち" -> 1L; "に" -> 2L; "さん" -> 3L; "よ" -> 4L; "ご" -> 5L; "ろく" -> 6L
                "しち" -> 7L; "はち" -> 8L; "く" -> 9L; "じゅう" -> 10L; "じゅういち" -> 11L; "じゅうに" -> 12L
                "じゅうさん" -> 13L; "じゅうよ", "じゅうよん" -> 14L; "じゅうご" -> 15L; "じゅうろく" -> 16L
                "じゅうしち", "じゅうなな" -> 17L; "じゅうはち" -> 18L; "じゅうく", "じゅうきゅう" -> 19L
                "にじゅう" -> 20L; "にじゅういち" -> 21L; "にじゅうに" -> 22L; "にじゅうさん" -> 23L
                "にじゅうよ", "にじゅうよん" -> 24L
                else -> null
            }
            CounterPrefixKind.Nin -> when (prefix) {
                "さん" -> 3L; "よ" -> 4L; "ご" -> 5L; "ろく" -> 6L
                "なな" -> 7L; "はち" -> 8L; "きゅう" -> 9L; "じゅう" -> 10L
                else -> parsePlainNum(prefix)?.takeIf { it >= 11L }
            }
            CounterPrefixKind.Nen -> when (prefix) {
                "よ" -> 4L; "しち" -> 7L; "く" -> 9L
                else -> parsePlainNum(prefix)
            }
            CounterPrefixKind.Kyuu -> if (prefix == "く") {
                9L
            } else {
                parseSokuonNum(prefix, true) ?: parsePlainNum(prefix)
            }
        }
    }

    private data class CounterRule(
        val suffix: String,
        val kind: CounterPrefixKind,
        val counters: List<String>,
    )

    private val COUNTER_RULES = listOf(
        CounterRule("ぷんかん", CounterPrefixKind.HandakuonPun, listOf("分間")),
        CounterRule("ふんかん", CounterPrefixKind.Plain, listOf("分間")),
        CounterRule("しゅうかん", CounterPrefixKind.Sokuon1810OrPlain, listOf("週間")),
        CounterRule("しゅるい", CounterPrefixKind.Sokuon1810OrPlain, listOf("種類")),
        CounterRule("かげつ", CounterPrefixKind.SokuonOrPlain, listOf("ヶ月", "か月")),
        CounterRule("ちゃく", CounterPrefixKind.SokuonOrPlain, listOf("着")),
        CounterRule("ぴょう", CounterPrefixKind.HandakuonSan, listOf("票")),
        CounterRule("きゅう", CounterPrefixKind.Kyuu, listOf("級")),
        CounterRule("ぷん", CounterPrefixKind.HandakuonPun, listOf("分")),
        CounterRule("ふん", CounterPrefixKind.Plain, listOf("分")),
        CounterRule("ぽん", CounterPrefixKind.Sokuon, listOf("本")),
        CounterRule("ぼん", CounterPrefixKind.Rendaku3, listOf("本")),
        CounterRule("ほん", CounterPrefixKind.Plain, listOf("本")),
        CounterRule("ぴき", CounterPrefixKind.Sokuon, listOf("匹")),
        CounterRule("びき", CounterPrefixKind.Rendaku3, listOf("匹")),
        CounterRule("ひき", CounterPrefixKind.Plain, listOf("匹")),
        CounterRule("ぱい", CounterPrefixKind.Sokuon, listOf("杯")),
        CounterRule("ばい", CounterPrefixKind.Rendaku3, listOf("倍", "杯")),
        CounterRule("はい", CounterPrefixKind.Plain, listOf("杯")),
        CounterRule("かい", CounterPrefixKind.SokuonOrPlain, listOf("回", "階")),
        CounterRule("がい", CounterPrefixKind.Rendaku3, listOf("階")),
        CounterRule("さい", CounterPrefixKind.Sokuon1810OrPlain, listOf("歳")),
        CounterRule("さつ", CounterPrefixKind.Sokuon1810OrPlain, listOf("冊")),
        CounterRule("そく", CounterPrefixKind.Sokuon1810OrPlain, listOf("足")),
        CounterRule("ぞく", CounterPrefixKind.Rendaku3, listOf("足")),
        CounterRule("つう", CounterPrefixKind.SokuonOrPlain, listOf("通")),
        CounterRule("とう", CounterPrefixKind.SokuonOrPlain, listOf("頭", "等")),
        CounterRule("けん", CounterPrefixKind.SokuonOrPlain, listOf("軒", "件")),
        CounterRule("げん", CounterPrefixKind.Rendaku3, listOf("軒")),
        CounterRule("ぱつ", CounterPrefixKind.HandakuonSan, listOf("発")),
        CounterRule("ぱく", CounterPrefixKind.HandakuonSan, listOf("泊")),
        CounterRule("はく", CounterPrefixKind.Plain, listOf("泊")),
        CounterRule("ぴん", CounterPrefixKind.HandakuonSan, listOf("品")),
        CounterRule("にん", CounterPrefixKind.Nin, listOf("人")),
        CounterRule("ねん", CounterPrefixKind.Nen, listOf("年")),
        CounterRule("がつ", CounterPrefixKind.Month, listOf("月")),
        CounterRule("こ", CounterPrefixKind.SokuonOrPlain, listOf("個")),
        CounterRule("ぽ", CounterPrefixKind.HandakuonSan, listOf("歩")),
        CounterRule("ぱ", CounterPrefixKind.Sokuon, listOf("羽")),
        CounterRule("ば", CounterPrefixKind.Rendaku3, listOf("羽")),
        CounterRule("じ", CounterPrefixKind.Hour, listOf("時")),
        CounterRule("い", CounterPrefixKind.Plain, listOf("位")),
    )

    private val WAGO_DAYS = listOf(
        "ついたち" to 1L,
        "ふつか" to 2L,
        "みっか" to 3L,
        "よっか" to 4L,
        "いつか" to 5L,
        "むいか" to 6L,
        "なのか" to 7L,
        "ようか" to 8L,
        "ここのか" to 9L,
        "とおか" to 10L,
        "とうか" to 10L,
        "じゅうよっか" to 14L,
        "はつか" to 20L,
        "にじゅうよっか" to 24L,
    )

    private val WAGO_TSU = listOf(
        Triple("ひとつ", "一つ", "1つ"),
        Triple("ふたつ", "二つ", "2つ"),
        Triple("みっつ", "3つ", "三つ"),
        Triple("よっつ", "4つ", "四つ"),
        Triple("いつつ", "5つ", "五つ"),
        Triple("むっつ", "6つ", "六つ"),
        Triple("ななつ", "7つ", "七つ"),
        Triple("やっつ", "8つ", "八つ"),
        Triple("ここのつ", "9つ", "九つ"),
    )

    fun parseKanaNumeralCounter(reading: String): List<Candidate>? {
        if (reading.length < 2) return null
        for ((rd, firstSf, secondSf) in WAGO_TSU) {
            if (reading == rd) {
                return listOf(
                    Candidate(firstSf, Candidate.MAX_DICT_PRIORITY),
                    Candidate(secondSf, (Candidate.MAX_DICT_PRIORITY - 150L).coerceAtLeast(0L)),
                    Candidate(rd, (Candidate.MAX_DICT_PRIORITY - 300L).coerceAtLeast(0L)),
                )
            }
        }
        for ((dayRd, dayVal) in WAGO_DAYS) {
            if (reading == dayRd && (dayVal == 14L || dayVal == 24L)) {
                val dKanji = toKanjiNumeral(dayVal)
                return listOf(
                    Candidate("${dayVal}日", Candidate.MAX_DICT_PRIORITY),
                    Candidate(
                        "${dKanji}日",
                        (Candidate.MAX_DICT_PRIORITY - 200L).coerceAtLeast(0L),
                    ),
                )
            }
            if (reading.endsWith(dayRd)) {
                val monthPart = reading.substring(0, reading.length - dayRd.length)
                if (monthPart.endsWith("がつ")) {
                    val monthPrefix = monthPart.substring(0, monthPart.length - 2)
                    val mVal = parseCounterPrefix(monthPrefix, CounterPrefixKind.Month)
                    if (mVal != null) {
                        val mKanji = toKanjiNumeral(mVal)
                        val dKanji = toKanjiNumeral(dayVal)
                        return listOf(
                            Candidate("${mVal}月${dayVal}日", Candidate.MAX_DICT_PRIORITY),
                            Candidate(
                                "${mKanji}月${dKanji}日",
                                (Candidate.MAX_DICT_PRIORITY - 200L).coerceAtLeast(0L),
                            ),
                        )
                    }
                }
            }
        }
        for (rule in COUNTER_RULES) {
            if (!reading.endsWith(rule.suffix)) continue
            val prefix = reading.substring(0, reading.length - rule.suffix.length)
            val v = parseCounterPrefix(prefix, rule.kind) ?: continue
            val mod10 = v % 10L
            if ((rule.suffix == "ふん" || rule.suffix == "ふんかん") && mod10 in setOf(0L, 1L, 3L, 4L, 6L, 8L)) continue
            if ((rule.suffix == "ほん" || rule.suffix == "ひき" || rule.suffix == "はい" || rule.suffix == "はく") &&
                mod10 in setOf(0L, 1L, 3L, 6L, 8L)
            ) continue
            if (rule.suffix == "ぱ" && mod10 !in setOf(0L, 6L, 8L)) continue
            val arabic = v.toString()
            val kanji = toKanjiNumeral(v)
            val out = ArrayList<Candidate>(rule.counters.size + 1)
            for ((idx, ctr) in rule.counters.withIndex()) {
                val pri = (Candidate.MAX_DICT_PRIORITY - idx.toLong() * 100L).coerceAtLeast(0L)
                out.add(Candidate("$arabic$ctr", pri))
            }
            out.add(Candidate("$kanji${rule.counters[0]}", (Candidate.MAX_DICT_PRIORITY - 200L).coerceAtLeast(0L)))
            return out
        }
        return null
    }

    private fun isJuuHeavyBetweenDigits(segs: List<ConversionSegment>, idx: Int): Boolean {
        if (idx == 0 || idx + 1 >= segs.size) return false
        if (segs[idx].reading != "じゅう" || segs[idx].role.base != BaseRole.Counter) {
            return false
        }
        val prev = parseSegNumToken(segs[idx - 1])
        val next = parseSegNumToken(segs[idx + 1])
        return prev is NumToken.Digit && prev.value in 1L..9L &&
            next is NumToken.Digit && next.value in 1L..9L
    }

    private fun isCounterAfterSokuon(nextSeg: ConversionSegment): Boolean {
        val nextSurf = nextSeg.topSurface
        return nextSeg.role.base == BaseRole.Counter ||
            nextSurf in setOf(
                "曲", "個", "回", "本", "冊", "枚", "件", "社", "杯", "発",
                "周", "階", "歳", "才", "ヶ月", "か月", "週間", "分", "秒",
                "分間", "時間", "秒間", "年間", "日間", "ヶ月間", "か月間",
                "点", "軒", "台", "頭", "匹", "羽", "着", "足", "組", "通",
                "票", "勝", "敗", "章", "巻", "話", "期", "級", "段",
                "チャンネル", "ch",
            ) || (nextSeg.reading in setOf("ぷん", "ぷんかん", "ふん", "ふんかん") &&
                nextSeg.candidates.any { it.surface == "分" || it.surface == "分間" })
    }

    private fun isSokuonTenBeforeCounter(segs: List<ConversionSegment>, idx: Int): Boolean {
        if (idx + 1 >= segs.size) return false
        return segs[idx].reading in setOf("じゅっ", "じっ") && isCounterAfterSokuon(segs[idx + 1])
    }

    private fun isMonthSeg(seg: ConversionSegment): Boolean {
        val top = seg.topSurface
        if (top == "月") return true
        if (!top.endsWith("月")) return false
        val first = top.firstOrNull() ?: return false
        return first in '0'..'9' || first in "一二三四五六七八九十"
    }

    private fun isMonthCtx(out: List<ConversionSegment>): Boolean {
        if (out.lastOrNull()?.let { isMonthSeg(it) } == true) return true
        if (out.size >= 2 && out.last().topSurface == "/") {
            val m = parseSurfaceArabic(out[out.size - 2].topSurface)
            if (m != null && m in 1L..12L) return true
        }
        if (out.size >= 2 && out.last().topSurface in setOf("から", "〜", "～", "-", "−", "ー")) {
            val prevSurf = out[out.size - 2].topSurface
            val first = prevSurf.firstOrNull()
            if (prevSurf.endsWith("日") && first != null &&
                (first in '0'..'9' || first in "一二三四五六七八九十")
            ) {
                return true
            }
        }
        return false
    }

    private fun isAfterHyphenNum(out: List<ConversionSegment>): Boolean {
        if (out.size < 2) return false
        val lastSurf = out.last().topSurface
        if (lastSurf !in setOf("-", "−", "/", ":", "：")) return false
        val prevCh = out[out.size - 2].topSurface.lastOrNull() ?: return false
        return prevCh in '0'..'9' || prevCh in '０'..'９'
    }

    private fun isAfterDecimalPoint(out: List<ConversionSegment>): Boolean {
        if (out.size < 2) return false
        val lastSurf = out.last().topSurface
        if (lastSurf != "." && lastSurf != "．") return false
        val prevCh = out[out.size - 2].topSurface.lastOrNull() ?: return false
        return prevCh in '0'..'9' || prevCh in '０'..'９'
    }

    private fun singleDigitFromReading(reading: String): String? = when (reading) {
        "ぜろ", "れい" -> "0"
        "いち" -> "1"
        "に" -> "2"
        "さん" -> "3"
        "よん", "し" -> "4"
        "ご" -> "5"
        "ろく" -> "6"
        "なな", "しち" -> "7"
        "はち" -> "8"
        "きゅう", "く" -> "9"
        else -> null
    }

    private fun normalizeResult(res: ConversionResult) {
        val segs = res.segments
        val n = segs.size
        if (n == 0) return

        val out = ArrayList<ConversionSegment>(n)
        var i = 0
        while (i < n) {
            if (isAfterDecimalPoint(out) &&
                (segs[i].candidates.firstOrNull()?.priority ?: 0L) <= Candidate.MAX_DICT_PRIORITY
            ) {
                val digit = singleDigitFromReading(segs[i].reading)
                if (digit != null) {
                    val seg = segs[i].deepCopy()
                    val alreadyAsciiDigits = seg.candidates.firstOrNull()?.surface?.let { s ->
                        s.isNotEmpty() && s.all { it in '0'..'9' }
                    } == true
                    if (!alreadyAsciiDigits) {
                        val topPrio = seg.candidates.firstOrNull()?.priority ?: Candidate.MAX_DICT_PRIORITY
                        val reordered = ArrayList<Candidate>(seg.candidates.size + 1)
                        reordered.add(Candidate(digit, topPrio))
                        for (c in seg.candidates) {
                            if (c.surface != digit) {
                                reordered.add(Candidate(c.surface, maxOf(0L, c.priority - 400L)))
                            }
                        }
                        for (k in seg.candidateRoles.keys.toList()) {
                            seg.candidateRoles[k] = seg.candidateRoles[k]!! and RoleFlag.ATTR_PREFER_KANA.inv()
                        }
                        val numRole = RoleFlag.of(BaseRole.Numeral).raw
                        seg.role = RoleFlag.of(BaseRole.Numeral)
                        seg.candidateRoles[digit] = numRole
                        seg.candidates.clear()
                        seg.candidates.addAll(reordered)
                    }
                    out.add(seg)
                    i++
                    continue
                }
            }
            if (i + 2 < n &&
                segs[i].reading == "な" &&
                segs[i + 1].reading == "の" &&
                (segs[i + 2].reading == "かめ" || segs[i + 2].reading == "かかん")
            ) {
                val isKan = segs[i + 2].reading == "かかん"
                val rd = if (isKan) "なのかかん" else "なのかめ"
                val arabicDay = if (isKan) "7日間" else "7日目"
                val kanjiDay = if (isKan) "七日間" else "七日目"
                val seg = segs[i]
                val numRole = RoleFlag.of(BaseRole.Numeral).raw
                out.add(
                    ConversionSegment(
                        reading = rd,
                        role = RoleFlag.of(BaseRole.Numeral),
                        emitCost = seg.emitCost,
                        connCost = seg.connCost,
                        candidates = mutableListOf(
                            Candidate(arabicDay, Candidate.MAX_DICT_PRIORITY),
                            Candidate(kanjiDay, Candidate.MAX_DICT_PRIORITY - 200L),
                        ),
                        candidateRoles = hashMapOf(arabicDay to numRole, kanjiDay to numRole),
                        isUnk = false,
                    )
                )
                i += 3
                continue
            }
            if (i + 1 < n && (segs[i + 1].reading == "かめ" || segs[i + 1].reading == "かかん")) {
                val isKan = segs[i + 1].reading == "かかん"
                val split2Suf = when (segs[i].reading) {
                    "ふつ" -> if (isKan) Triple("ふつかかん", "2日間", "二日間") else Triple("ふつかめ", "2日目", "二日目")
                    "みっ" -> if (isKan) Triple("みっかかん", "3日間", "三日間") else Triple("みっかめ", "3日目", "三日目")
                    "よっ" -> if (isKan) Triple("よっかかん", "4日間", "四日間") else Triple("よっかめ", "4日目", "四日目")
                    "いつ" -> if (isKan) Triple("いつかかん", "5日間", "五日間") else Triple("いつかめ", "5日目", "五日目")
                    "むい" -> if (isKan) Triple("むいかかん", "6日間", "六日間") else Triple("むいかめ", "6日目", "六日目")
                    "なの" -> if (isKan) Triple("なのかかん", "7日間", "七日間") else Triple("なのかめ", "7日目", "七日目")
                    "よう" -> if (isKan) Triple("ようかかん", "8日間", "八日間") else Triple("ようかめ", "8日目", "八日目")
                    "ここの" -> if (isKan) Triple("ここのかかん", "9日間", "九日間") else Triple("ここのかめ", "9日目", "九日目")
                    "とお" -> if (isKan) Triple("とおかかん", "10日間", "十日間") else Triple("とおかめ", "10日目", "十日目")
                    "はつ" -> if (isKan) Triple("はつかかん", "20日間", "二十日間") else Triple("はつかめ", "20日目", "二十日目")
                    else -> null
                }
                if (split2Suf != null) {
                    val (rd, arabicDay, kanjiDay) = split2Suf
                    val seg = segs[i]
                    val numRole = RoleFlag.of(BaseRole.Numeral).raw
                    out.add(
                        ConversionSegment(
                            reading = rd,
                            role = RoleFlag.of(BaseRole.Numeral),
                            emitCost = seg.emitCost,
                            connCost = seg.connCost,
                            candidates = mutableListOf(
                                Candidate(arabicDay, Candidate.MAX_DICT_PRIORITY),
                                Candidate(kanjiDay, Candidate.MAX_DICT_PRIORITY - 200L),
                            ),
                            candidateRoles = hashMapOf(arabicDay to numRole, kanjiDay to numRole),
                            isUnk = false,
                        )
                    )
                    i += 2
                    continue
                }
            }
            val tsuitachiStandalone = i + 1 < n &&
                segs[i].reading == "つい" &&
                segs[i + 1].reading == "たち" &&
                segs.getOrNull(i + 2)?.role?.base.let { b ->
                    b == null || b in setOf(
                        BaseRole.Numeral,
                        BaseRole.CaseParticle,
                        BaseRole.TopicParticle,
                        BaseRole.Symbol,
                    )
                }
            if ((isMonthCtx(out) || tsuitachiStandalone) && i + 1 < n) {
                val split2 = if (segs[i].reading == "つい" && segs[i + 1].reading == "たち") {
                    Triple("ついたち", "1日", "一日")
                } else if (segs[i + 1].reading == "か") {
                    when (segs[i].reading) {
                        "ふつ" -> Triple("ふつか", "2日", "二日")
                        "みっ" -> Triple("みっか", "3日", "三日")
                        "よっ" -> Triple("よっか", "4日", "四日")
                        "いつ" -> Triple("いつか", "5日", "五日")
                        "むい" -> Triple("むいか", "6日", "六日")
                        "なの" -> Triple("なのか", "7日", "七日")
                        "よう" -> Triple("ようか", "8日", "八日")
                        "ここの" -> Triple("ここのか", "9日", "九日")
                        "とお" -> Triple("とおか", "10日", "十日")
                        "はつ" -> Triple("はつか", "20日", "二十日")
                        else -> null
                    }
                } else {
                    null
                }
                if (split2 != null) {
                    val (rd, arabicDay, kanjiDay) = split2
                    val seg = segs[i]
                    val numRole = RoleFlag.of(BaseRole.Numeral).raw
                    out.add(
                        ConversionSegment(
                            reading = rd,
                            role = RoleFlag.of(BaseRole.Numeral),
                            emitCost = seg.emitCost,
                            connCost = seg.connCost,
                            candidates = mutableListOf(
                                Candidate(arabicDay, Candidate.MAX_DICT_PRIORITY),
                                Candidate(kanjiDay, Candidate.MAX_DICT_PRIORITY - 200L),
                            ),
                            candidateRoles = hashMapOf(arabicDay to numRole, kanjiDay to numRole),
                            isUnk = false,
                        )
                    )
                    i += 2
                    continue
                }
            }
            val firstTok = parseSegNumToken(segs[i]) ?: if (
                isAfterHyphenNum(out) &&
                segs[i].reading == "に" &&
                i + 1 < n &&
                parseSegNumToken(segs[i + 1]) != null
            ) {
                NumToken.Digit(2L)
            } else {
                null
            }
            if (firstTok != null) {
                val start = i
                val tokens = ArrayList<NumToken>()
                tokens.add(firstTok)
                i++
                while (i < n) {
                    val tok = parseSegNumToken(segs[i])
                    if (tok != null) {
                        tokens.add(tok)
                        i++
                    } else if (isJuuHeavyBetweenDigits(segs, i) || isSokuonTenBeforeCounter(segs, i)) {
                        tokens.add(NumToken.SmallUnit(10))
                        i++
                    } else {
                        break
                    }
                }

                val runLen = i - start
                val afterDecimalPoint = out.lastOrNull()?.topSurface == "."
                val allDigits = tokens.all { it is NumToken.Digit }
                val isAmbiguousTwoDigitNi = allDigits &&
                    runLen == 2 &&
                    segs[start + 1].reading == "に" &&
                    (tokens.firstOrNull() as? NumToken.Digit)?.value != 0L &&
                    out.lastOrNull()?.topSurface !in setOf(":", "：", "-", "−", "ー", "/", ".", "．") &&
                    segs.getOrNull(i)?.let { nx ->
                        nx.role.base in setOf(BaseRole.Counter, BaseRole.Numeral) ||
                            nx.topSurface in setOf(":", "：", "-", "−", "ー", "/", ".", "．")
                    } != true
                val startsWithParticleNi = allDigits &&
                    segs[start].reading == "に" &&
                    out.lastOrNull()?.role?.base in setOf(
                        BaseRole.Noun,
                        BaseRole.SahenNoun,
                        BaseRole.TempNoun,
                        BaseRole.Counter,
                        BaseRole.Suffix,
                        BaseRole.Place,
                        BaseRole.Proper,
                    )
                val mergedVal = if (!afterDecimalPoint && !isAmbiguousTwoDigitNi && !startsWithParticleNi && runLen >= 2) {
                    evalNumTokens(tokens)
                } else {
                    null
                }
                if (mergedVal != null) {
                    val firstSeg = segs[start]
                    val mergedReading = StringBuilder()
                    var emitSum = 0L
                    for (k in start until i) {
                        mergedReading.append(segs[k].reading)
                        emitSum += segs[k].emitCost.toLong()
                    }
                    val cands = if (allDigits && (tokens.firstOrNull() as? NumToken.Digit)?.value == 0L) {
                        val padded = buildString(tokens.size) {
                            for (t in tokens) {
                                if (t is NumToken.Digit) append(('0'.code + t.value.toInt()).toChar())
                            }
                        }
                        mutableListOf(Candidate(padded, Candidate.MAX_DICT_PRIORITY))
                    } else {
                        formatNumeralCandidates(mergedVal).toMutableList()
                    }
                    val numRole = RoleFlag.of(BaseRole.Numeral).raw
                    val candRoles = HashMap<String, Int>(cands.size * 2)
                    for (c in cands) {
                        candRoles[c.surface] = numRole
                    }
                    out.add(
                        ConversionSegment(
                            reading = mergedReading.toString(),
                            role = RoleFlag.of(BaseRole.Numeral),
                            emitCost = emitSum.coerceIn(Int.MIN_VALUE.toLong(), Int.MAX_VALUE.toLong()).toInt(),
                            connCost = firstSeg.connCost,
                            candidates = cands,
                            candidateRoles = candRoles,
                            isUnk = false,
                        )
                    )
                    continue
                }

                for (idx in start until i) {
                    val seg = segs[idx].deepCopy()
                    if (runLen == 1 &&
                        idx + 1 < n &&
                        (seg.candidates.firstOrNull()?.priority ?: 0L) <= Candidate.MAX_DICT_PRIORITY
                    ) {
                        val singleVal = evalNumTokens(tokens)
                        if (singleVal != null) {
                            val nextSeg = segs[idx + 1]
                            val nextSurf = nextSeg.topSurface
                            val isCounterNext = nextSeg.role.base == BaseRole.Counter ||
                                nextSurf in setOf(
                                    "年", "月", "日", "時", "分", "秒", "歳", "才", "人", "円",
                                    "倍", "回", "個", "点", "番", "位", "件", "社", "名",
                                    "巻", "話", "章", "期", "条", "号", "割", "％", "%",
                                    "代", "台", "℃", "メートル", "キロ", "パーセント",
                                    "分間", "時間", "秒間", "年間", "日間", "週間",
                                    "ヶ月", "か月", "ヶ月間", "か月間", "試合", "種類",
                                )
                            val isIdiomaticKanji = (singleVal == 1L && nextSurf in setOf("番", "度", "時", "部", "方", "つ", "人")) ||
                                (singleVal == 2L && nextSurf in setOf("度", "つ", "人"))
                            if (isCounterNext && !isIdiomaticKanji) {
                                val firstSurf = seg.candidates.firstOrNull()?.surface
                                val alreadyFormattedDigits = !firstSurf.isNullOrEmpty() &&
                                    (firstSurf.all { it in '0'..'9' } ||
                                        firstSurf in setOf("万", "億", "兆") ||
                                        (firstSurf[0] in '0'..'9' &&
                                            firstSurf.all { it in '0'..'9' || it == '万' || it == '億' || it == '兆' }))
                                val arabic = singleVal.toString()
                                if (!alreadyFormattedDigits && firstSurf != arabic) {
                                    val topPrio = seg.candidates.firstOrNull()?.priority ?: Candidate.MAX_DICT_PRIORITY
                                    seg.candidates.removeAll { it.surface == arabic }
                                    for (k in seg.candidates.indices) {
                                        val c = seg.candidates[k]
                                        seg.candidates[k] = Candidate(c.surface, (c.priority - 400L).coerceAtLeast(0L))
                                    }
                                    for (key in seg.candidateRoles.keys.toList()) {
                                        val rf = seg.candidateRoles[key] ?: continue
                                        seg.candidateRoles[key] = rf and RoleFlag.ATTR_PREFER_KANA.inv()
                                    }
                                    seg.candidateRoles[arabic] = RoleFlag.of(BaseRole.Numeral).raw
                                    seg.candidates.add(0, Candidate(arabic, topPrio))
                                }
                            }
                        }
                    }
                    out.add(seg)
                }
            } else {
                val seg = segs[i].deepCopy()
                if ((seg.reading.startsWith("じゅっ") || seg.reading.startsWith("じっ")) &&
                    ((seg.topSurface.startsWith("10") && seg.topSurface.length > 2) ||
                        seg.reading == "じっさい" || seg.reading == "じゅっさい") &&
                    out.isNotEmpty()
                ) {
                    val prev = out.last()
                    val digit: Long? = when (prev.reading) {
                        "に" -> {
                            val prevPrevOk = if (out.size < 2) {
                                true
                            } else {
                                val pp = out[out.size - 2]
                                val ppBase = pp.role.base
                                ppBase.isParticle ||
                                    ppBase == BaseRole.Symbol ||
                                    ppBase == BaseRole.Numeral ||
                                    ppBase == BaseRole.Counter ||
                                    pp.topSurface in setOf(
                                        "(", "（", "「", "『", "、", "。", ":", "：",
                                        "〜", "～", "-", "約", "時", "月", "日",
                                    )
                            }
                            if (prevPrevOk) 2L else null
                        }
                        "さん" -> 3L
                        "よん" -> 4L
                        "ご" -> 5L
                        "ろく" -> 6L
                        "なな" -> 7L
                        "はち" -> 8L
                        "きゅう" -> 9L
                        else -> null
                    }
                    if (digit != null) {
                        val prevSeg = out.removeAt(out.size - 1)
                        val mergedVal = digit * 10L
                        val arabicPrefix = mergedVal.toString()
                        val kanjiPrefix = toKanjiNumeral(mergedVal)
                        val ctrRole = RoleFlag.of(BaseRole.Counter).raw
                        val newCands = ArrayList<Candidate>(seg.candidates.size)
                        val newRoles = HashMap<String, Int>(seg.candidates.size * 2)
                        if (seg.reading == "じっさい" || seg.reading == "じゅっさい") {
                            val aAge = "${arabicPrefix}歳"
                            val kAge = "${kanjiPrefix}歳"
                            newRoles[aAge] = ctrRole
                            newRoles[kAge] = ctrRole
                            newCands.add(Candidate(aAge, Candidate.MAX_DICT_PRIORITY))
                            newCands.add(Candidate(kAge, Candidate.MAX_DICT_PRIORITY - 200L))
                        } else {
                            for (c in seg.candidates) {
                                if (c.surface.startsWith("10") && c.surface.length > 2) {
                                    val ns = "$arabicPrefix${c.surface.substring(2)}"
                                    newRoles[ns] = ctrRole
                                    newCands.add(Candidate(ns, c.priority))
                                } else if (c.surface.startsWith("十") && c.surface.length > 1) {
                                    val ns = "$kanjiPrefix${c.surface.substring(1)}"
                                    newRoles[ns] = ctrRole
                                    newCands.add(Candidate(ns, c.priority))
                                }
                            }
                        }
                        if (newCands.isNotEmpty()) {
                            out.add(
                                ConversionSegment(
                                    reading = prevSeg.reading + seg.reading,
                                    role = RoleFlag.of(BaseRole.Counter),
                                    emitCost = (prevSeg.emitCost.toLong() + seg.emitCost.toLong())
                                        .coerceIn(Int.MIN_VALUE.toLong(), Int.MAX_VALUE.toLong()).toInt(),
                                    connCost = prevSeg.connCost,
                                    candidates = newCands,
                                    candidateRoles = newRoles,
                                    isUnk = false,
                                )
                            )
                            i++
                            continue
                        } else {
                            out.add(prevSeg)
                        }
                    }
                }
                val nextIsDecimalDigit = i + 1 < n && (
                    parseSegNumToken(segs[i + 1]) != null ||
                        (singleDigitFromReading(segs[i + 1].reading) != null &&
                            segs.getOrNull(i + 2)?.let { n2 ->
                                n2.role.base in setOf(BaseRole.Counter, BaseRole.Numeral, BaseRole.Symbol) ||
                                    isCounterAfterSokuon(n2) ||
                                    n2.topSurface in setOf(
                                        "ミリメートル", "センチメートル", "キロメートル",
                                        "ミリ", "センチ", "キロ", "メートル", "グラム",
                                        "パーセント", "%", "％", "℃", "倍",
                                    )
                            } != false)
                    )
                if (seg.reading == "てん" &&
                    nextIsDecimalDigit &&
                    out.lastOrNull()?.role?.base == BaseRole.Numeral &&
                    (seg.candidates.firstOrNull()?.priority ?: 0L) <= Candidate.MAX_DICT_PRIORITY
                ) {
                    val reordered = ArrayList<Candidate>(seg.candidates.size + 1)
                    reordered.add(Candidate(".", Candidate.MAX_DICT_PRIORITY))
                    for (c in seg.candidates) {
                        if (c.surface != ".") {
                            reordered.add(
                                Candidate(c.surface, minOf(c.priority, Candidate.MAX_DICT_PRIORITY - 800L))
                            )
                        }
                    }
                    val symRole = RoleFlag.of(BaseRole.Symbol).raw
                    seg.role = RoleFlag.of(BaseRole.Symbol)
                    seg.candidateRoles["."] = symRole
                    seg.candidates.clear()
                    seg.candidates.addAll(reordered)
                }
                if (i + 1 < n &&
                    (seg.candidates.firstOrNull()?.priority ?: 0L) <= Candidate.MAX_DICT_PRIORITY
                ) {
                    val nextSeg = segs[i + 1]
                    val nextSurf = nextSeg.topSurface
                    val isCounterNext = isCounterAfterSokuon(nextSeg)
                    val promoted = when {
                        seg.reading == "く" && nextSurf == "月" -> "9" to "九"
                        seg.reading == "し" && nextSurf == "月" -> "4" to "四"
                        seg.reading == "しち" && nextSurf == "月" -> "7" to "七"
                        seg.reading == "よっ" && nextSurf == "日" -> "4" to "四"
                        nextSurf in setOf("%", "％", "℃", "パーセント") -> when (seg.reading) {
                            "ぜろ", "れい" -> "0" to "〇"
                            "いち", "いっ" -> "1" to "一"
                            "に" -> "2" to "二"
                            "さん" -> "3" to "三"
                            "よん" -> "4" to "四"
                            "ご" -> "5" to "五"
                            "ろく", "ろっ" -> "6" to "六"
                            "なな" -> "7" to "七"
                            "はち", "はっ" -> "8" to "八"
                            "きゅう" -> "9" to "九"
                            "じゅう", "じゅっ", "じっ" -> "10" to "十"
                            else -> null
                        }
                        isCounterNext && seg.reading == "いっ" -> "1" to "一"
                        isCounterNext && seg.reading == "ろっ" -> "6" to "六"
                        isCounterNext && seg.reading == "はっ" -> "8" to "八"
                        isCounterNext && seg.reading in setOf("じゅっ", "じっ") -> "10" to "十"
                        else -> null
                    }
                    if (promoted != null) {
                        val (arabic, kanji) = promoted
                        val reordered = ArrayList<Candidate>(seg.candidates.size + 2)
                        reordered.add(Candidate(arabic, Candidate.MAX_DICT_PRIORITY))
                        reordered.add(Candidate(kanji, Candidate.MAX_DICT_PRIORITY - 200L))
                        for (c in seg.candidates) {
                            if (c.surface != arabic && c.surface != kanji) {
                                reordered.add(
                                    Candidate(c.surface, minOf(c.priority, Candidate.MAX_DICT_PRIORITY - 400L))
                                )
                            }
                        }
                        for (key in seg.candidateRoles.keys.toList()) {
                            val rf = seg.candidateRoles[key] ?: continue
                            seg.candidateRoles[key] = rf and RoleFlag.ATTR_PREFER_KANA.inv()
                        }
                        val numRole = RoleFlag.of(BaseRole.Numeral).raw
                        seg.role = RoleFlag.of(BaseRole.Numeral)
                        seg.candidateRoles[arabic] = numRole
                        seg.candidateRoles[kanji] = numRole
                        seg.candidates.clear()
                        seg.candidates.addAll(reordered)
                    }
                }
                val prevIsMonth = isMonthCtx(out)
                if (prevIsMonth &&
                    i + 2 < n &&
                    segs[i + 1].reading == "の" &&
                    segs[i + 2].reading == "か" &&
                    seg.reading in setOf("な", "ここ")
                ) {
                    val (rd, arabicDay, kanjiDay) = if (seg.reading == "な") {
                        Triple("なのか", "7日", "七日")
                    } else {
                        Triple("ここのか", "9日", "九日")
                    }
                    val numRole = RoleFlag.of(BaseRole.Numeral).raw
                    out.add(
                        ConversionSegment(
                            reading = rd,
                            role = RoleFlag.of(BaseRole.Numeral),
                            emitCost = seg.emitCost,
                            connCost = seg.connCost,
                            candidates = mutableListOf(
                                Candidate(arabicDay, Candidate.MAX_DICT_PRIORITY),
                                Candidate(kanjiDay, Candidate.MAX_DICT_PRIORITY - 200L),
                            ),
                            candidateRoles = hashMapOf(arabicDay to numRole, kanjiDay to numRole),
                            isUnk = false,
                        )
                    )
                    i += 3
                    continue
                }
                if (prevIsMonth && i + 1 < n && segs[i + 1].reading == "か") {
                    val split2 = when (seg.reading) {
                        "ふつ" -> Triple("ふつか", "2日", "二日")
                        "みっ" -> Triple("みっか", "3日", "三日")
                        "よっ" -> Triple("よっか", "4日", "四日")
                        "いつ" -> Triple("いつか", "5日", "五日")
                        "むい" -> Triple("むいか", "6日", "六日")
                        "なの" -> Triple("なのか", "7日", "七日")
                        "よう" -> Triple("ようか", "8日", "八日")
                        "ここの" -> Triple("ここのか", "9日", "九日")
                        "とお" -> Triple("とおか", "10日", "十日")
                        "はつ" -> Triple("はつか", "20日", "二十日")
                        else -> null
                    }
                    if (split2 != null) {
                        val (rd, arabicDay, kanjiDay) = split2
                        val numRole = RoleFlag.of(BaseRole.Numeral).raw
                        out.add(
                            ConversionSegment(
                                reading = rd,
                                role = RoleFlag.of(BaseRole.Numeral),
                                emitCost = seg.emitCost,
                                connCost = seg.connCost,
                                candidates = mutableListOf(
                                    Candidate(arabicDay, Candidate.MAX_DICT_PRIORITY),
                                    Candidate(kanjiDay, Candidate.MAX_DICT_PRIORITY - 200L),
                                ),
                                candidateRoles = hashMapOf(arabicDay to numRole, kanjiDay to numRole),
                                isUnk = false,
                            )
                        )
                        i += 2
                        continue
                    }
                }
                if (i + 1 < n &&
                    out.lastOrNull()?.topSurface in setOf("(", "（") &&
                    segs[i + 1].topSurface in setOf(")", "）") &&
                    (seg.candidates.firstOrNull()?.priority ?: 0L) <= Candidate.MAX_DICT_PRIORITY
                ) {
                    val wd = when (seg.reading) {
                        "げつ" -> "月"
                        "か" -> "火"
                        "すい" -> "水"
                        "もく", "き" -> "木"
                        "きん" -> "金"
                        "ど" -> "土"
                        "にち" -> "日"
                        "わら" -> "笑"
                        "れい" -> "例"
                        else -> null
                    }
                    if (wd != null) {
                        val reordered = ArrayList<Candidate>(seg.candidates.size + 1)
                        reordered.add(Candidate(wd, Candidate.MAX_DICT_PRIORITY))
                        for (c in seg.candidates) {
                            if (c.surface != wd) {
                                reordered.add(
                                    Candidate(c.surface, minOf(c.priority, Candidate.MAX_DICT_PRIORITY - 800L))
                                )
                            }
                        }
                        val tempRole = RoleFlag.of(BaseRole.TempNoun).raw
                        seg.role = RoleFlag.of(BaseRole.TempNoun)
                        seg.candidateRoles[wd] = tempRole
                        seg.candidates.clear()
                        seg.candidates.addAll(reordered)
                    }
                }
                val nextIsDayRel = i + 1 < n &&
                    seg.reading != "いつか" &&
                    segs[i + 1].reading in setOf("ご", "まえ", "かん", "め")
                if ((prevIsMonth || seg.reading == "ついたち" || nextIsDayRel) &&
                    (seg.candidates.firstOrNull()?.priority ?: 0L) <= Candidate.MAX_DICT_PRIORITY
                ) {
                    val wagoDay = when (seg.reading) {
                        "ついたち" -> "1日" to "一日"
                        "ふつか" -> "2日" to "二日"
                        "みっか" -> "3日" to "三日"
                        "よっか" -> "4日" to "四日"
                        "いつか" -> "5日" to "五日"
                        "むいか" -> "6日" to "六日"
                        "なのか" -> "7日" to "七日"
                        "ようか" -> "8日" to "八日"
                        "ここのか" -> "9日" to "九日"
                        "とおか", "とうか" -> "10日" to "十日"
                        "じゅうよっか" -> "14日" to "十四日"
                        "はつか" -> "20日" to "二十日"
                        "にじゅうよっか" -> "24日" to "二十四日"
                        else -> null
                    }
                    if (wagoDay != null) {
                        val (arabicDay, kanjiDay) = wagoDay
                        val reordered = ArrayList<Candidate>(seg.candidates.size + 2)
                        reordered.add(Candidate(arabicDay, Candidate.MAX_DICT_PRIORITY))
                        reordered.add(Candidate(kanjiDay, Candidate.MAX_DICT_PRIORITY - 200L))
                        for (c in seg.candidates) {
                            if (c.surface != arabicDay && c.surface != kanjiDay) {
                                reordered.add(
                                    Candidate(c.surface, minOf(c.priority, Candidate.MAX_DICT_PRIORITY - 400L))
                                )
                            }
                        }
                        for (key in seg.candidateRoles.keys.toList()) {
                            val rf = seg.candidateRoles[key] ?: continue
                            seg.candidateRoles[key] = rf and RoleFlag.ATTR_PREFER_KANA.inv()
                        }
                        val numRole = RoleFlag.of(BaseRole.Numeral).raw
                        seg.role = RoleFlag.of(BaseRole.Numeral)
                        seg.candidateRoles[arabicDay] = numRole
                        seg.candidateRoles[kanjiDay] = numRole
                        seg.candidates.clear()
                        seg.candidates.addAll(reordered)
                    }
                }
                out.add(seg)
                i++
            }
        }

        res.segments.clear()
        res.segments.addAll(out)
    }

    fun normalizeNumeralResults(results: MutableList<ConversionResult>) {
        for (res in results) {
            normalizeResult(res)
        }
    }
}
