package ime.engine

import ime.segmenter.BilstmSegmenter
import java.io.Closeable
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong

/**
 * 3 段階変換エンジン（スパン展開 ＋ PPMI リランキング方式 / Seg-Expand-Rerank）。
 *
 * Rust `src/span_dict.rs` の `SpanExpandEngine` を Pure Kotlin へ完全移植。
 *
 * - Stage (1): `BilstmSegmenter` (`BSEG` v2 INT8) による BMES ＋ `BaseRole`（25 クラス）同時推定
 * - Stage (2): `span_dict.db`（Schema v5）による読み単位の表記ゆれグループ展開＋動的複合数詞
 * - Stage (3): `PpmiReranker`（Mode B ハイブリッド DB）＋ `NumeralConverter` ＋ `Rewriter`
 */
class SpanExpandEngine private constructor(
    private val db: SqliteConnection,
    val maxReadingChars: Int,
    val numReadings: Int,
    val numCandidates: Int,
    var styleRules: DecoderStyleRules = DecoderStyleRules(),
    var bilstmWeight: Double = 1.0,
    var unigramWeight: Double = 0.65,
    var spanPenalty: Double = -1.2,
    var costScale: Double = 1000.0,
    var roleWeight: Double = 100.0,
    private var ppmiReranker: PpmiReranker? = null,
) : Closeable {

    private val readingUnigramCache = HashMap<String, Double>(4096)
    private val candidatesCache = HashMap<String, List<SpanCandidateRow>>(2048)

    companion object {
        const val SPAN_SCHEMA_VERSION = 5
        const val MAX_SPAN_PRIORITY = 10_000L
        const val NUM_ACTIVE_ROLES = 27
        private const val SQLITE_IN_CHUNK_SIZE = 500
        private const val MAX_LOOKUP_SPAN_CHARS = 16
        private const val MAX_READING_CACHE = 32_768
        private const val MAX_CANDS_CACHE = 8_192

        private val ALLOWED_SYMBOLS = setOf(
            '、', '。', '！', '？', '「', '」', '『', '』', '（', '）', '・',
            '【', '】', '〔', '〕', '［', '］', '〜', '：', '；', '／', '＋', '－', '％', '＆', '．', '　',
            ',', '.', '!', '?', '(', ')', '-', '/', ':', ';', '+', '=',
            '%', '&', '#', '@', '_', '~', '[', ']', '{', '}', '<', '>',
            '*', '|', '"', '\'', ' ',
        )

        fun open(
            db: SqliteConnection,
            styleRules: DecoderStyleRules = DecoderStyleRules(),
        ): SpanExpandEngine {
            val meta = HashMap<String, String>()
            db.rawQuery("SELECT key, value FROM meta").use { c ->
                while (c.moveToNext()) {
                    meta[c.getString(0)] = c.getString(1)
                }
            }
            val schemaVer = meta["schema_version"]?.toIntOrNull() ?: 0
            require(schemaVer == SPAN_SCHEMA_VERSION) {
                "Unsupported span_dict schema_version: $schemaVer (expected $SPAN_SCHEMA_VERSION)"
            }
            val maxReadingChars = meta["max_reading_chars"]?.toIntOrNull() ?: 16
            val numReadings = meta["num_readings"]?.toIntOrNull() ?: 0
            val numCandidates = meta["num_candidates"]?.toIntOrNull() ?: 0

            return SpanExpandEngine(
                db = db,
                maxReadingChars = maxReadingChars,
                numReadings = numReadings,
                numCandidates = numCandidates,
                styleRules = styleRules,
            )
        }
    }

    fun attachPpmiReranker(reranker: PpmiReranker) {
        this.ppmiReranker = reranker
    }

    fun clearCaches() {
        readingUnigramCache.clear()
        candidatesCache.clear()
        ppmiReranker?.clearCaches()
    }

    fun extractLeftContext(textBeforeCursor: String, maxTokens: Int = 4): List<String> =
        ppmiReranker?.extractLeftContext(textBeforeCursor, maxTokens) ?: emptyList()

    override fun close() {
        ppmiReranker?.close()
        db.close()
    }

    /**
     * カーソル直前の生テキスト（`InputConnection.getTextBeforeCursor` 等）から左文脈を自動抽出して変換する。
     */
    fun decodeWithTextBeforeCursor(
        segmenter: BilstmSegmenter,
        input: String,
        nBest: Int = 10,
        textBeforeCursor: String = "",
        maxContextTokens: Int = 4,
    ): List<ConversionResult> {
        val leftCtx = if (textBeforeCursor.isNotEmpty()) {
            extractLeftContext(textBeforeCursor, maxContextTokens)
        } else {
            emptyList()
        }
        return decode(segmenter, input, nBest, leftCtx)
    }

    data class DecodeProfile(
        var readingsQueryNs: Long = 0L,
        var bilstmNs: Long = 0L,
        var spanDecodeNs: Long = 0L,
        var candsQueryNs: Long = 0L,
        var expandNs: Long = 0L,
        var ppmiNs: Long = 0L,
        var rewriterNs: Long = 0L,
    )

    /**
     * Stage (1) Char-BiLSTM スパン分割 → Stage (2) 表記ゆれグループ展開 → Stage (3) PPMI リランキング → Rewriter。
     */
    fun decode(
        segmenter: BilstmSegmenter,
        input: String,
        nBest: Int = 10,
        leftContext: List<String> = emptyList(),
        profile: DecodeProfile? = null,
    ): List<ConversionResult> {
        if (nBest <= 0) return emptyList()

        val nChars = input.codePointCount(0, input.length)
        if (nChars == 0) {
            return listOf(ConversionResult(mutableListOf(), 0, 0L))
        }
        val charOffsets = IntArray(nChars + 1)
        var utf16 = 0
        for (i in 0 until nChars) {
            charOffsets[i] = utf16
            utf16 += Character.charCount(input.codePointAt(utf16))
        }
        charOffsets[nChars] = input.length

        val maxLen = maxReadingChars.coerceIn(1, MAX_LOOKUP_SPAN_CHARS)
        val uniqueSubs = HashSet<String>()
        for (start in 0 until nChars) {
            val maxEnd = min(start + maxLen, nChars)
            for (end in (start + 1)..maxEnd) {
                uniqueSubs.add(input.substring(charOffsets[start], charOffsets[end]))
            }
        }
        val subsList = uniqueSubs.toList()

        val t0 = if (profile != null) System.nanoTime() else 0L
        if (readingUnigramCache.size > MAX_READING_CACHE) readingUnigramCache.clear()
        if (candidatesCache.size > MAX_CANDS_CACHE) candidatesCache.clear()

        // 辞書に存在する読みと読みユニグラム対数確率を一括取得（キャッシュ済み読みはスキップ）
        val readingUnigram = HashMap<String, Double>(subsList.size * 2)
        val missingSubs = ArrayList<String>()
        for (sub in subsList) {
            val cached = readingUnigramCache[sub]
            if (cached != null) {
                if (!cached.isNaN()) {
                    readingUnigram[sub] = cached
                }
            } else {
                missingSubs.add(sub)
            }
        }
        var from = 0
        while (from < missingSubs.size) {
            val to = min(from + SQLITE_IN_CHUNK_SIZE, missingSubs.size)
            val chunk = missingSubs.subList(from, to)
            val placeholders = chunk.joinToString(",") { "?" }
            val sql = "SELECT reading, unigram_lp FROM span_readings WHERE reading IN ($placeholders)"
            db.rawQuery(sql, chunk.toTypedArray()).use { c ->
                while (c.moveToNext()) {
                    val rd = c.getString(0)
                    val lp = c.getDouble(1)
                    readingUnigram[rd] = lp
                    readingUnigramCache[rd] = lp
                }
            }
            for (sub in chunk) {
                // Only cache negative misses for short substrings (<= 4 chars) to avoid cache thrashing
                if (sub.length <= 4 && !readingUnigramCache.containsKey(sub)) {
                    readingUnigramCache[sub] = Double.NaN
                }
            }
            from = to
        }

        // 動的複合数詞（例: さんびゃく -> 300）および動的「数詞＋助数詞」（例: さんじゅっぷん -> 30分）を登録
        val dynamicNumerals = HashMap<String, List<Candidate>>()
        val dynamicNumeralCounters = HashMap<String, Pair<List<Candidate>, Boolean>>()
        for (sub in subsList) {
            val numVal = NumeralConverter.parseKanaCompoundNumeral(sub)
            if (numVal != null) {
                if (!readingUnigram.containsKey(sub)) {
                    readingUnigram[sub] = -9.0
                }
                dynamicNumerals[sub] = NumeralConverter.formatNumeralCandidates(numVal)
            } else {
                val ncCands = NumeralConverter.parseKanaNumeralCounter(sub)
                if (ncCands != null) {
                    val existingLp = readingUnigram[sub]
                    val preferOverDict = existingLp == null || existingLp <= -13.0
                    if (preferOverDict) {
                        val floorLp = if (sub.length >= 5) -7.0 else -9.0
                        if (existingLp == null || existingLp < floorLp) {
                            readingUnigram[sub] = floorLp
                        }
                    }
                    dynamicNumeralCounters[sub] = ncCands to preferOverDict
                }
            }
        }

        // 句読点・括弧・ASCII 記号等の 1 文字記号、連続 ASCII 数字、および連続 ASCII 英字をそのまま許容
        val symbolChars = HashSet<String>()
        val asciiNumerals = HashSet<String>()
        val asciiWords = HashSet<String>()
        var ci = 0
        while (ci < nChars) {
            val cp = input.codePointAt(charOffsets[ci])
            if (cp in '0'.code..'9'.code) {
                val startCi = ci
                while (ci < nChars && input.codePointAt(charOffsets[ci]) in '0'.code..'9'.code) {
                    ci++
                }
                val s = input.substring(charOffsets[startCi], charOffsets[ci])
                if (!readingUnigram.containsKey(s)) {
                    readingUnigram[s] = -3.5
                }
                asciiNumerals.add(s)
                continue
            }
            if (cp in 'A'.code..'Z'.code || cp in 'a'.code..'z'.code) {
                val startCi = ci
                while (ci < nChars) {
                    val c2 = input.codePointAt(charOffsets[ci])
                    if (c2 in 'A'.code..'Z'.code || c2 in 'a'.code..'z'.code) ci++ else break
                }
                val s = input.substring(charOffsets[startCi], charOffsets[ci])
                if (!readingUnigram.containsKey(s)) {
                    readingUnigram[s] = -3.5
                }
                asciiWords.add(s)
                continue
            }
            if (cp <= 0xFFFF && cp.toChar() in ALLOWED_SYMBOLS) {
                val s = cp.toChar().toString()
                if (!readingUnigram.containsKey(s)) {
                    readingUnigram[s] = -4.0
                }
                symbolChars.add(s)
            }
            ci++
        }
        val t1 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.readingsQueryNs += t1 - t0

        // Stage (1): Char-BiLSTM 1 パスで BMES と BaseRole の対数確率を同時算出
        val charScores = segmenter.scoreCharsWithRoles(input)
        val t2 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.bilstmNs += t2 - t1

        val bmesLps = charScores.bmesLogProbs
        val roleLps = charScores.roleLogProbs
        val numModelRoles = segmenter.numRoles
        val fetchNBest = max(nBest * 2, nBest + 8)
        val spanPaths = BilstmSegmenter.decodeSpansFromLogProbs(
            input = input,
            logProbs = bmesLps,
            maxSpanChars = maxLen,
            nBest = fetchNBest,
            bilstmWeight = bilstmWeight,
            unigramWeight = unigramWeight,
            spanPenalty = spanPenalty,
            readingUnigramLp = { sub -> readingUnigram[sub] },
        )
        val t3 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.spanDecodeNs += t3 - t2

        // Stage (2): 読み全体ベースの表記ゆれグループ展開（キャッシュ済み読みはスキップ）
        val neededReadings = HashSet<String>()
        for (path in spanPaths) {
            for ((s, e) in path.spans) {
                neededReadings.add(input.substring(charOffsets[s], charOffsets[e]))
            }
        }
        val candsByReading = HashMap<String, List<SpanCandidateRow>>(neededReadings.size * 2)
        val missingReadings = ArrayList<String>()
        for (rd in neededReadings) {
            val cached = candidatesCache[rd]
            if (cached != null) {
                if (cached.isNotEmpty()) {
                    candsByReading[rd] = cached
                }
            } else {
                missingReadings.add(rd)
            }
        }

        from = 0
        while (from < missingReadings.size) {
            val to = min(from + SQLITE_IN_CHUNK_SIZE, missingReadings.size)
            val chunk = missingReadings.subList(from, to)
            val placeholders = chunk.joinToString(",") { "?" }
            val sql = "SELECT reading, surface, priority, role_flag, role_mask, base_form " +
                "FROM span_candidates WHERE reading IN ($placeholders) ORDER BY reading, rank"
            val fetched = HashMap<String, MutableList<SpanCandidateRow>>(chunk.size * 2)
            db.rawQuery(sql, chunk.toTypedArray()).use { c ->
                while (c.moveToNext()) {
                    val reading = c.getString(0)
                    val surface = c.getString(1)
                    val priority = c.getLong(2)
                    val roleFlag = RoleFlag.fromByte(c.getInt(3))
                    val rawMask = c.getLong(4)
                    val roleMask = if (rawMask != 0L) rawMask else roleFlag.base.bit
                    val baseForm = c.getString(5)
                    fetched.getOrPut(reading) { ArrayList() }.add(
                        SpanCandidateRow(surface, priority, roleFlag, roleMask, baseForm)
                    )
                }
            }
            for (rd in chunk) {
                val list = fetched[rd] ?: emptyList()
                candidatesCache[rd] = list
                if (list.isNotEmpty()) {
                    candsByReading[rd] = list
                }
            }
            from = to
        }
        val t4 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.candsQueryNs += t4 - t3

        val results = ArrayList<ConversionResult>(spanPaths.size)
        for (path in spanPaths) {
            val segments = ArrayList<ConversionSegment>(path.spans.size)
            var prevIsNumeral = false
            var prevIsTe = leftContext.lastOrNull() in setOf("て", "で")
            var prevIsVerbOrAux = false
            var prevReading = ""
            var prevPrevReading = ""

            for (spanIdx in path.spans.indices) {
                val (s, e) = path.spans[spanIdx]
                val reading = input.substring(charOffsets[s], charOffsets[e])
                val nextReading = path.spans.getOrNull(spanIdx + 1)?.let { (ns, ne) ->
                    input.substring(charOffsets[ns], charOffsets[ne])
                }
                val nextIsNumCtx = nextReading != null && (
                    nextReading in asciiNumerals ||
                        dynamicNumerals.containsKey(nextReading) ||
                        nextReading in setOf("-", "/", ":", ".", "．", ",", "・", "〜", "ー", "%", "％", "℃") ||
                        candsByReading[nextReading]?.take(10)?.any { nit ->
                            nit.roleFlag.base == BaseRole.Numeral ||
                                nit.roleFlag.base == BaseRole.Counter ||
                                (nit.roleMask and (BaseRole.Numeral.bit or BaseRole.Counter.bit)) != 0L
                        } == true
                    )
                val nextIsMinuteOrHalf = nextReading != null && (
                    nextReading == "はん" ||
                        dynamicNumeralCounters[nextReading]?.first?.firstOrNull()?.surface?.let {
                            it.endsWith("分") || it.endsWith("分間")
                        } == true
                    )
                val prevIsNumSep = prevReading in setOf("-", "/", ":", ".", "．", ",", "・", "〜", "だい", "やく")
                val candidates = ArrayList<Candidate>()
                val baseForms = HashMap<String, String>()
                val candRoles = HashMap<String, Int>()
                var role = RoleFlag.of(BaseRole.Noun)
                var isUnk = true

                val dynNum = dynamicNumerals[reading]
                val dynNc = dynamicNumeralCounters[reading]
                val dictList = candsByReading[reading]

                if (reading in symbolChars) {
                    role = RoleFlag.of(BaseRole.Symbol)
                    isUnk = false
                    candRoles[reading] = role.raw
                    candidates.add(Candidate(reading, MAX_SPAN_PRIORITY))
                } else if (reading in asciiNumerals) {
                    role = RoleFlag.of(BaseRole.Numeral)
                    isUnk = false
                    candRoles[reading] = role.raw
                    candidates.add(Candidate(reading, MAX_SPAN_PRIORITY))
                } else if (reading in asciiWords) {
                    role = RoleFlag.of(BaseRole.Noun)
                    isUnk = false
                    candRoles[reading] = role.raw
                    candidates.add(Candidate(reading, MAX_SPAN_PRIORITY))
                } else if (dynNum != null &&
                    (prevIsNumeral || nextIsNumCtx ||
                        dictList == null || dictList.isEmpty() ||
                        dictList[0].roleFlag.base in setOf(
                            BaseRole.Numeral,
                            BaseRole.Proper,
                            BaseRole.Place,
                            BaseRole.Person,
                            BaseRole.Country,
                        ))
                ) {
                    role = RoleFlag.of(BaseRole.Numeral)
                    isUnk = false
                    for (nc in dynNum) {
                        candRoles[nc.surface] = role.raw
                        candidates.add(nc)
                    }
                    if (dictList != null) {
                        for (item in dictList) {
                            if (candidates.none { it.surface == item.surface }) {
                                candRoles[item.surface] = item.roleFlag.raw
                                candidates.add(
                                    Candidate(item.surface, max(0L, item.priority - 300L))
                                )
                            }
                        }
                    }
                } else if (dynNc != null &&
                    (dynNc.second ||
                        (nextIsMinuteOrHalf && dynNc.first.firstOrNull()?.surface?.endsWith("時") == true))
                ) {
                    role = RoleFlag.of(BaseRole.Counter)
                    isUnk = false
                    for (nc in dynNc.first) {
                        candRoles[nc.surface] = role.raw
                        candidates.add(Candidate(nc.surface, nc.priority))
                    }
                    if (dictList != null) {
                        for (item in dictList) {
                            if (candidates.none { it.surface == item.surface }) {
                                candRoles[item.surface] = item.roleFlag.raw
                                candidates.add(Candidate(item.surface, max(0L, item.priority - 300L)))
                            }
                        }
                    }
                } else if (dictList != null && dictList.isNotEmpty()) {
                    isUnk = false
                    val spanRoleLp = if (roleLps != null && numModelRoles > 0) {
                        BilstmSegmenter.spanRoleLogProbs(roleLps, numModelRoles, s, e)
                    } else {
                        null
                    }

                    val nextIsParticleLike = nextReading != null &&
                        nextReading in setOf(
                            "が", "は", "を", "に", "の", "と", "も", "で", "へ", "から",
                            "まで", "より", "だけ", "など", "、", "。",
                        )
                    val preferKanaCtxBonus = when {
                        prevReading == "に" && reading in setOf("おいて", "ついて", "よる", "よって", "おける") -> 450.0
                        prevReading == "に" && reading in setOf("おい", "つい") && nextReading == "て" -> 900.0
                        prevReading == "に" && reading == "ほか" &&
                            nextReading != null && (nextReading.startsWith("なら") || nextReading.startsWith("なり")) -> 500.0
                        prevReading == "と" && reading in setOf("いう", "いい", "いった", "いって", "ともに") -> 1500.0
                        (prevReading == "と" && reading == "いっ" && nextReading in setOf("た", "て")) ||
                            (prevReading in setOf("こう", "そう", "ああ", "どう") &&
                                reading == "いっ" && nextReading == "た") -> 1500.0
                        prevReading == "と" && reading == "とも" && nextReading == "に" -> 1200.0
                        reading == "ごと" && nextReading == "に" -> 800.0
                        prevReading == "から" && reading == "で" &&
                            nextReading in setOf("ない", "なく", "なかっ") -> 900.0
                        (prevReading == "かも" || (prevPrevReading == "か" && prevReading == "も")) &&
                            reading in setOf("しれない", "しれ") -> 1500.0
                        (prevIsVerbOrAux || prevReading == "な") &&
                            reading in setOf("こと", "よう", "ため", "たび", "わけ", "もの") -> 900.0
                        prevReading.isEmpty() && reading == "こと" &&
                            nextReading in setOf("が", "を", "は", "も", "に", "で") -> 700.0
                        (prevIsVerbOrAux || prevReading in setOf("の", "その", "この", "あの")) &&
                            reading == "せい" &&
                            nextReading in setOf("で", "だ", "に", "か", "も", "な") -> 700.0
                        (prevIsVerbOrAux || prevReading in setOf("の", "その", "この", "あの")) &&
                            reading == "うち" && nextReading == "に" -> 700.0
                        reading == "いない" &&
                            nextReading in setOf("ん", "けど", "けれど", "ので", "し", "ぞ", "ぜ") -> 1200.0
                        reading == "なく" &&
                            nextReading in setOf("なる", "なり", "なっ", "なれ", "なら") -> 900.0
                        prevReading in setOf("から", "そう", "こう", "ああ", "どう") &&
                            reading == "なん" &&
                            nextReading in setOf("だ", "です", "で", "だろ", "でしょ") -> 900.0
                        reading == "たち" && nextIsParticleLike && prevReading.isNotEmpty() &&
                            prevReading !in setOf("を", "が", "に", "で", "から") -> 1100.0
                        else -> 0.0
                    }
                    val preferKanjiWoSugiru = prevReading == "を" &&
                        reading in setOf("すぎる", "すぎ", "すぎた", "すぎて")
                    val preferKanjiYokuNum = reading == "よく" && nextReading != null &&
                        (nextReading in setOf("とし", "ねん", "げつ", "じつ", "しゅう", "あさ") ||
                            nextReading in asciiNumerals ||
                            nextReading in dynamicNumerals ||
                            nextReading in dynamicNumeralCounters ||
                            candsByReading[nextReading]?.firstOrNull()?.roleFlag?.base == BaseRole.Numeral)
                    val preferKanjiNumKoe = prevIsNumeral && (reading == "こえ" || reading == "ごえ")
                    val preferNumHitotsu = reading == "ひと" && nextReading == "つ"
                    val preferKanjiNiItta = prevReading == "に" && reading == "いっ" &&
                        nextReading in setOf("た", "て")

                    val hasNonNumeral = dictList.any { it.roleFlag.base != BaseRole.Numeral }
                    val isolatedDigitPenalty = !prevIsNumeral && !prevIsNumSep && !nextIsNumCtx && hasNonNumeral
                    val isPlaceValueInNumCtx = prevIsNumeral && nextIsNumCtx &&
                        reading in setOf(
                            "じゅう", "ひゃく", "びゃく", "ぴゃく", "せん", "ぜん",
                            "まん", "おく", "ちょう",
                        )
                    val allowCounterBoost = prevIsNumeral &&
                        !isPlaceValueInNumCtx &&
                        dictList.firstOrNull()?.roleFlag?.base !in setOf(
                            BaseRole.ConjParticle, BaseRole.CaseParticle, BaseRole.Aux,
                        )

                    val nextTopIsCounter = nextReading != null &&
                        candsByReading[nextReading]?.firstOrNull()?.roleFlag?.base == BaseRole.Counter
                    val nextAllowsPrefix = nextReading != null &&
                        nextReading !in setOf(
                            ")", "）", "」", "』", "】", "。", "、", "！", "？",
                            ".", ",", "!", "?", " ", "　",
                        )
                    val allowKanaPrefix = (reading == "ご" || reading == "お") &&
                        nextAllowsPrefix &&
                        !(reading == "ご" && (prevIsNumeral || prevIsNumSep || nextTopIsCounter)) &&
                        prevReading !in setOf("その", "この", "あの", "どの", "しんど")

                    val scoredRaw = ArrayList<Pair<SpanCandidateRow, Double>>(dictList.size)
                    for (it in dictList) {
                        var priF = it.priority.toDouble()
                        if (isPlaceValueInNumCtx && it.roleFlag.base == BaseRole.Numeral) {
                            priF += 500.0
                        } else if (allowCounterBoost) {
                            if (it.roleFlag.base == BaseRole.Counter ||
                                (it.roleFlag.base == BaseRole.Prefix &&
                                    (it.roleMask and BaseRole.Counter.bit) != 0L)
                            ) {
                                priF += 1400.0
                            } else if ((it.roleMask and BaseRole.Counter.bit) != 0L) {
                                priF += 900.0
                            }
                        }
                        if (isolatedDigitPenalty && it.roleFlag.base == BaseRole.Numeral) {
                            if (it.surface.length == 1 && it.surface[0] in '1'..'9') {
                                priF -= 650.0
                            } else if (it.surface in setOf("一", "二", "三", "四", "五", "六", "七", "八", "九")) {
                                priF -= 250.0
                            }
                        }
                        if (prevIsTe && it.roleFlag.preferKana && it.surface == reading) {
                            priF += 500.0
                        }
                        if (preferKanaCtxBonus > 0.0 && it.surface == reading) {
                            priF += preferKanaCtxBonus
                        }
                        if (preferKanjiWoSugiru && it.surface.startsWith('過')) {
                            priF += 400.0
                        }
                        if (preferKanjiYokuNum && it.surface == "翌") {
                            priF += 900.0
                        }
                        if (preferKanjiNumKoe && it.surface == "超え") {
                            priF += if (reading == "ごえ") 1500.0 else 500.0
                        }
                        if (preferNumHitotsu) {
                            if (it.surface == "一") {
                                priF += 600.0
                            } else if (it.surface == "1") {
                                priF += 500.0
                            }
                        }
                        if (preferKanjiNiItta && it.surface == "行っ") {
                            priF += 450.0
                        }
                        if (allowKanaPrefix &&
                            it.surface == reading &&
                            (it.roleFlag.base == BaseRole.Prefix || (it.roleMask and BaseRole.Prefix.bit) != 0L)
                        ) {
                            priF += 1100.0
                        }
                        if (spanRoleLp != null && roleWeight > 0.0 && spanRoleLp.isNotEmpty()) {
                            val mask = if (it.roleMask != 0L) it.roleMask else it.roleFlag.base.bit
                            var bestRlp = Double.NEGATIVE_INFINITY
                            val limit = min(spanRoleLp.size, 64)
                            for (k in 0 until limit) {
                                if ((mask and (1L shl k)) != 0L) {
                                    val vf = spanRoleLp[k].toDouble()
                                    if (vf > bestRlp) bestRlp = vf
                                }
                            }
                            if (bestRlp.isFinite()) {
                                priF += roleWeight * bestRlp
                            }
                        }
                        scoredRaw.add(it to priF)
                    }
                    val needsSort = prevIsNumeral || isolatedDigitPenalty || prevIsTe || preferKanaCtxBonus > 0.0 ||
                        preferKanjiWoSugiru || preferKanjiYokuNum || preferKanjiNumKoe || preferNumHitotsu ||
                        preferKanjiNiItta || reading == "ご" || reading == "お" || spanRoleLp != null
                    if (needsSort) {
                        scoredRaw.sortByDescending { it.second }
                    }
                    val maxPriF = scoredRaw.firstOrNull()?.second ?: 0.0
                    val shift = if (maxPriF > MAX_SPAN_PRIORITY.toDouble()) {
                        maxPriF - MAX_SPAN_PRIORITY.toDouble()
                    } else {
                        0.0
                    }
                    val scored = scoredRaw.map { (it, p) ->
                        it to (p - shift).roundToLong().coerceIn(0L, MAX_SPAN_PRIORITY)
                    }

                    val firstRow = scored.firstOrNull()?.first
                    if (firstRow != null) {
                        role = firstRow.roleFlag
                        val firstBase = role.base
                        if (firstBase != BaseRole.CaseParticle &&
                            firstBase != BaseRole.ConjParticle &&
                            firstBase != BaseRole.Symbol &&
                            firstBase != BaseRole.Numeral
                        ) {
                            var hasSurface = firstBase.isSurfaceContent
                            var hasPred = role.canPred
                            val checkEnd = min(scored.size, 6)
                            for (idx in 1 until checkEnd) {
                                val (it, pri) = scored[idx]
                                if (pri < 8_500L) break
                                if (it.roleFlag.base.isSurfaceContent) hasSurface = true
                                if (it.roleFlag.canPred) hasPred = true
                            }
                            if (!firstBase.isSurfaceContent && hasSurface) {
                                role = if (hasPred) {
                                    RoleFlag.of(BaseRole.SahenNoun)
                                } else {
                                    RoleFlag.of(BaseRole.Noun)
                                }
                            } else if (hasPred && !role.canPred) {
                                role = RoleFlag.of(BaseRole.SahenNoun)
                            }
                        }
                    }

                    for ((item, pri) in scored) {
                        if (item.baseForm.isNotEmpty() && item.baseForm != item.surface) {
                            baseForms[item.surface] = item.baseForm
                        }
                        var rfRaw = item.roleFlag.raw
                        val isKanaPrefix = allowKanaPrefix &&
                            (item.roleFlag.base == BaseRole.Prefix || (item.roleMask and BaseRole.Prefix.bit) != 0L)
                        if (item.surface == reading &&
                            (preferKanaCtxBonus > 0.0 ||
                                isKanaPrefix ||
                                (prevIsTe && item.roleFlag.preferKana) ||
                                item.priority >= MAX_SPAN_PRIORITY)
                        ) {
                            rfRaw = rfRaw or RoleFlag.ATTR_PREFER_KANA
                        }
                        candRoles[item.surface] = rfRaw
                        candidates.add(Candidate(item.surface, pri))
                    }
                    if (dynNc != null && !dynNc.second) {
                        val ctrRole = RoleFlag.of(BaseRole.Counter).raw
                        for (nc in dynNc.first) {
                            if (candidates.none { it.surface == nc.surface }) {
                                candRoles[nc.surface] = ctrRole
                                candidates.add(Candidate(nc.surface, max(0L, nc.priority - 150L)))
                            }
                        }
                    }
                } else {
                    candidates.add(Candidate(reading, 0L))
                }

                prevIsNumeral = role.base == BaseRole.Numeral ||
                    reading in setOf("いっ", "ろっ", "はっ", "じゅっ", "じっ")
                prevIsTe = role.base == BaseRole.ConjParticle && (reading == "て" || reading == "で")
                prevIsVerbOrAux = role.base == BaseRole.Verb ||
                    role.base == BaseRole.VerbRenyou ||
                    role.base == BaseRole.Aux ||
                    role.base == BaseRole.AuxVerb ||
                    role.base == BaseRole.Adj
                prevPrevReading = prevReading
                prevReading = reading

                segments.add(
                    ConversionSegment(
                        reading = reading,
                        role = role,
                        emitCost = 0,
                        connCost = 0,
                        candidates = candidates,
                        candidateBaseForms = baseForms,
                        candidateRoles = candRoles,
                        isUnk = isUnk,
                    )
                )
            }

            val cost = (-costScale * path.logProb).roundToLong()
            results.add(ConversionResult(segments, 0, cost))
        }

        // 先頭表層文字列で重複排除し、上位 nBest 件に絞る
        val seenSurfaces = HashSet<String>(nBest * 2)
        val deduped = ArrayList<ConversionResult>(min(results.size, nBest))
        for (res in results) {
            if (seenSurfaces.add(res.topConversion())) {
                deduped.add(res)
                if (deduped.size >= nBest) break
            }
        }

        // 数詞正規化（く月 -> 9月、ついたち -> 1日 等）
        NumeralConverter.normalizeNumeralResults(deduped)
        val t5 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.expandNs += t5 - t4

        // Stage (3): PPMI 共起リランキング
        ppmiReranker?.rerankWithLeftContext(deduped, leftContext)
        val t6 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.ppmiNs += t6 - t5

        // Rewriter パイプライン
        val finalOut = Rewriter.applyRewriters(input, deduped, nBest, styleRules)
        if (profile != null) profile.rewriterNs += System.nanoTime() - t6
        return finalOut
    }
}
