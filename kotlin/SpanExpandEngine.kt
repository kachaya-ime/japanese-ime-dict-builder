package ime.engine

import java.io.Closeable
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong

/**
 * 連続キー入力等により進行中の変換探索が中断されたことを示す軽量例外。
 */
class DecodeCancelledException : RuntimeException("Decode cancelled") {
    override fun fillInStackTrace(): Throwable = this
}

/**
 * 3 段階変換エンジン（スパン展開 ＋ PPMI リランキング方式 / Seg-Expand-Rerank）。
 *
 * Rust `src/span_dict.rs` の `SpanExpandEngine` を Pure Kotlin へ完全移植。
 *
 * - Stage (1): `KanaSegmenter` (1D-CNN INT8) による BMES ＋ `BaseRole` 同時推定
 * - Stage (2): `span_dict.db`（Schema v5）による読み単位の表記ゆれグループ展開＋動的複合数詞
 * - Stage (3): `PpmiReranker`（Mode B ハイブリッド DB）＋ `NumeralConverter` ＋ `Rewriter`
 */
class SpanExpandEngine private constructor(
    private val db: SqliteConnection,
    val maxReadingChars: Int,
    val numReadings: Int,
    val numCandidates: Int,
    var styleRules: DecoderStyleRules = DecoderStyleRules(),
    var segWeight: Double = 1.0,
    var segTemperature: Double = 1.0,
    var unigramWeight: Double = 0.65,
    var spanPenalty: Double = -1.2,
    var costScale: Double = 1000.0,
    var roleWeight: Double = 200.0,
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

        private val SPAN_ROW_COMPARATOR = Comparator<Pair<SpanCandidateRow, Double>> { a, b ->
            val c = b.second.compareTo(a.second)
            if (c != 0) c else b.first.priority.compareTo(a.first.priority)
        }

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

    @Volatile
    var learningDb: LearningDatabaseHelper? = null

    @Volatile
    var isLearningEnabled: Boolean = true

    fun attachPpmiReranker(reranker: PpmiReranker) {
        this.ppmiReranker = reranker
    }

    fun attachLearningDatabase(learningDb: LearningDatabaseHelper?) {
        this.learningDb = learningDb
    }

    fun attachContextDatabase(contextDb: ContextDbHelper?) {
        ppmiReranker?.attachContextDatabase(contextDb)
    }

    fun clearCaches() {
        readingUnigramCache.clear()
        candidatesCache.clear()
        ppmiReranker?.clearCaches()
    }

    fun extractLeftContext(textBeforeCursor: String, maxTokens: Int = 4): List<String> =
        ppmiReranker?.extractLeftContext(textBeforeCursor, maxTokens) ?: emptyList()

    /**
     * 単一の読みに対する辞書候補の表記一覧を優先度順で返す。
     */
    fun lookupSurfacesForReading(reading: String): List<String> {
        if (reading.isEmpty()) return emptyList()
        val cached = candidatesCache[reading]
        if (cached != null) return cached.map { it.surface }
        val result = ArrayList<String>()
        db.rawQuery(
            "SELECT surface FROM span_candidates WHERE reading = ? ORDER BY rank",
            arrayOf(reading),
        ).use { c ->
            while (c.moveToNext()) {
                val s = c.getString(0)
                if (s.isNotEmpty()) result.add(s)
            }
        }
        return result
    }

    /**
     * (reading, surface) に一致する辞書候補の `BaseRole.code` を返す（見つからない場合は null）。
     */
    fun lookupRoleCode(reading: String, surface: String): Int? {
        if (reading.isEmpty() || surface.isEmpty()) return null
        db.rawQuery(
            "SELECT role_flag FROM span_candidates WHERE reading = ? AND surface = ? ORDER BY rank LIMIT 1",
            arrayOf(reading, surface),
        ).use { c ->
            if (c.moveToNext()) {
                return BaseRole.fromCode(c.getLong(0).toInt()).code
            }
        }
        return null
    }

    override fun close() {
        ppmiReranker?.close()
        db.close()
    }

    /**
     * カーソル直前の生テキスト（`InputConnection.getTextBeforeCursor` 等）から左文脈を自動抽出して変換する。
     */
    fun decodeWithTextBeforeCursor(
        segmenter: KanaSegmenter,
        input: String,
        nBest: Int = 10,
        textBeforeCursor: String = "",
        maxContextTokens: Int = 4,
        spanNBest: Int = 8,
        profile: DecodeProfile? = null,
        isCancelled: () -> Boolean = { false },
    ): List<ConversionResult> {
        if (isCancelled()) return emptyList()
        val leftCtx = if (textBeforeCursor.isNotEmpty()) {
            extractLeftContext(textBeforeCursor, maxContextTokens)
        } else {
            emptyList()
        }
        return decode(segmenter, input, nBest, leftCtx, spanNBest, profile, isCancelled)
    }

    data class DecodeProfile(
        var readingsQueryNs: Long = 0L,
        var segNs: Long = 0L,
        var spanDecodeNs: Long = 0L,
        var candsQueryNs: Long = 0L,
        var expandNs: Long = 0L,
        var ppmiNs: Long = 0L,
        var rewriterNs: Long = 0L,
    )

    /**
     * Stage (1) 1D-CNN かな分割 → Stage (2) 表記ゆれグループ展開 → Stage (3) PPMI リランキング → Rewriter。
     */
    fun decode(
        segmenter: KanaSegmenter,
        input: String,
        nBest: Int = 10,
        leftContext: List<String> = emptyList(),
        spanNBest: Int = 8,
        profile: DecodeProfile? = null,
        isCancelled: () -> Boolean = { false },
    ): List<ConversionResult> {
        if (nBest <= 0 || isCancelled()) return emptyList()
        return try {
            decodeImpl(segmenter, input, nBest, leftContext, spanNBest, profile, isCancelled)
        } catch (_: DecodeCancelledException) {
            emptyList()
        }
    }

    private fun decodeImpl(
        segmenter: KanaSegmenter,
        input: String,
        nBest: Int,
        leftContext: List<String>,
        spanNBest: Int,
        profile: DecodeProfile?,
        isCancelled: () -> Boolean,
    ): List<ConversionResult> {
        if (isCancelled()) return emptyList()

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
            if (isCancelled()) return emptyList()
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

        if (isCancelled()) return emptyList()
        // Stage (1): Char-BiLSTM 1 パスで BMES と BaseRole の対数確率を同時算出
        val charScores = segmenter.scoreCharsWithRoles(input, segTemperature.toFloat(), isCancelled)
        if (isCancelled()) return emptyList()
        val t2 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.segNs += t2 - t1

        val bmesLps = charScores.bmesLogProbs
        val roleLps = charScores.roleLogProbs
        val numModelRoles = segmenter.numRoles
        val fetchNBest = max(spanNBest + 4, 12)
        val spanPaths = KanaSegmenter.decodeSpansFromLogProbs(
            input = input,
            logProbs = bmesLps,
            maxSpanChars = maxLen,
            nBest = fetchNBest,
            segWeight = segWeight.toFloat(),
            unigramWeight = unigramWeight.toFloat(),
            spanPenalty = spanPenalty.toFloat(),
            roleLogProbs = null,
            numRoles = numModelRoles,
            roleWeight = roleWeight.toFloat(),
            readingUnigramLp = { sub -> readingUnigram[sub]?.toFloat() },
            isCancelled = isCancelled,
        )
        if (isCancelled()) return emptyList()
        val t3 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.spanDecodeNs += t3 - t2
        if (bmesLps.isNotEmpty()) {
            val p0 = bmesLps[0]
            android.util.Log.d("AjimeeDebug", "input=$input, lps[0]=[${p0[0]}, ${p0[1]}, ${p0[2]}, ${p0[3]}], spans=${spanPaths.getOrNull(0)?.spans}")
        }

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
            if (isCancelled()) return emptyList()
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

        // ユーザー学習エントリの反映・候補リストへの適用・昇格
        val activeLearningDb = if (isLearningEnabled) learningDb else null
        if (activeLearningDb != null && neededReadings.isNotEmpty()) {
            val learnedMap = activeLearningDb.getEntriesForReadings(neededReadings)
            if (learnedMap.isNotEmpty()) {
                for ((rd, items) in learnedMap) {
                    if (items.isEmpty()) continue
                    val origList = candsByReading[rd] ?: emptyList()
                    val mergedList = ArrayList<SpanCandidateRow>(origList.size + items.size)
                    val processedSurfaces = HashSet<String>()

                    for (item in items) {
                        processedSurfaces.add(item.surface)
                        val learnedPriority = (Candidate.MIN_LEARNED_PRIORITY + 1000L + minOf(item.count * 200L, 10_000L))
                            .coerceAtLeast(Candidate.MIN_LEARNED_PRIORITY)

                        val match = origList.firstOrNull { it.surface == item.surface }
                        if (match != null) {
                            val newRoleFlag = RoleFlag(match.roleFlag.raw or RoleFlag.ATTR_USER_LEARNED)
                            mergedList.add(
                                SpanCandidateRow(
                                    surface = match.surface,
                                    priority = maxOf(match.priority, learnedPriority),
                                    roleFlag = newRoleFlag,
                                    roleMask = match.roleMask,
                                    baseForm = match.baseForm,
                                )
                            )
                        } else {
                            val baseRole = BaseRole.fromCode(item.posId)
                            val newRoleFlag = RoleFlag(RoleFlag.of(baseRole).raw or RoleFlag.ATTR_USER_LEARNED)
                            mergedList.add(
                                SpanCandidateRow(
                                    surface = item.surface,
                                    priority = learnedPriority,
                                    roleFlag = newRoleFlag,
                                    roleMask = baseRole.bit,
                                    baseForm = "",
                                )
                            )
                        }
                    }

                    for (row in origList) {
                        if (!processedSurfaces.contains(row.surface)) {
                            mergedList.add(row)
                        }
                    }

                    candsByReading[rd] = mergedList
                }
            }
        }

        val t4 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.candsQueryNs += t4 - t3

        val numCtxReadings = HashSet<String>(candsByReading.size)
        for ((rd, cands) in candsByReading) {
            if (rd in asciiNumerals || dynamicNumerals.containsKey(rd) || rd in setOf("-", "/", ":", ".", "．", ",", "・", "〜", "～", "ー", "%", "％", "℃", "せいき", "ねんだい")) {
                numCtxReadings.add(rd)
            } else {
                val limit = min(cands.size, 10)
                for (idx in 0 until limit) {
                    val nit = cands[idx]
                    if (nit.roleFlag.base == BaseRole.Numeral ||
                        nit.roleFlag.base == BaseRole.Counter ||
                        (nit.roleMask and (BaseRole.Numeral.bit or BaseRole.Counter.bit)) != 0L
                    ) {
                        numCtxReadings.add(rd)
                        break
                    }
                }
            }
        }

        val results = ArrayList<ConversionResult>(spanPaths.size)
        for (path in spanPaths) {
            if (isCancelled()) return emptyList()
            val segments = ArrayList<ConversionSegment>(path.spans.size)
            var prevIsNumeral = false
            var prevIsTe = leftContext.lastOrNull() in setOf("て", "で")
            var prevIsVerbOrAux = false
            var prevIsVerbRenyouOrAux = false
            var prevReading = ""
            var prevPrevReading = ""

            for (spanIdx in path.spans.indices) {
                val (s, e) = path.spans[spanIdx]
                val reading = input.substring(charOffsets[s], charOffsets[e])
                val nextReading = path.spans.getOrNull(spanIdx + 1)?.let { (ns, ne) ->
                    input.substring(charOffsets[ns], charOffsets[ne])
                }
                val next2Reading = path.spans.getOrNull(spanIdx + 2)?.let { (ns, ne) ->
                    input.substring(charOffsets[ns], charOffsets[ne])
                }
                val next3Reading = path.spans.getOrNull(spanIdx + 3)?.let { (ns, ne) ->
                    input.substring(charOffsets[ns], charOffsets[ne])
                }
                val nextIsNumCtx = nextReading != null && numCtxReadings.contains(nextReading)
                val nextIsMinuteOrHalf = nextReading != null && (
                    nextReading == "はん" ||
                        dynamicNumeralCounters[nextReading]?.first?.firstOrNull()?.surface?.let {
                            it.endsWith("分") || it.endsWith("分間")
                        } == true ||
                        (next2Reading in setOf("ふん", "ぷん", "ふんかん", "ぷんかん") && (
                            nextReading in asciiNumerals ||
                                dynamicNumerals.containsKey(nextReading) ||
                                candsByReading[nextReading]?.firstOrNull()?.roleFlag?.base == BaseRole.Numeral
                            ))
                    )
                val nextIsAgeRange = nextReading in setOf("みまん", "いじょう", "いか") ||
                    (nextReading in setOf("から", "〜", "～", "-", "−", "ー") &&
                        next2Reading != null && (
                            dynamicNumeralCounters[next2Reading]?.first?.firstOrNull()?.surface?.let {
                                it.endsWith("歳") || it.endsWith("才")
                            } == true ||
                                (next3Reading == "さい" && (
                                    next2Reading in asciiNumerals ||
                                        dynamicNumerals.containsKey(next2Reading) ||
                                        candsByReading[next2Reading]?.firstOrNull()?.roleFlag?.base == BaseRole.Numeral
                                    ))
                            ))
                val prevIsNumSep = prevReading in setOf("-", "/", ":", ".", "．", ",", "・", "〜", "～", "だい", "やく")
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
                                val pen = if (item.roleFlag.base == BaseRole.Person) 600L else 300L
                                candRoles[item.surface] = item.roleFlag.raw
                                candidates.add(
                                    Candidate(item.surface, max(0L, item.priority - pen))
                                )
                            }
                        }
                    }
                } else if (dynNc != null &&
                    (dynNc.second ||
                        prevIsNumSep ||
                        dictList?.firstOrNull()?.roleFlag?.base == BaseRole.Person ||
                        (nextIsMinuteOrHalf && dynNc.first.firstOrNull()?.surface?.endsWith("時") == true) ||
                        (nextIsAgeRange && dynNc.first.firstOrNull()?.surface?.let {
                            it.endsWith("歳") || it.endsWith("才")
                        } == true) ||
                        (nextReading in setOf("せっと", "いり", "ずつ") &&
                            dynNc.first.firstOrNull()?.surface?.let {
                                it.endsWith("本") || it.endsWith("個") || it.endsWith("枚") ||
                                    it.endsWith("足") || it.endsWith("組") || it.endsWith("冊")
                            } == true))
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
                                val pen = if (item.roleFlag.base == BaseRole.Person) 600L else 300L
                                candRoles[item.surface] = item.roleFlag.raw
                                candidates.add(Candidate(item.surface, max(0L, item.priority - pen)))
                            }
                        }
                    }
                } else if (dictList != null && dictList.isNotEmpty()) {
                    isUnk = false
                    val spanRoleLp = if (roleLps != null && numModelRoles > 0) {
                        KanaSegmenter.spanRoleLogProbs(roleLps, numModelRoles, s, e)
                    } else {
                        null
                    }

                    val nextIsParticleLike = nextReading != null &&
                        nextReading in setOf(
                            "が", "は", "を", "に", "の", "と", "も", "で", "へ", "から",
                            "まで", "より", "だけ", "など", "、", "。", "」", "』", ")", "）", "(", "（",
                        )
                    val preferKanaCtxBonus = when {
                        prevReading == "に" && reading == "よる" && nextReading == "と" -> 1200.0
                        prevReading == "に" && reading == "あたり" -> 700.0
                        prevReading == "に" && reading == "あたっ" && nextReading == "て" -> 900.0
                        prevIsTe && reading == "くださ" -> 900.0
                        prevReading == "お" && reading == "すすめ" -> 700.0
                        prevReading == "に" && reading in setOf("おいて", "ついて", "よる", "よって", "おける") -> 450.0
                        prevReading == "に" && reading in setOf("おい", "つい", "よっ") && nextReading in setOf("て", "ても") -> 1600.0
                        prevReading == "に" && reading == "ほか" &&
                            nextReading != null && (nextReading.startsWith("なら") || nextReading.startsWith("なり")) -> 500.0
                        prevReading == "と" && reading in setOf("いう", "いい", "いった", "いって", "ともに") -> 1500.0
                        (prevReading == "と" && reading == "いっ" && nextReading in setOf("た", "て", "ても")) ||
                            (prevReading in setOf("こう", "そう", "ああ", "どう") &&
                                reading == "いっ" && nextReading == "た") -> 2000.0
                        prevIsNumeral && reading == "より" -> 1200.0
                        prevReading == "と" && reading == "とも" && nextReading == "に" -> 1200.0
                        reading == "ごと" && nextReading in setOf("に", "の") -> 800.0
                        prevReading in setOf("に", "と", "から", "まで", "どこ", "だれ", "なん", "なに", "いつ") &&
                            reading == "で" && nextReading == "も" -> 1500.0
                        prevIsVerbRenyouOrAux && reading == "かね" &&
                            nextReading in setOf("ない", "なく", "なかっ", "ます", "ませ") -> 1200.0
                        prevReading.isNotEmpty() && reading == "で" && nextReading == "も" -> 600.0
                        reading == "し" && nextReading == "たり" -> 1200.0
                        prevReading in setOf("も", "は", "が", "じゃ", "で") && reading == "ないし" -> 700.0
                        reading == "からだ" && (prevReading == "だ" ||
                            ((prevReading == "た" || prevIsVerbOrAux) && (nextReading == null ||
                                nextReading in setOf("。", "、", "と", "よ", "ね", "な", "！", "？", "!", "?")))) -> 900.0
                        prevIsVerbRenyouOrAux && reading == "た" -> 1200.0
                        prevReading == "から" && reading == "で" &&
                            nextReading in setOf("ない", "なく", "なかっ") -> 900.0
                        reading == "か" && nextReading == "も" &&
                            next2Reading in setOf("しれない", "しれ") -> 1500.0
                        prevReading == "ない" && reading == "か" &&
                            (nextReading == null || nextReading in setOf("。", "、", "？", "?", "！", "!", "と", "な", "ね", "も")) -> 1200.0
                        (prevReading == "かも" || (prevPrevReading == "か" && prevReading == "も")) &&
                            reading in setOf("しれない", "しれ") -> 1500.0
                        prevReading.isEmpty() && reading == "しれ" &&
                            nextReading in setOf("ませ", "ません", "ない", "なく") -> 1200.0
                        reading == "なし" && nextReading in setOf("です", "だ", "で") -> 500.0
                        prevReading in setOf("の", "その", "この", "あの") &&
                            reading == "たび" && nextReading in setOf("に", "の", "は") -> 900.0
                        reading == "すみ" && prevReading !in setOf("に", "へ", "で") &&
                            nextReading in setOf("ませ", "ません") -> 1200.0
                        prevReading in setOf("の", "その", "この", "あの") &&
                            reading == "ため" && nextReading in setOf("の", "に", "だ", "です", "で") -> 900.0
                        (prevIsVerbOrAux || prevReading == "な") &&
                            reading == "よう" && nextReading == "に" -> 1400.0
                        (prevIsVerbOrAux || prevReading == "な") &&
                            reading in setOf("こと", "よう", "ため", "たび", "わけ", "もの") -> 900.0
                        prevReading.isEmpty() && reading == "こと" &&
                            nextReading in setOf("が", "を", "は", "も", "に", "で", "、", "。") -> 1000.0
                        prevReading.isEmpty() && reading == "よう" && nextReading == "に" -> 900.0
                        (prevIsVerbOrAux || prevReading in setOf("の", "その", "この", "あの")) &&
                            reading == "せい" &&
                            nextReading in setOf("で", "だ", "に", "か", "も", "な") -> 700.0
                        (prevIsVerbOrAux || prevReading in setOf("の", "その", "この", "あの")) &&
                            reading == "うち" && nextReading == "に" -> 700.0
                        reading == "いない" &&
                            nextReading in setOf("ん", "けど", "けれど", "ので", "し", "ぞ", "ぜ") -> 1200.0
                        reading == "なく" &&
                            nextReading in setOf("なる", "なり", "なっ", "なれ", "なら") -> 1400.0
                        prevReading in setOf("から", "そう", "こう", "ああ", "どう") &&
                            reading == "なん" &&
                            nextReading in setOf("だ", "です", "で", "だろ", "でしょ") -> 900.0
                        reading == "いつ" && nextReading == "で" && next2Reading == "も" -> 1200.0
                        prevPrevReading == "ず" && prevReading == "に" &&
                            reading in setOf("すむ", "すみ", "すん", "すめ", "すま") -> 1200.0
                        prevPrevReading in setOf("て", "で") && prevReading == "さえ" &&
                            reading in setOf("いた", "いる", "い", "いて") -> 1200.0
                        prevIsVerbOrAux && prevReading.endsWith("く") && reading == "て" -> 900.0
                        prevPrevReading == "と" && prevReading == "は" && reading == "いえ" -> 900.0
                        prevReading == "どう" && reading == "しよう" &&
                            nextReading in setOf("も", "が", "か", "と") -> 1200.0
                        reading == "れっき" && nextReading == "と" && next2Reading == "し" -> 1200.0
                        prevPrevReading == "の" && prevReading == "に" && reading == "な" &&
                            (nextReading == null || nextReading in setOf("。", "、", "！", "!", "〜", "～", "~", "」", "』")) -> 900.0
                        prevReading == "から" && reading == "ね" &&
                            (nextReading == null || nextReading in setOf("。", "、", "！", "!", "〜", "～", "~", "」", "』")) -> 900.0
                        prevIsVerbOrAux && reading == "わ" &&
                            (nextReading == null || nextReading in setOf("。", "、", "！", "!", "〜", "～", "~", "よ", "ね", "」", "』")) -> 900.0
                        reading in setOf("たち", "ら") && (nextIsParticleLike || nextReading == null) && prevReading.isNotEmpty() &&
                            prevReading !in setOf("を", "が", "に", "で", "から") -> 1400.0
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
                    val preferKanjiNumIkou = prevIsNumeral && reading == "いこう"
                    val preferKanjiParenDou = prevReading in setOf("(", "（") &&
                        reading == "どう" && nextIsNumCtx
                    val preferKanjiNoteChuu = reading == "ちゅう" &&
                        ((prevReading.isEmpty() && nextReading in setOf(")", "）", ":", "：")) ||
                            prevReading == "[")
                    val preferKanjiDaiNum = reading == "だい" && nextReading != null &&
                        (nextReading in asciiNumerals ||
                            nextReading in dynamicNumerals ||
                            nextReading in dynamicNumeralCounters ||
                            candsByReading[nextReading]?.firstOrNull()?.roleFlag?.base == BaseRole.Numeral)
                    val preferKanjiTimeKan = reading == "かん" &&
                        prevReading in setOf(
                            "ふつか", "みっか", "よっか", "いつか", "むいか", "なのか",
                            "ようか", "ここのか", "とおか", "とうか", "じゅうよっか",
                            "はつか", "にじゅうよっか", "ねん", "にち", "じ", "ふん",
                            "ぷん", "びょう", "しゅう", "かげつ",
                        )
                    val preferKanjiNenFreq = reading == "とし" && nextReading != null &&
                        (dynamicNumeralCounters[nextReading]?.first?.firstOrNull()?.surface?.let {
                            it.endsWith("回") || it.endsWith("度")
                        } == true || ((nextReading in asciiNumerals || nextReading in dynamicNumerals) &&
                            next2Reading in setOf("かい", "ど")))
                    val preferKanjiKonoDo = prevReading in setOf("この", "その") && reading == "ど"
                    val preferNumHitotsu = reading == "ひと" && nextReading == "つ"
                    val preferKanjiNiItta = prevReading == "に" && reading == "いっ" &&
                        nextReading in setOf("た", "て")
                    val preferVerbNiTe = reading == "に" && nextReading == "て" &&
                        next2Reading in setOf("いる", "い", "いた", "いて", "き", "く", "くる")
                    val preferVerbYonDe = reading == "よん" && nextReading == "で" && !prevIsNumeral
                    val preferKanjiCaseVerb = prevReading in setOf("が", "を", "に", "へ", "から", "より") &&
                        reading in setOf("くる", "いく", "みる", "おく")
                    val preferKanjiLakeHan = reading == "はん" && (prevReading.endsWith('こ') || prevReading.endsWith("いけ") || prevReading.endsWith("かわ"))
                    val preferKanjiGata = reading == "がた" && (prevReading.endsWith("せい") || prevReading.endsWith("さま") || prevReading.endsWith("たち"))

                    val hasNonNumeral = dictList.any { it.roleFlag.base != BaseRole.Numeral }
                    val nextIsAsciiWord = nextReading != null && nextReading in asciiWords
                    val preferPctSignBeforeAscii = prevIsNumeral && reading == "ぱーせんと" && nextIsAsciiWord
                    val isolatedDigitPenalty = !prevIsNumeral && !prevIsNumSep &&
                        !nextIsNumCtx && !nextIsAsciiWord && hasNonNumeral
                    val isPlaceValueInNumCtx = prevIsNumeral && nextIsNumCtx &&
                        reading in setOf(
                            "じゅう", "ひゃく", "びゃく", "ぴゃく", "せん", "ぜん",
                            "まん", "おく", "ちょう",
                        )
                    val allowCounterBoost = prevIsNumeral &&
                        !isPlaceValueInNumCtx &&
                        !preferKanjiDaiNum &&
                        !preferKanjiTimeKan &&
                        dictList.firstOrNull()?.roleFlag?.base !in setOf(
                            BaseRole.ConjParticle, BaseRole.CaseParticle, BaseRole.Aux,
                        )

                    val nextTopIsCounter = nextReading != null &&
                        candsByReading[nextReading]?.firstOrNull()?.roleFlag?.base == BaseRole.Counter
                    val nextAllowsPrefix = (nextReading != null &&
                        nextReading !in setOf(
                            ")", "）", "」", "』", "】", "。", "、", "！", "？",
                            ".", ",", "!", "?", " ", "　",
                        )) || (nextReading == null &&
                        prevReading in setOf("の", "まで", "は", "を", "が", "に", "へ", "も", "と", "から", "ぜひ", "どうぞ", "すべて"))
                    val allowKanaPrefix = (reading == "ご" || reading == "お") &&
                        nextAllowsPrefix &&
                        !(reading == "ご" && (prevIsNumeral || prevIsNumSep || nextTopIsCounter ||
                            prevReading == "ご" || nextReading == "ご")) &&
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
                                priF -= 800.0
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
                        if (preferKanjiNumIkou && it.surface == "以降") {
                            priF += 500.0
                        }
                        if (preferKanjiParenDou && it.surface == "同") {
                            priF += 500.0
                        }
                        if (preferKanjiNoteChuu && it.surface == "注") {
                            priF += 700.0
                        }
                        if (preferKanjiDaiNum && it.surface == "第") {
                            priF += 800.0
                        }
                        if (preferPctSignBeforeAscii && it.surface == "%") {
                            priF += 800.0
                        }
                        if (preferKanjiTimeKan && it.surface == "間") {
                            priF += 800.0
                        }
                        if (preferKanjiNenFreq && it.surface == "年") {
                            priF += 700.0
                        }
                        if (preferKanjiKonoDo && it.surface == "度") {
                            priF += 800.0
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
                        if (preferVerbNiTe && it.roleFlag.base == BaseRole.VerbRenyou) {
                            priF += 700.0
                        }
                        if (preferVerbYonDe && it.roleFlag.base == BaseRole.VerbRenyou) {
                            priF += 900.0
                        }
                        if (preferKanjiCaseVerb && (it.surface == "来る" || it.surface == "行く" || it.surface == "見る" || it.surface == "置く")) {
                            priF += 500.0
                        }
                        if (preferKanjiLakeHan && it.surface == "畔") {
                            priF += 800.0
                        }
                        if (preferKanjiGata && it.surface == "方") {
                            priF += 800.0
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
                        if (it.roleFlag.isUserLearned) {
                            priF += 20_000.0 + (it.priority - Candidate.MIN_LEARNED_PRIORITY).toDouble()
                        }
                        scoredRaw.add(it to priF)
                    }
                    val hasLearned = scoredRaw.any { it.first.roleFlag.isUserLearned }
                    val needsSort = hasLearned || prevIsNumeral || isolatedDigitPenalty || prevIsTe || preferKanaCtxBonus > 0.0 ||
                        preferKanjiWoSugiru || preferKanjiYokuNum || preferKanjiNumKoe || preferKanjiNumIkou || preferKanjiParenDou || preferKanjiNoteChuu || preferKanjiDaiNum || preferKanjiTimeKan || preferKanjiNenFreq || preferKanjiKonoDo || preferNumHitotsu ||
                        preferKanjiNiItta || preferVerbNiTe || preferVerbYonDe || preferKanjiCaseVerb || preferKanjiLakeHan || preferKanjiGata || reading == "ご" || reading == "お" || spanRoleLp != null
                    if (needsSort) {
                        scoredRaw.sortWith(SPAN_ROW_COMPARATOR)
                    }
                    val nonLearnedMaxPriF = scoredRaw.firstOrNull { !it.first.roleFlag.isUserLearned }?.second ?: 0.0
                    val shift = if (nonLearnedMaxPriF > MAX_SPAN_PRIORITY.toDouble()) {
                        nonLearnedMaxPriF - MAX_SPAN_PRIORITY.toDouble()
                    } else {
                        0.0
                    }
                    val scored = scoredRaw.map { (it, p) ->
                        val finalPri = if (it.roleFlag.isUserLearned) {
                            it.priority
                        } else {
                            (p - shift).roundToLong().coerceIn(0L, MAX_SPAN_PRIORITY)
                        }
                        it to finalPri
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
                prevIsVerbRenyouOrAux = role.base == BaseRole.VerbRenyou ||
                    role.base == BaseRole.Aux ||
                    role.base == BaseRole.AuxVerb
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

            val rawScore = path.logProb
            val safeScore = if (rawScore.isNaN() || rawScore.isInfinite()) -99.0f else rawScore
            val cost = (-costScale * safeScore).roundToLong()
            results.add(ConversionResult(segments, 0, cost))
        }

        // 先頭表層文字列で重複排除
        val seenSurfaces = HashSet<String>(fetchNBest)
        val deduped = ArrayList<ConversionResult>(min(results.size, fetchNBest))
        for (res in results) {
            if (seenSurfaces.add(res.topConversion())) {
                deduped.add(res)
                if (deduped.size >= fetchNBest) break
            }
        }

        // 数詞正規化（く月 -> 9月、ついたち -> 1日 等）
        NumeralConverter.normalizeNumeralResults(deduped)
        val t5 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.expandNs += t5 - t4

        if (isCancelled()) return emptyList()
        // Stage (3): PPMI 共起リランキング
        ppmiReranker?.rerankWithLeftContext(deduped, leftContext, isCancelled)
        if (isCancelled()) return emptyList()
        val t6 = if (profile != null) System.nanoTime() else 0L
        if (profile != null) profile.ppmiNs += t6 - t5

        // Rewriter パイプライン
        val finalOut = Rewriter.applyRewriters(input, deduped, nBest, styleRules)
        if (profile != null) profile.rewriterNs += System.nanoTime() - t6
        return finalOut
    }
}
