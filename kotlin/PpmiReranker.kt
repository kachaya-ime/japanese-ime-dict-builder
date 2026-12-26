package ime.engine

import java.io.Closeable
import kotlin.math.max
import kotlin.math.min

/**
 * Stage (3) PPMI / Interpolated Kneser-Ney リランカー（Mode B ハイブリッド DB 対応）。
 *
 * Rust `src/sqlite_dict.rs` の `PpmiReranker` を Pure Kotlin へ完全移植。
 * - 候補単位 `RoleFlag` 参照・`ATTR_PREFER_KANA` 保護（`+250`）
 * - スパン上限 20 候補・優先度ギャップ枝刈り（`1600`）
 * - 固有名詞ハイブリッド（表層優先＋未ヒット時クラス代表フォールバック、数詞は `<数詞>` 維持）
 * - 常駐 `vocabCache` / `scoreCache`
 * - 2-pass 貪欲法（`surfaceBeamWidth < 2`）および前方ビーム探索（`surfaceBeamWidth >= 2`）
 */
class PpmiReranker private constructor(
    private val db: SqliteConnection,
    val numPairs: Int,
    private val hasTrigrams: Boolean,
    private val roleTransPmi: RoleTransTable,
    var contextWindow: Int,
    var pathPpmiWeight: Long,
    var caseFrameWeight: Long,
    var bigramWeight: Long,
    var trigramWeight: Long,
    var rankPenalty: Long,
    var priorityGapWeight: Long,
    var surfaceBeamWidth: Int,
    var pathPriorityWeight: Long,
    var minRerankPriority: Long,
    var roleTransWeight: Long,
    var leftTopicWeight: Long,
    var styleRules: DecoderStyleRules,
) : Closeable {

    // Sentinel for cached "not found" without boxing Optional
    private val vocabCache = HashMap<String, Long>(4096)
    private val vocabQuery: SqliteLongQuery = db.prepareLongQuery("SELECT id FROM vocab WHERE w = ?")

    // Per-id1 sorted adjacency list cache: id1 -> (sorted id2s, scores).
    // rerank_scores is PRIMARY KEY (id1, id2) WITHOUT ROWID with ~3.6 rows/id1 on average,
    // so loading all rows for an id1 via `WHERE id1 IN (...)` is ~100x faster than probing pairs.
    private class AdjList(val id2s: LongArray, val scores: LongArray) {
        fun findScore(id2: Long): Long? {
            val idx = java.util.Arrays.binarySearch(id2s, id2)
            return if (idx >= 0) scores[idx] else null
        }

        companion object {
            val EMPTY = AdjList(LongArray(0), LongArray(0))
        }
    }

    private class RoleTransTable(val numRoles: Int, val scores: ShortArray) {
        fun get(prev: Int, cur: Int): Short =
            if (prev in 0 until numRoles && cur in 0 until numRoles) {
                scores[prev * numRoles + cur]
            } else {
                0
            }
    }

    private val adjCache = HashMap<Long, AdjList>(8192)

    companion object {
        private const val CACHE_MISS_SENTINEL = Long.MIN_VALUE
        private const val MAX_VOCAB_CACHE = 32_768
        private const val MAX_ADJ_CACHE = 16_384
        private const val SQLITE_IN_CHUNK = 400

        private const val MAX_RERANK_CANDIDATES = 8
        private const val MAX_SPAN_RERANK_CANDIDATES = 20
        private const val MAX_SPAN_PRIORITY_GAP = 1600L
        private const val KANA_PREFER_PROTECT_BONUS = 250L
        private const val LEFT_REPEAT_BONUS = 400L
        const val DEFAULT_ROLE_TRANS_WEIGHT = 40L
        const val DEFAULT_LEFT_TOPIC_WEIGHT = 75L

        /**
         * 3 ソース教師データ（8,250,875 遷移）から集計した隣接 `BaseRole` (25x25) 遷移 PMI × 100
         * （Laplace スムージング、`[-600, 400]` クランプ）。
         */
        private val BASE_ROLE_TRANS_PMI: Array<ShortArray> = arrayOf(
            shortArrayOf(-124, -230, -141, -600, -106,  138,  104,  126,  145,  -41, -234, -207,   84,  -48,  -87, -192,   83, -564, -141,   94,  -75,   49,    3,   18, -102),
            shortArrayOf(-200, -600,   65, -600,   31,  -72,  145, -600,  -28,   11,  285,  276,  112,   71,   51, -421,   79, -600, -319,  -11, -188, -117, -161,  -86, -213),
            shortArrayOf(-154, -170, -194, -600, -102,  -23,  -12, -316,   44,  151,   33,   46,  137,  154,  140, -338,   38, -600, -284,  -22,  -72,   41,  -82,  -37,  150),
            shortArrayOf(-202, -377,  -14, -600,  171, -134,    5, -600,  -81,   36,   52,  -13,   15,   32,   25, -372,  -22, -600, -392, -159, -337, -218, -276, -232,   32),
            shortArrayOf( -32, -245, -202,  195,  100,  -47,  -84,  169,   -3, -152, -247, -240,  -28, -179, -179, -366,  -98, -297, -218, -273, -231,  -22, -142,  -48,   73),
            shortArrayOf(  86,  127,   30, -600, -113,   -5,  -41, -600, -181, -368, -361, -383, -228, -209, -335,   38, -166,   83, -116, -133, -177, -275, -140,  -99,   43),
            shortArrayOf(   5,   95,  -12, -600,  127,  -39,  -29, -600, -158, -463, -534, -442, -224, -394, -285,   13, -258,   35, -119, -226, -574, -518, -451, -380,  -71),
            shortArrayOf(  -5,  234,  133, -565,   -9, -397, -373, -600, -283, -244, -417, -379, -366, -289, -308, -304, -378, -412, -600, -454, -509, -509, -472, -538,  -28),
            shortArrayOf( 170,  150,  121, -564, -211, -132,  -68, -600,   -3,  -17,  -97,  -47,  -49,   10,   -5,  -94,  -17,   12, -286,   50, -310,  -56, -130, -222,  -52),
            shortArrayOf(  82,  204,  243, -558, -217, -404, -539, -600,   -3, -145, -352, -323, -299,  -63, -272, -298, -335,  136, -378, -239, -553, -464, -273, -438, -194),
            shortArrayOf( -17, -206, -151,   59,   95,   22,  -17,  386,   75, -157, -463, -433,   70, -260, -109, -372,  -68, -326,  -88, -195, -215,  231, -157, -188,  -65),
            shortArrayOf(-374, -472, -221,  400,  124, -266, -213, -600, -284, -292, -324, -327, -199, -253, -343, -307, -269,   31, -419, -411, -503, -388, -260, -390, -132),
            shortArrayOf( -44, -226, -227,  -63,  180,  -19,  -18,   37,  -33, -190,  -73,  -53,   -7, -165, -256, -105,  -59,   27, -218, -322, -440, -362, -243, -275, -122),
            shortArrayOf(-109,  -84,  -56, -600,  -30,   16,   66, -574,   65,  143,  141,  156,  199,  198,  131, -201,  220, -252, -147,   -7,   28,   27,  -21,  -42,  -78),
            shortArrayOf(-390, -600, -378, -600, -600,  179,   67,  256,  310,  -58, -319, -311,  181, -167,  -94, -315,  -12, -600,   34,  -38, -383, -297,  -64, -175, -422),
            shortArrayOf(-324, -600,   83, -303, -477,   39,   14, -475,   93,  331, -184, -163,   14,   62,  360,   37,   20, -600, -276,  -62,   -7,   20,  -43,   -4,  127),
            shortArrayOf(-365, -564, -498, -600, -241,  107,  184, -477,  -42, -379, -106,  235,   70, -226, -600, -380,  218, -400,  -76,  290, -154, -128,   -9,  -71, -310),
            shortArrayOf( 183,   91,    5, -433, -123,  -78, -128, -339,  -69, -274, -300, -267, -155,  -57, -269,  -37,  -43,  157, -146, -141, -141, -314,  -25, -164,   45),
            shortArrayOf(  63,  134,   18, -600, -270, -132, -123, -600,   87, -411, -272, -230, -316, -268, -387,  -47,  -96,   69,  -54,  356, -131, -110, -199, -143,  -10),
            shortArrayOf(-196, -290, -323, -600, -600, -110, -317, -600, -327, -535, -550, -535, -436, -317, -464, -332, -176,  349,  400,  107, -541, -573, -324, -265, -273),
            shortArrayOf(  -8,   78, -308, -600, -600,   41, -178, -600, -288, -517, -600, -600, -264, -282, -487,   16, -111,   78, -123,  -41,  346, -272, -105,   24,  -89),
            shortArrayOf( 294,    9, -193, -600, -600,   60, -112, -600, -174, -553, -600, -514, -321, -211, -588,  -31, -153,   30, -240, -214, -302, -175, -197,   37, -199),
            shortArrayOf( 105,    9,  -89, -600, -378,    9, -116, -600, -173, -197, -393, -474, -332,  -78, -236, -198,  -76,  193, -211, -140, -274, -438,  400,  -74,   25),
            shortArrayOf( 114,    6, -101, -600, -443,   11, -115, -600, -121, -277, -535, -509, -285, -200, -224,  -33, -130,   96, -127,  173,   83, -280,  -76,  188,   92),
            shortArrayOf(-184,  -90,  135, -600, -315,   58,  -25, -395,  102,  212, -126, -116,   43,  178,  209,  230,  130, -366, -205,   91,  170,  214,  188,  213, -169),
        )

        private val LEFT_PARTICLES = setOf(
            "の", "を", "が", "に", "で", "へ", "と", "から", "は", "も",
        )
        private val SENTENCE_BOUNDARIES = setOf('\n', '\r', '。', '！', '？', '!', '?')

        fun open(
            db: SqliteConnection,
            config: EngineConfig = EngineConfig(),
            styleRules: DecoderStyleRules = DecoderStyleRules(),
        ): PpmiReranker {
            var hasTables = false
            db.rawQuery(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='vocab') " +
                    "AND EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='rerank_scores')"
            ).use { c ->
                if (c.moveToNext()) {
                    hasTables = c.getLong(0) != 0L
                }
            }
            require(hasTables) {
                "Reranker DB does not contain v2 schema tables (vocab / rerank_scores)"
            }

            var numPairs = 0
            db.rawQuery("SELECT value FROM meta WHERE key = 'num_pairs'").use { c ->
                if (c.moveToNext()) {
                    numPairs = c.getString(0).toIntOrNull() ?: 0
                }
            }

            var hasTrigrams = false
            db.rawQuery(
                "SELECT EXISTS(SELECT 1 FROM vocab WHERE w >= '>>' AND w < '>?' LIMIT 1)"
            ).use { c ->
                if (c.moveToNext()) {
                    hasTrigrams = c.getLong(0) != 0L
                }
            }

            var roleTransPmi = defaultRoleTransTable25()
            db.rawQuery("SELECT value FROM meta WHERE key = 'role_trans_pmi'").use { c ->
                if (c.moveToNext()) {
                    parseRoleTransPmi(c.getString(0))?.let { roleTransPmi = it }
                }
            }

            return PpmiReranker(
                db = db,
                numPairs = numPairs,
                hasTrigrams = hasTrigrams,
                roleTransPmi = roleTransPmi,
                contextWindow = max(1, config.contextWindow),
                pathPpmiWeight = max(0L, config.pathPpmiWeight),
                caseFrameWeight = max(0L, config.caseFrameWeight),
                bigramWeight = max(0L, config.bigramWeight),
                trigramWeight = max(0L, config.trigramWeight),
                rankPenalty = max(0L, config.rankPenalty),
                priorityGapWeight = max(0L, config.priorityGapWeight),
                surfaceBeamWidth = config.surfaceBeamWidth,
                pathPriorityWeight = max(0L, config.pathPriorityWeight),
                minRerankPriority = max(0L, config.minRerankPriority),
                roleTransWeight = DEFAULT_ROLE_TRANS_WEIGHT,
                leftTopicWeight = DEFAULT_LEFT_TOPIC_WEIGHT,
                styleRules = styleRules,
            )
        }

        private fun defaultRoleTransTable25(): RoleTransTable {
            val flat = ShortArray(25 * 25)
            for (p in 0 until 25) {
                BASE_ROLE_TRANS_PMI[p].copyInto(flat, destinationOffset = p * 25)
            }
            return RoleTransTable(25, flat)
        }

        private fun parseRoleTransPmi(s: String): RoleTransTable? {
            val parts = s.split(',')
            val len = parts.size
            if (len == 0 || len > 64 * 64) return null
            val n = kotlin.math.sqrt(len.toDouble()).toInt()
            val numRoles = when {
                n * n == len -> n
                (n + 1) * (n + 1) == len -> n + 1
                else -> return null
            }
            if (numRoles !in 1..64) return null
            val scores = ShortArray(len)
            for (i in 0 until len) {
                val v = parts[i].trim().toShortOrNull() ?: return null
                scores[i] = v
            }
            return RoleTransTable(numRoles, scores)
        }

        private fun packPairKey(id1: Long, id2: Long): Long =
            (id1 shl 32) or (id2 and 0xFFFF_FFFFL)

        private fun isLeftParticle(tok: String): Boolean = tok in LEFT_PARTICLES

        private fun isDigitChar(c: Char): Boolean = (c in '0'..'9') || (c in '０'..'９')
    }

    override fun close() {
        vocabQuery.close()
        db.close()
    }

    fun clearCaches() {
        vocabCache.clear()
        adjCache.clear()
    }

    private fun lookupVocabId(word: String): Long {
        val cached = vocabCache[word]
        if (cached != null) return cached
        val found = vocabQuery.queryForStringArg(word) ?: CACHE_MISS_SENTINEL
        vocabCache[word] = found
        return found
    }

    private fun loadAdjListSingle(id1: Long): AdjList {
        val id2s = ArrayList<Long>(8)
        val scores = ArrayList<Long>(8)
        db.rawQuery(
            "SELECT id2, score FROM rerank_scores WHERE id1 = ? ORDER BY id2",
            arrayOf(id1.toString()),
        ).use { c ->
            while (c.moveToNext()) {
                val sc = c.getLong(1)
                if (sc > 0L) {
                    id2s.add(c.getLong(0))
                    scores.add(sc)
                }
            }
        }
        val adj = if (id2s.isEmpty()) {
            AdjList.EMPTY
        } else {
            AdjList(id2s.toLongArray(), scores.toLongArray())
        }
        adjCache[id1] = adj
        return adj
    }

    private fun lookupScore(a: String, b: String): Long? {
        val idA = lookupVocabId(a)
        if (idA == CACHE_MISS_SENTINEL) return null
        val idB = lookupVocabId(b)
        if (idB == CACHE_MISS_SENTINEL) return null
        val minId = if (idA <= idB) idA else idB
        val maxId = if (idA <= idB) idB else idA
        val adj = adjCache[minId] ?: loadAdjListSingle(minId)
        return adj.findScore(maxId)
    }

    /**
     * 1 回の変換で参照しうる全語彙の `vocab.id` と `rerank_scores` ペアを
     * `IN (...)` バッチクエリで一括プリフェッチし、ホットループ中の SQLite 往復と
     * `SQLiteDoneException` を事実上ゼロにする。
     */
    private fun prefetchForBatch(
        results: List<ConversionResult>,
        leftContext: List<String>,
        leftTail: List<String>,
        leftTrailingCase: Pair<String, String>?,
        useTrigrams: Boolean,
    ) {
        val neededWords = HashSet<String>(256)
        val needBg = bigramWeight > 0L

        // 1. Left context tokens
        for (t in leftContext) {
            if (t.isEmpty()) continue
            neededWords.add(t)
            if (needBg) neededWords.add(PpmiUtils.formatBigramKey(t))
        }
        if (leftTrailingCase != null) {
            neededWords.add(PpmiUtils.formatCaseKey(leftTrailingCase.first, leftTrailingCase.second))
        }

        // 2. Collect candidate surfaces, class tokens, bigram keys, and case keys across all paths
        for (res in results) {
            val segs = res.segments
            val n = segs.size
            for (segIdx in 0 until n) {
                val seg = segs[segIdx]
                val hasPerCandRoles = seg.candidateRoles.isNotEmpty()
                val cap = if (hasPerCandRoles) MAX_SPAN_RERANK_CANDIDATES else MAX_RERANK_CANDIDATES
                val rawLimit = min(seg.candidates.size, cap)
                val limit = if (hasPerCandRoles && priorityGapWeight > 0L && rawLimit > 1) {
                    val topPrio = min(seg.candidates[0].priority, Candidate.MAX_DICT_PRIORITY)
                    var eff = 1
                    while (eff < rawLimit) {
                        val p = min(seg.candidates[eff].priority, Candidate.MAX_DICT_PRIORITY)
                        if (topPrio - p > MAX_SPAN_PRIORITY_GAP) break
                        eff++
                    }
                    eff
                } else {
                    rawLimit
                }

                // Check if next segment is a case particle (for case-frame key generation)
                val nextCaseParticle: String? = if (segIdx + 1 < n) {
                    val ns = segs[segIdx + 1]
                    val surf = ns.topSurface
                    if (ns.role.isCaseParticle(surf)) surf else null
                } else {
                    null
                }

                // If segIdx == 0 is a case particle, pair leftTail.last() with it
                if (segIdx == 0 && leftTail.isNotEmpty()) {
                    val surf = seg.topSurface
                    if (seg.role.isCaseParticle(surf)) {
                        val arg = leftTail.last()
                        if (arg.isNotEmpty()) {
                            neededWords.add(PpmiUtils.formatCaseKey(arg, surf))
                        }
                    }
                }

                // Particle bigram key (e.g. >を, >は)
                if (needBg && seg.role.base.isBigramParticle) {
                    val surf = seg.topSurface
                    neededWords.add(surf)
                    neededWords.add(PpmiUtils.formatBigramKey(surf))
                }

                for (ci in 0 until limit) {
                    val cand = seg.candidates[ci]
                    val key = seg.ppmiKeyFor(cand.surface)
                    val base = seg.roleFor(cand.surface).base
                    val cls = base.classToken
                    if (cls != null) {
                        neededWords.add(cls)
                        if (needBg) neededWords.add(PpmiUtils.formatBigramKey(cls))
                        if (nextCaseParticle != null) {
                            neededWords.add(PpmiUtils.formatCaseKey(cls, nextCaseParticle))
                        }
                    }
                    if ((base.isSurfaceContent || base.isProper) && PpmiUtils.isJapaneseSurface(key)) {
                        neededWords.add(key)
                        if (needBg) neededWords.add(PpmiUtils.formatBigramKey(key))
                        if (nextCaseParticle != null) {
                            neededWords.add(PpmiUtils.formatCaseKey(key, nextCaseParticle))
                        }
                    } else if (needBg && base.isBigramParticle) {
                        neededWords.add(cand.surface)
                        neededWords.add(PpmiUtils.formatBigramKey(cand.surface))
                    }
                }
            }
        }

        // 3. Batch-fetch missing vocab IDs into vocabCache
        val missingWords = ArrayList<String>()
        for (w in neededWords) {
            if (!vocabCache.containsKey(w)) {
                missingWords.add(w)
            }
        }
        if (missingWords.isNotEmpty()) {
            var from = 0
            while (from < missingWords.size) {
                val to = min(from + SQLITE_IN_CHUNK, missingWords.size)
                val chunk = missingWords.subList(from, to)
                val placeholders = chunk.joinToString(",") { "?" }
                val sql = "SELECT w, id FROM vocab WHERE w IN ($placeholders)"
                db.rawQuery(sql, chunk.toTypedArray()).use { c ->
                    while (c.moveToNext()) {
                        vocabCache[c.getString(0)] = c.getLong(1)
                    }
                }
                for (w in chunk) {
                    if (!vocabCache.containsKey(w)) {
                        vocabCache[w] = CACHE_MISS_SENTINEL
                    }
                }
                from = to
            }
        }

        // 4. Collect all uncached existing vocab IDs for this batch
        val missingIds = ArrayList<Long>(neededWords.size)
        val seenMissing = HashSet<Long>(neededWords.size)
        for (w in neededWords) {
            val id = vocabCache[w]
            if (id != null && id != CACHE_MISS_SENTINEL && !adjCache.containsKey(id)) {
                if (seenMissing.add(id)) {
                    missingIds.add(id)
                }
            }
        }
        if (missingIds.isEmpty()) return

        // 5. Batch-fetch sorted adjacency lists via `WHERE id1 IN (...)` (no Cartesian product!)
        missingIds.sort()
        var from = 0
        while (from < missingIds.size) {
            val to = min(from + SQLITE_IN_CHUNK, missingIds.size)
            val chunk = missingIds.subList(from, to)
            val placeholders = chunk.joinToString(",") { "?" }
            val args = Array(chunk.size) { idx -> chunk[idx].toString() }
            val sql = "SELECT id1, id2, score FROM rerank_scores " +
                "WHERE id1 IN ($placeholders) ORDER BY id1, id2"

            var curId1 = Long.MIN_VALUE
            val curId2s = ArrayList<Long>(32)
            val curScores = ArrayList<Long>(32)
            fun flushCurrent() {
                if (curId1 != Long.MIN_VALUE) {
                    adjCache[curId1] = if (curId2s.isEmpty()) {
                        AdjList.EMPTY
                    } else {
                        AdjList(curId2s.toLongArray(), curScores.toLongArray())
                    }
                    curId2s.clear()
                    curScores.clear()
                }
            }

            db.rawQuery(sql, args).use { c ->
                while (c.moveToNext()) {
                    val sc = c.getLong(2)
                    if (sc <= 0L) continue
                    val id1 = c.getLong(0)
                    val id2 = c.getLong(1)
                    if (id1 != curId1) {
                        flushCurrent()
                        curId1 = id1
                    }
                    curId2s.add(id2)
                    curScores.add(sc)
                }
            }
            flushCurrent()

            for (id in chunk) {
                if (!adjCache.containsKey(id)) {
                    adjCache[id] = AdjList.EMPTY
                }
            }
            from = to
        }
    }

    private fun hasVocabOrBigram(word: String): Boolean {
        if (lookupVocabId(word) != CACHE_MISS_SENTINEL) return true
        val bgKey = PpmiUtils.formatBigramKey(word)
        return lookupVocabId(bgKey) != CACHE_MISS_SENTINEL
    }

    /**
     * `InputConnection.getTextBeforeCursor(...)` 等から取得したカーソル左側の生文字列から、
     * Sudachi を使わずに `vocab` テーブルのみで左文脈トークン列を軽量抽出する。
     */
    fun extractLeftContext(textBeforeCursor: String, maxContentTokens: Int = 16): List<String> {
        if (textBeforeCursor.isEmpty() || maxContentTokens <= 0) return emptyList()

        var boundaryIdx = -1
        for (i in textBeforeCursor.length - 1 downTo 0) {
            if (textBeforeCursor[i] in SENTENCE_BOUNDARIES) {
                boundaryIdx = i
                break
            }
        }
        val afterBoundary = if (boundaryIdx >= 0) {
            textBeforeCursor.substring(boundaryIdx + 1)
        } else {
            textBeforeCursor
        }
        val trimmed = afterBoundary.trim()
        if (trimmed.isEmpty()) return emptyList()

        val totalCp = trimmed.codePointCount(0, trimmed.length)
        val startCp = max(0, totalCp - 128)
        val tailStartUtf16 = trimmed.offsetByCodePoints(0, startCp)
        val tailStr = trimmed.substring(tailStartUtf16)

        val n = tailStr.codePointCount(0, tailStr.length)
        val offsets = IntArray(n + 1)
        val codePoints = IntArray(n)
        var utf16 = 0
        for (i in 0 until n) {
            offsets[i] = utf16
            val cp = tailStr.codePointAt(utf16)
            codePoints[i] = cp
            utf16 += Character.charCount(cp)
        }
        offsets[n] = tailStr.length

        val revTokens = ArrayList<String>()
        var contentCount = 0
        var end = n
        val maxWordChars = 8

        while (end > 0 && contentCount < maxContentTokens) {
            // 1) 末尾が 2 文字助詞「から」
            if (end >= 2 && codePoints[end - 2] == 'か'.code && codePoints[end - 1] == 'ら'.code) {
                revTokens.add("から")
                end -= 2
                continue
            }
            // 2) 末尾が 1 文字の格助詞・係助詞
            val lastCp = codePoints[end - 1]
            val lastChar = if (lastCp <= 0xFFFF) lastCp.toChar() else '\u0000'
            if (lastChar == 'の' || lastChar == 'を' || lastChar == 'が' ||
                lastChar == 'に' || lastChar == 'で' || lastChar == 'へ' ||
                lastChar == 'と' || lastChar == 'は' || lastChar == 'も'
            ) {
                var matchedLen = 0
                var matchedSub: String? = null
                val maxL = min(end, maxWordChars)
                for (len in maxL downTo 2) {
                    val sub = tailStr.substring(offsets[end - len], offsets[end])
                    if (PpmiUtils.isJapaneseSurface(sub) && hasVocabOrBigram(sub)) {
                        matchedLen = len
                        matchedSub = sub
                        break
                    }
                }
                if (matchedSub != null) {
                    revTokens.add(matchedSub)
                    contentCount++
                    end -= matchedLen
                } else {
                    revTokens.add(lastChar.toString())
                    end -= 1
                }
                continue
            }
            // 3) 数字の連続 -> <数詞>
            if (lastCp <= 0xFFFF && isDigitChar(lastChar)) {
                var s = end - 1
                while (s > 0 && codePoints[s - 1] <= 0xFFFF && isDigitChar(codePoints[s - 1].toChar())) {
                    s--
                }
                revTokens.add(PpmiUtils.CLASS_NUMERAL)
                contentCount++
                end = s
                continue
            }
            // 4) 逆方向最長一致（最大 8 文字 -> 1 文字）
            val maxL = min(end, maxWordChars)
            var foundLen = 0
            var foundSub: String? = null
            for (len in maxL downTo 1) {
                val sub = tailStr.substring(offsets[end - len], offsets[end])
                if (PpmiUtils.isJapaneseSurface(sub) && hasVocabOrBigram(sub)) {
                    foundLen = len
                    foundSub = sub
                    break
                }
            }
            if (foundSub != null) {
                revTokens.add(foundSub)
                contentCount++
                end -= foundLen
            } else {
                end -= 1
            }
        }

        revTokens.reverse()
        val firstContent = revTokens.indexOfFirst { !isLeftParticle(it) }
        return when {
            firstContent <= 0 -> revTokens
            else -> revTokens.subList(firstContent, revTokens.size).toList()
        }
    }

    fun rerank(results: MutableList<ConversionResult>) {
        rerankWithLeftContext(results, emptyList())
    }

    fun rerankWithLeftContext(
        results: MutableList<ConversionResult>,
        leftContext: List<String>,
    ) {
        if (vocabCache.size > MAX_VOCAB_CACHE) vocabCache.clear()
        if (adjCache.size > MAX_ADJ_CACHE) adjCache.clear()

        val leftContentAll = leftContext.filter { it.isNotEmpty() && !isLeftParticle(it) }
        val leftSurfaceSet = HashSet<String>()
        for (t in leftContentAll) {
            if (!PpmiUtils.isClassToken(t)) leftSurfaceSet.add(t)
        }
        val leftTopicWords = ArrayList<String>(min(16, leftContentAll.size))
        val seenTopic = HashSet<String>(32)
        for (idx in leftContentAll.indices.reversed()) {
            val t = leftContentAll[idx]
            if (!PpmiUtils.isClassToken(t) && seenTopic.add(t)) {
                leftTopicWords.add(t)
                if (leftTopicWords.size >= 16) break
            }
        }
        val leftTail = if (leftContentAll.size > contextWindow) {
            leftContentAll.subList(leftContentAll.size - contextWindow, leftContentAll.size)
        } else {
            leftContentAll
        }
        val leftBgTokens = leftContext.filter { it.isNotEmpty() }.map { t ->
            t to (!isLeftParticle(t) && !PpmiUtils.isClassToken(t))
        }
        val leftBg1 = leftBgTokens.lastOrNull()
        val leftBg2 = if (leftBgTokens.size >= 2) leftBgTokens[leftBgTokens.size - 2] else null
        val leftTrailingCase: Pair<String, String>? = if (leftBgTokens.size >= 2) {
            val pTok = leftBgTokens[leftBgTokens.size - 1].first
            val aTok = leftBgTokens[leftBgTokens.size - 2].first
            if (PpmiUtils.isCaseParticleSurface(pTok) && !isLeftParticle(aTok)) {
                aTok to pTok
            } else {
                null
            }
        } else {
            null
        }

        val effectiveTrigramWeight = if (hasTrigrams) trigramWeight else 0L
        prefetchForBatch(results, leftContext, leftTail, leftTrailingCase, effectiveTrigramWeight > 0L)
        rerankWithLeftContextImpl(
            results = results,
            leftTail = leftTail,
            leftSurfaceSet = leftSurfaceSet,
            leftTopicWords = leftTopicWords,
            leftBgTokens = leftBgTokens,
            leftBg1 = leftBg1,
            leftBg2 = leftBg2,
            leftTrailingCase = leftTrailingCase,
            effectiveTrigramWeight = effectiveTrigramWeight,
        )
    }

    private fun rerankWithLeftContextImpl(
        results: MutableList<ConversionResult>,
        leftTail: List<String>,
        leftSurfaceSet: Set<String>,
        leftTopicWords: List<String>,
        leftBgTokens: List<Pair<String, Boolean>>,
        leftBg1: Pair<String, Boolean>?,
        leftBg2: Pair<String, Boolean>?,
        leftTrailingCase: Pair<String, String>?,
        effectiveTrigramWeight: Long,
    ) {
        val pathScores = ArrayList<Pair<Long, Int>>(results.size)

        for (pathIdx in results.indices) {
            val res = results[pathIdx]
            val segs = res.segments
            val n = segs.size
            if (n == 0) {
                pathScores.add(res.totalCost to pathIdx)
                continue
            }
            if (n < 2 && leftTail.isEmpty() && leftBgTokens.isEmpty()) {
                applyVerbStyleByContext(segs)
                pathScores.add(res.totalCost to pathIdx)
                continue
            }

            val contentIndices = ArrayList<Int>(n)
            val contextTokens = arrayOfNulls<String>(n)
            for (idx in 0 until n) {
                val s = segs[idx]
                val tok = when (val cls = s.role.base.coocClass) {
                    PpmiUtils.CoocPosClass.Exclude -> null
                    is PpmiUtils.CoocPosClass.ClassToken -> {
                        if (s.candidateRoles.isNotEmpty() && cls.token != PpmiUtils.CLASS_NUMERAL) {
                            val key = s.candidates.firstOrNull()?.let { s.ppmiKeyFor(it.surface) }
                            if (key != null && PpmiUtils.isJapaneseSurface(key)) key else cls.token
                        } else {
                            cls.token
                        }
                    }
                    PpmiUtils.CoocPosClass.Surface -> {
                        val key = s.candidates.firstOrNull()?.let { s.ppmiKeyFor(it.surface) }
                        if (key != null && PpmiUtils.isJapaneseSurface(key)) key else null
                    }
                }
                val hasSpanSurfaceCand = s.candidateRoles.isNotEmpty() &&
                    s.candidates.size >= 2 &&
                    s.candidates.take(6).any { c -> s.roleFor(c.surface).base.isSurfaceContent }
                if (tok != null || hasSpanSurfaceCand) {
                    contentIndices.add(idx)
                }
                contextTokens[idx] = tok
            }

            val hasParticleForBigram = bigramWeight > 0L && n >= 2 && segs.any {
                it.role.base.isBigramParticle
            }
            if (contentIndices.isEmpty() ||
                (contentIndices.size < 2 && leftTail.isEmpty() && leftBgTokens.isEmpty() && !hasParticleForBigram)
            ) {
                applyVerbStyleByContext(segs)
                pathScores.add(res.totalCost to pathIdx)
                continue
            }

            val caseSlots = Array(n) { ArrayList<Pair<String, Boolean>>() }
            for (segIdx in contentIndices) {
                val s = segs[segIdx]
                val hasSpanPred = s.role.canPred ||
                    s.candidates.take(6).any { c -> s.roleFor(c.surface).canPred }
                if (hasSpanPred) {
                    val found = findPrecedingCaseSlots(segs, contextTokens, leftTail, leftTrailingCase, segIdx)
                    for ((arg, particle) in found) {
                        caseSlots[segIdx].add(
                            PpmiUtils.formatCaseKey(arg, particle) to PpmiUtils.isClassToken(arg)
                        )
                    }
                }
            }

            val hasBgOrTg = (bigramWeight > 0L || (hasTrigrams && trigramWeight > 0L)) && (n >= 2 || leftBgTokens.isNotEmpty())
            val initBgTokens: Array<Pair<String, Boolean>?> = if (hasBgOrTg) {
                Array(n) { idx ->
                    val s = segs[idx]
                    when (val cls = s.role.base.coocClass) {
                        PpmiUtils.CoocPosClass.Surface -> {
                            val key = s.candidates.firstOrNull()?.let { s.ppmiKeyFor(it.surface) }
                            if (key != null && PpmiUtils.isJapaneseSurface(key)) key to true else null
                        }
                        is PpmiUtils.CoocPosClass.ClassToken -> {
                            if (s.candidateRoles.isNotEmpty() && cls.token != PpmiUtils.CLASS_NUMERAL) {
                                val key = s.candidates.firstOrNull()?.let { s.ppmiKeyFor(it.surface) }
                                if (key != null && PpmiUtils.isJapaneseSurface(key)) {
                                    key to true
                                } else {
                                    cls.token to false
                                }
                            } else {
                                cls.token to false
                            }
                        }
                        PpmiUtils.CoocPosClass.Exclude -> {
                            if (s.role.base.isBigramParticle) s.topSurface to false else null
                        }
                    }
                }
            } else {
                emptyArray()
            }

            // Step 1: パス内表記最適化（前方ビーム探索 or 2-pass 貪欲法）
            if (surfaceBeamWidth >= 2) {
                runSurfaceBeamSearch(
                    segs = segs,
                    contentIndices = contentIndices,
                    contextTokens = contextTokens,
                    caseSlots = caseSlots,
                    leftTail = leftTail,
                    leftSurfaceSet = leftSurfaceSet,
                    leftTopicWords = leftTopicWords,
                    leftBg1 = leftBg1,
                    leftBg2 = leftBg2,
                    leftTrailingCase = leftTrailingCase,
                    hasBgOrTg = hasBgOrTg,
                )
            } else {
                runTwoPassGreedy(
                    segs = segs,
                    contentIndices = contentIndices,
                    contextTokens = contextTokens,
                    caseSlots = caseSlots,
                    initBgTokens = initBgTokens,
                    leftTail = leftTail,
                    leftSurfaceSet = leftSurfaceSet,
                    leftBg1 = leftBg1,
                    leftBg2 = leftBg2,
                    leftTrailingCase = leftTrailingCase,
                    hasBgOrTg = hasBgOrTg,
                )
            }

            // Step 1.5: 文脈依存の本動詞漢字化・補助動詞ひらがな化
            applyVerbStyleByContext(segs)

            // Step 2: パス間リランキング用スコア算出
            val finalSurfaces = ArrayList<String?>(contentIndices.size)
            for (segIdx in contentIndices) {
                val s = segs[segIdx]
                val first = s.candidates.firstOrNull()
                val tok: String? = if (first != null) {
                    when (s.roleFor(first.surface).base) {
                        BaseRole.Suffix,
                        BaseRole.Counter,
                        BaseRole.Numeral,
                        BaseRole.OtherParticle,
                        BaseRole.CaseParticle,
                        BaseRole.TopicParticle,
                        BaseRole.ConjParticle,
                        BaseRole.Aux,
                        BaseRole.AuxVerb,
                        BaseRole.Interjection,
                        BaseRole.Symbol -> null
                        else -> {
                            val key = s.ppmiKeyFor(first.surface)
                            if (PpmiUtils.isJapaneseSurface(key)) key else null
                        }
                    }
                } else {
                    null
                }
                finalSurfaces.add(tok)
            }

            var pathPpmiSum = 0L
            for (posInContent in contentIndices.indices) {
                val pred = finalSurfaces[posInContent] ?: continue
                val segIdx = contentIndices[posInContent]
                for ((caseKey, isCls) in caseSlots[segIdx]) {
                    if (!isCls) {
                        val cs = lookupScore(caseKey, pred)
                        if (cs != null) pathPpmiSum += cs * caseFrameWeight
                    }
                }
            }
            if (leftSurfaceSet.isNotEmpty()) {
                for (tCur in finalSurfaces) {
                    if (tCur != null && tCur in leftSurfaceSet) {
                        pathPpmiSum += LEFT_REPEAT_BONUS
                    }
                }
            }
            if (leftTail.isNotEmpty()) {
                val lLen = leftTail.size
                val takeN = min(contextWindow, finalSurfaces.size)
                for (i in 0 until takeN) {
                    val tCur = finalSurfaces[i] ?: continue
                    val takeLeft = min(contextWindow - i, lLen)
                    for (k in (lLen - takeLeft) until lLen) {
                        val lTok = leftTail[k]
                        if (lTok.isEmpty() || PpmiUtils.isClassToken(lTok) || lTok == tCur) continue
                        val sc = lookupScore(lTok, tCur)
                        if (sc != null) pathPpmiSum += sc
                    }
                }
            }
            for (i in finalSurfaces.indices) {
                val t1 = finalSurfaces[i] ?: continue
                val end = min(i + contextWindow + 1, finalSurfaces.size)
                for (j in (i + 1) until end) {
                    val t2 = finalSurfaces[j] ?: continue
                    if (t1 == t2) continue
                    val sc = lookupScore(t1, t2)
                    if (sc != null) pathPpmiSum += sc
                }
            }

            if (hasBgOrTg) {
                val bgTokens = Array<Pair<String, Boolean>?>(n) { idx ->
                    val s = segs[idx]
                    val first = s.candidates.firstOrNull()
                    if (first != null) {
                        val base = s.roleFor(first.surface).base
                        when {
                            base == BaseRole.Numeral -> PpmiUtils.CLASS_NUMERAL to false
                            base.isBigramParticle -> first.surface to false
                            base.isSurfaceContent || base.isProper -> {
                                val k = s.ppmiKeyFor(first.surface)
                                if (PpmiUtils.isJapaneseSurface(k)) {
                                    k to true
                                } else {
                                    base.classToken?.let { it to false }
                                }
                            }
                            else -> null
                        }
                    } else {
                        null
                    }
                }

                if (bigramWeight > 0L && leftBg1 != null && bgTokens[0] != null) {
                    val (pTok, pSurf) = leftBg1
                    val (cTok, cSurf) = bgTokens[0]!!
                    if (pSurf || cSurf) {
                        val bs = lookupScore(PpmiUtils.formatBigramKey(pTok), cTok)
                        if (bs != null) pathPpmiSum += bs * bigramWeight
                    }
                }
                if (hasTrigrams && trigramWeight > 0L && leftBg2 != null && leftBg1 != null && bgTokens[0] != null) {
                    val (p2Tok, p2Surf) = leftBg2
                    val (p1Tok, _) = leftBg1
                    val (cTok, cSurf) = bgTokens[0]!!
                    if ((p2Surf || PpmiUtils.isClassToken(p2Tok)) && (cSurf || PpmiUtils.isClassToken(cTok))) {
                        val ts = lookupScore(PpmiUtils.formatTrigramKey(p2Tok, p1Tok), cTok)
                        if (ts != null) pathPpmiSum += ts * trigramWeight
                    }
                }
                if (hasTrigrams && trigramWeight > 0L && n >= 2 && leftBg1 != null && bgTokens[0] != null && bgTokens[1] != null) {
                    val (p2Tok, p2Surf) = leftBg1
                    val (p1Tok, _) = bgTokens[0]!!
                    val (cTok, cSurf) = bgTokens[1]!!
                    if ((p2Surf || PpmiUtils.isClassToken(p2Tok)) && (cSurf || PpmiUtils.isClassToken(cTok))) {
                        val ts = lookupScore(PpmiUtils.formatTrigramKey(p2Tok, p1Tok), cTok)
                        if (ts != null) pathPpmiSum += ts * trigramWeight
                    }
                }
                for (i in 0 until (n - 1)) {
                    val cur = bgTokens[i]
                    val next = bgTokens[i + 1]
                    if (bigramWeight > 0L && cur != null && next != null && (cur.second || next.second)) {
                        val bs = lookupScore(PpmiUtils.formatBigramKey(cur.first), next.first)
                        if (bs != null) pathPpmiSum += bs * bigramWeight
                    }
                    if (hasTrigrams && trigramWeight > 0L && i >= 1) {
                        val prev = bgTokens[i - 1]
                        if (prev != null && cur != null && next != null &&
                            (prev.second || PpmiUtils.isClassToken(prev.first)) &&
                            (next.second || PpmiUtils.isClassToken(next.first))
                        ) {
                            val ts = lookupScore(PpmiUtils.formatTrigramKey(prev.first, cur.first), next.first)
                            if (ts != null) pathPpmiSum += ts * trigramWeight
                        }
                    }
                }
            }

            var pathPriorityGapSum = 0L
            if (pathPriorityWeight > 0L) {
                for (s in segs) {
                    val first = s.candidates.firstOrNull() ?: continue
                    val p = min(first.priority, Candidate.MAX_DICT_PRIORITY)
                    pathPriorityGapSum += max(0L, Candidate.MAX_DICT_PRIORITY - p)
                }
            }

            val adjustedCost = res.totalCost -
                pathPpmiSum * pathPpmiWeight +
                pathPriorityGapSum * pathPriorityWeight
            pathScores.add(adjustedCost to pathIdx)
        }

        // Step 3: adjustedCost 昇順で N-best パスを再ソート
        if (results.size >= 2) {
            pathScores.sortWith(compareBy<Pair<Long, Int>> { it.first }.thenBy { it.second })
            val original = results.toList()
            for (i in results.indices) {
                results[i] = original[pathScores[i].second]
            }
        }
    }

    private fun findPrecedingCaseSlots(
        segments: List<ConversionSegment>,
        contextTokens: Array<String?>,
        leftTail: List<String>,
        leftTrailingCase: Pair<String, String>?,
        segIdx: Int,
    ): List<Pair<String, String>> {
        val out = ArrayList<Pair<String, String>>(3)
        var j = segIdx
        var reachedStart = true
        while (j > 0 && out.size < 3) {
            j--
            val s = segments[j]
            val sb = s.role.base
            if (sb.isClauseBoundary || sb.isStrictPredicate) {
                reachedStart = false
                break
            }
            val surf = s.topSurface
            if (s.role.isCaseParticle(surf)) {
                if (j > 0) {
                    val arg = contextTokens[j - 1]
                    if (arg != null) out.add(arg to surf)
                } else {
                    val arg = leftTail.lastOrNull()?.takeIf { it.isNotEmpty() }
                    if (arg != null) out.add(arg to surf)
                }
            }
        }
        if (reachedStart && out.size < 3 && leftTrailingCase != null) {
            out.add(leftTrailingCase)
        }
        return out
    }

    private fun applyVerbStyleByContext(segments: MutableList<ConversionSegment>) {
        val cfg = styleRules.verbStyleByContext
        if (cfg.targetPosPrefix.isEmpty()) return
        for (segIdx in 1 until segments.size) {
            val prev = segments[segIdx - 1]
            val prevBase = prev.role.base
            val prevSurf = prev.topSurface
            val isCaseParticle = prevBase == BaseRole.CaseParticle
            val isTeParticle = prevBase == BaseRole.ConjParticle && (prevSurf == "て" || prevSurf == "で")
            if (!isCaseParticle && !isTeParticle) continue

            val prevIsWo = prevSurf == "を"
            val seg = segments[segIdx]
            val roleIsVerbOrAux = seg.role.base.isVerbOrAux ||
                seg.candidateRoles.values.any { rf -> RoleFlag.fromByte(rf).base.isVerbOrAux }
            if (!roleIsVerbOrAux || seg.candidates.size < 2) {
                continue
            }
            if (seg.candidates[0].priority > Candidate.MAX_DICT_PRIORITY) continue

            if (isCaseParticle && seg.candidates[0].surface == seg.reading) {
                var kanjiIdx = -1
                for (idx in 1 until seg.candidates.size) {
                    val surf = seg.candidates[idx].surface
                    if (!PpmiUtils.isJapaneseSurface(surf) || surf == seg.reading) continue
                    val base = seg.ppmiKeyFor(surf)
                    val ok = base in cfg.mainVerbKanjiAnyCase ||
                        (!prevIsWo && base in cfg.mainVerbKanjiNonWo)
                    if (ok) {
                        kanjiIdx = idx
                        break
                    }
                }
                if (kanjiIdx > 0) {
                    val chosen = seg.candidates.removeAt(kanjiIdx)
                    seg.candidates.add(0, chosen)
                }
            } else if (isTeParticle && seg.candidates[0].surface != seg.reading) {
                val topBase = seg.ppmiKeyFor(seg.candidates[0].surface)
                if (topBase in cfg.auxVerbHiraganaAfterTe) {
                    var hiraIdx = -1
                    for (idx in 1 until seg.candidates.size) {
                        if (seg.candidates[idx].surface == seg.reading) {
                            hiraIdx = idx
                            break
                        }
                    }
                    if (hiraIdx > 0) {
                        val chosen = seg.candidates.removeAt(hiraIdx)
                        seg.candidates.add(0, chosen)
                    }
                }
            }
        }
    }

    private sealed interface BeamCaseSource {
        data class Segment(val argIdx: Int, val particle: String) : BeamCaseSource
        data class LeftLast(val particle: String) : BeamCaseSource
        data class Fixed(val key: String) : BeamCaseSource
    }

    private data class BgToken(val tok: String, val cls: String?, val isSurface: Boolean)

    private class BeamState(
        val score: Long,
        val choices: IntArray,
        val recentContent: List<Pair<String, String?>>,
        val prev2Bg: BgToken?,
        val prevBg: BgToken?,
        val prevRole: Int,
    )

    private fun runSurfaceBeamSearch(
        segs: MutableList<ConversionSegment>,
        contentIndices: List<Int>,
        contextTokens: Array<String?>,
        caseSlots: Array<ArrayList<Pair<String, Boolean>>>,
        leftTail: List<String>,
        leftSurfaceSet: Set<String>,
        leftTopicWords: List<String>,
        leftBg1: Pair<String, Boolean>?,
        leftBg2: Pair<String, Boolean>?,
        leftTrailingCase: Pair<String, String>?,
        hasBgOrTg: Boolean,
    ) {
        val n = segs.size
        val initRecent = leftTail.takeLast(contextWindow).map { it to (null as String?) }

        val predCaseSources = Array(n) { ArrayList<BeamCaseSource>() }
        for (segIdx in 0 until n) {
            val sCur = segs[segIdx]
            val hasSpanPred = sCur.role.canPred ||
                sCur.candidates.take(6).any { c -> sCur.roleFor(c.surface).canPred }
            if (!hasSpanPred) continue

            var j = segIdx
            var reachedStart = true
            while (j > 0 && predCaseSources[segIdx].size < 3) {
                j--
                val s = segs[j]
                val sb = s.role.base
                if (sb.isClauseBoundary || sb.isStrictPredicate) {
                    reachedStart = false
                    break
                }
                if (s.role.isCaseParticle(s.topSurface)) {
                    val particle = s.topSurface
                    if (j > 0 && contextTokens[j - 1] != null) {
                        predCaseSources[segIdx].add(BeamCaseSource.Segment(j - 1, particle))
                    } else if (j == 0 && leftTail.isNotEmpty()) {
                        predCaseSources[segIdx].add(BeamCaseSource.LeftLast(particle))
                    }
                }
            }
            if (reachedStart && predCaseSources[segIdx].size < 3 && leftTrailingCase != null) {
                predCaseSources[segIdx].add(
                    BeamCaseSource.Fixed(
                        PpmiUtils.formatCaseKey(leftTrailingCase.first, leftTrailingCase.second)
                    )
                )
            }
        }

        val initPrevRole = leftBg1?.let { (t, isSurf) ->
            when {
                PpmiUtils.isCaseParticleSurface(t) -> BaseRole.CaseParticle.code
                t == "は" || t == "も" -> BaseRole.TopicParticle.code
                t == PpmiUtils.CLASS_NUMERAL -> BaseRole.Numeral.code
                isSurf -> BaseRole.Noun.code
                else -> -1
            }
        } ?: -1
        var beam = mutableListOf(
            BeamState(
                score = 0L,
                choices = IntArray(0),
                recentContent = initRecent,
                prev2Bg = leftBg2?.let { BgToken(it.first, null, it.second) },
                prevBg = leftBg1?.let { BgToken(it.first, null, it.second) },
                prevRole = initPrevRole,
            )
        )

        for (segIdx in 0 until n) {
            val seg = segs[segIdx]
            val posClass = seg.role.base.coocClass
            val hasPerCandRoles = seg.candidateRoles.isNotEmpty()
            val isLearned = (seg.candidates.firstOrNull()?.priority ?: 0L) > Candidate.MAX_DICT_PRIORITY
            val branchLimit = if (!isLearned &&
                seg.candidates.size >= 2 &&
                (hasPerCandRoles || posClass == PpmiUtils.CoocPosClass.Surface)
            ) {
                val cap = if (hasPerCandRoles) MAX_SPAN_RERANK_CANDIDATES else MAX_RERANK_CANDIDATES
                val rawLimit = min(seg.candidates.size, cap)
                if (hasPerCandRoles && priorityGapWeight > 0L) {
                    val topPrio = min(seg.candidates[0].priority, Candidate.MAX_DICT_PRIORITY)
                    var eff = 1
                    while (eff < rawLimit) {
                        val p = min(seg.candidates[eff].priority, Candidate.MAX_DICT_PRIORITY)
                        if (topPrio - p > MAX_SPAN_PRIORITY_GAP) break
                        eff++
                    }
                    eff
                } else {
                    rawLimit
                }
            } else {
                min(1, seg.candidates.size)
            }

            val nextBeam = ArrayList<BeamState>(beam.size * max(1, branchLimit))

            for (state in beam) {
                if (branchLimit == 0) {
                    val nextChoices = state.choices.copyOf(state.choices.size + 1)
                    nextChoices[state.choices.size] = 0
                    nextBeam.add(
                        BeamState(
                            score = state.score,
                            choices = nextChoices,
                            recentContent = state.recentContent,
                            prev2Bg = state.prevBg,
                            prevBg = null,
                            prevRole = -1,
                        )
                    )
                    continue
                }

                val caseKeys = ArrayList<String>(predCaseSources[segIdx].size)
                for (src in predCaseSources[segIdx]) {
                    when (src) {
                        is BeamCaseSource.Segment -> {
                            val argSeg = segs[src.argIdx]
                            val ch = state.choices[src.argIdx]
                            val c = argSeg.candidates.getOrNull(ch)
                            val argTok: String? = if (c != null) {
                                val base = argSeg.roleFor(c.surface).base
                                when {
                                    base == BaseRole.Numeral -> PpmiUtils.CLASS_NUMERAL
                                    base.isSurfaceContent || base.isProper -> {
                                        val k = argSeg.ppmiKeyFor(c.surface)
                                        if (PpmiUtils.isJapaneseSurface(k)) k else base.classToken
                                    }
                                    else -> null
                                }
                            } else {
                                null
                            }
                            if (argTok != null) {
                                caseKeys.add(PpmiUtils.formatCaseKey(argTok, src.particle))
                            }
                        }
                        is BeamCaseSource.LeftLast -> {
                            val arg = leftTail.lastOrNull()
                            if (arg != null) {
                                caseKeys.add(PpmiUtils.formatCaseKey(arg, src.particle))
                            }
                        }
                        is BeamCaseSource.Fixed -> caseKeys.add(src.key)
                    }
                }

                for (candIdx in 0 until branchLimit) {
                    val cand = seg.candidates[candIdx]
                    var delta = 0L

                    if (branchLimit >= 2) {
                        if (priorityGapWeight > 0L) {
                            delta += min(cand.priority, Candidate.MAX_DICT_PRIORITY) * priorityGapWeight
                        } else {
                            delta -= candIdx.toLong() * rankPenalty
                        }
                    }

                    val skipRare = minRerankPriority > 0L && candIdx > 0 && cand.priority < minRerankPriority
                    val candRole = seg.roleFor(cand.surface)
                    val curRoleIdx = candRole.base.code
                    if (roleTransWeight > 0L && state.prevRole >= 0) {
                        delta += roleTransPmi.get(state.prevRole, curRoleIdx).toLong() * roleTransWeight / 100L
                    }
                    if (candRole.preferKana &&
                        !PpmiUtils.isJapaneseSurface(seg.ppmiKeyFor(cand.surface))
                    ) {
                        delta += KANA_PREFER_PROTECT_BONUS
                    }

                    val base = candRole.base
                    val k = seg.ppmiKeyFor(cand.surface)
                    val kJp = PpmiUtils.isJapaneseSurface(k)
                    val clsOpt = base.classToken
                    val isProper = base.isProper
                    val curContentTok: String? = when {
                        base == BaseRole.Numeral -> PpmiUtils.CLASS_NUMERAL
                        (base.isSurfaceContent || isProper) && kJp -> k
                        isProper -> clsOpt
                        else -> null
                    }
                    val curContentCls: String? = if (isProper && kJp) clsOpt else null
                    val allowCasePred = candRole.canPred
                    val curBg: BgToken? = if (hasBgOrTg) {
                        when {
                            base == BaseRole.Numeral -> BgToken(PpmiUtils.CLASS_NUMERAL, null, false)
                            (base.isSurfaceContent || isProper) && kJp -> BgToken(k, curContentCls, true)
                            isProper && clsOpt != null -> BgToken(clsOpt, null, false)
                            base.isBigramParticle -> BgToken(cand.surface, null, false)
                            else -> null
                        }
                    } else {
                        null
                    }

                    if (!skipRare) {
                        if (curContentTok != null) {
                            val curIsClassOnly = PpmiUtils.isClassToken(curContentTok)
                            for ((prevTok, prevCls) in state.recentContent) {
                                if (prevTok == curContentTok) continue
                                if (curIsClassOnly && PpmiUtils.isClassToken(prevTok)) continue
                                val sc = lookupScore(curContentTok, prevTok)
                                    ?: (if (curContentCls != null) lookupScore(curContentCls, prevTok) else null)
                                    ?: (if (prevCls != null) lookupScore(curContentTok, prevCls) else null)
                                if (sc != null) delta += sc
                            }
                            if (!curIsClassOnly) {
                                if (curContentTok in leftSurfaceSet) {
                                    delta += LEFT_REPEAT_BONUS
                                }
                                if (leftTopicWeight > 0L && leftTopicWords.isNotEmpty()) {
                                    var topicSum = 0L
                                    var topicHits = 0
                                    for (tWord in leftTopicWords) {
                                        if (tWord == curContentTok ||
                                            state.recentContent.any { (rt, _) -> rt == tWord }
                                        ) {
                                            continue
                                        }
                                        val sc = lookupScore(curContentTok, tWord)
                                            ?: (if (curContentCls != null) lookupScore(curContentCls, tWord) else null)
                                        if (sc != null) {
                                            topicSum += sc
                                            topicHits++
                                            if (topicHits >= 3) break
                                        }
                                    }
                                    if (topicSum > 0L) {
                                        delta += topicSum * leftTopicWeight / 100L
                                    }
                                }
                                if (allowCasePred) {
                                    for (ck in caseKeys) {
                                        val cs = lookupScore(ck, curContentTok)
                                        if (cs != null) delta += cs * caseFrameWeight
                                    }
                                }
                            }
                        }

                        if (bigramWeight > 0L && state.prevBg != null && curBg != null &&
                            (state.prevBg.isSurface || curBg.isSurface)
                        ) {
                            val bgKey = PpmiUtils.formatBigramKey(state.prevBg.tok)
                            val bs = lookupScore(bgKey, curBg.tok)
                                ?: (if (curBg.cls != null) lookupScore(bgKey, curBg.cls) else null)
                                ?: (if (state.prevBg.cls != null) {
                                    lookupScore(PpmiUtils.formatBigramKey(state.prevBg.cls), curBg.tok)
                                } else {
                                    null
                                })
                            if (bs != null) delta += bs * bigramWeight
                        }
                        if (hasTrigrams && trigramWeight > 0L && state.prev2Bg != null && state.prevBg != null && curBg != null &&
                            (state.prev2Bg.isSurface || PpmiUtils.isClassToken(state.prev2Bg.tok)) &&
                            (curBg.isSurface || PpmiUtils.isClassToken(curBg.tok))
                        ) {
                            val tgKey = PpmiUtils.formatTrigramKey(state.prev2Bg.tok, state.prevBg.tok)
                            val ts = lookupScore(tgKey, curBg.tok)
                                ?: (if (curBg.cls != null) lookupScore(tgKey, curBg.cls) else null)
                            if (ts != null) delta += ts * trigramWeight
                        }
                    }

                    val nextRecent = if (curContentTok != null && contextWindow > 0) {
                        val list = ArrayList<Pair<String, String?>>(min(state.recentContent.size + 1, contextWindow))
                        val drop = if (state.recentContent.size >= contextWindow) 1 else 0
                        for (idx in drop until state.recentContent.size) {
                            list.add(state.recentContent[idx])
                        }
                        list.add(curContentTok to curContentCls)
                        list
                    } else {
                        state.recentContent
                    }

                    val nextChoices = state.choices.copyOf(state.choices.size + 1)
                    nextChoices[state.choices.size] = candIdx

                    nextBeam.add(
                        BeamState(
                            score = state.score + delta,
                            choices = nextChoices,
                            recentContent = nextRecent,
                            prev2Bg = state.prevBg,
                            prevBg = curBg,
                            prevRole = curRoleIdx,
                        )
                    )
                }
            }

            nextBeam.sortWith { a, b ->
                val c1 = b.score.compareTo(a.score)
                if (c1 != 0) return@sortWith c1
                val len = min(a.choices.size, b.choices.size)
                for (i in 0 until len) {
                    val c2 = a.choices[i].compareTo(b.choices[i])
                    if (c2 != 0) return@sortWith c2
                }
                a.choices.size.compareTo(b.choices.size)
            }
            beam = if (nextBeam.size > surfaceBeamWidth) {
                nextBeam.subList(0, surfaceBeamWidth).toMutableList()
            } else {
                nextBeam
            }
        }

        val best = beam.firstOrNull() ?: return
        for (segIdx in best.choices.indices) {
            val chosenIdx = best.choices[segIdx]
            val cands = segs[segIdx].candidates
            if (chosenIdx > 0 && chosenIdx < cands.size) {
                val chosen = cands.removeAt(chosenIdx)
                cands.add(0, chosen)
            }
        }
        for (segIdx in contentIndices) {
            val s = segs[segIdx]
            contextTokens[segIdx] = when (val cls = s.role.base.coocClass) {
                PpmiUtils.CoocPosClass.Exclude -> null
                is PpmiUtils.CoocPosClass.ClassToken -> cls.token
                PpmiUtils.CoocPosClass.Surface -> {
                    val k = s.candidates.firstOrNull()?.let { s.ppmiKeyFor(it.surface) }
                    if (k != null && PpmiUtils.isJapaneseSurface(k)) k else null
                }
            }
        }
        for (segIdx in contentIndices) {
            caseSlots[segIdx].clear()
            if (segs[segIdx].role.canPred) {
                val found = findPrecedingCaseSlots(segs, contextTokens, leftTail, leftTrailingCase, segIdx)
                for ((arg, particle) in found) {
                    caseSlots[segIdx].add(
                        PpmiUtils.formatCaseKey(arg, particle) to PpmiUtils.isClassToken(arg)
                    )
                }
            }
        }
    }

    private fun runTwoPassGreedy(
        segs: MutableList<ConversionSegment>,
        contentIndices: List<Int>,
        contextTokens: Array<String?>,
        caseSlots: Array<ArrayList<Pair<String, Boolean>>>,
        initBgTokens: Array<Pair<String, Boolean>?>,
        leftTail: List<String>,
        leftSurfaceSet: Set<String>,
        leftBg1: Pair<String, Boolean>?,
        leftBg2: Pair<String, Boolean>?,
        leftTrailingCase: Pair<String, String>?,
        hasBgOrTg: Boolean,
    ) {
        val n = segs.size
        for (pass in 0 until 2) {
            if (pass == 1) {
                for (segIdx in contentIndices) {
                    val s = segs[segIdx]
                    contextTokens[segIdx] = when (val cls = s.role.base.coocClass) {
                        PpmiUtils.CoocPosClass.Exclude -> null
                        is PpmiUtils.CoocPosClass.ClassToken -> cls.token
                        PpmiUtils.CoocPosClass.Surface -> {
                            val k = s.candidates.firstOrNull()?.let { s.ppmiKeyFor(it.surface) }
                            if (k != null && PpmiUtils.isJapaneseSurface(k)) k else null
                        }
                    }
                }
                for (segIdx in contentIndices) {
                    caseSlots[segIdx].clear()
                    if (segs[segIdx].role.canPred) {
                        val found = findPrecedingCaseSlots(segs, contextTokens, leftTail, leftTrailingCase, segIdx)
                        for ((arg, particle) in found) {
                            caseSlots[segIdx].add(
                                PpmiUtils.formatCaseKey(arg, particle) to PpmiUtils.isClassToken(arg)
                            )
                        }
                    }
                }
                if (hasBgOrTg) {
                    for (idx in 0 until n) {
                        val s = segs[idx]
                        initBgTokens[idx] = when (val cls = s.role.base.coocClass) {
                            PpmiUtils.CoocPosClass.Surface -> {
                                val k = s.candidates.firstOrNull()?.let { s.ppmiKeyFor(it.surface) }
                                if (k != null && PpmiUtils.isJapaneseSurface(k)) k to true else null
                            }
                            is PpmiUtils.CoocPosClass.ClassToken -> cls.token to false
                            PpmiUtils.CoocPosClass.Exclude -> {
                                if (s.role.base.isBigramParticle) s.topSurface to false else null
                            }
                        }
                    }
                }
            }

            var anyTopChanged = false
            for (posInContent in contentIndices.indices) {
                val segIdx = contentIndices[posInContent]
                val seg = segs[segIdx]
                val hasPerCandRoles = seg.candidateRoles.isNotEmpty()
                if (seg.candidates.size < 2 ||
                    (!hasPerCandRoles && seg.role.base.coocClass != PpmiUtils.CoocPosClass.Surface)
                ) {
                    continue
                }

                val start = max(0, posInContent - contextWindow)
                val end = min(posInContent + contextWindow + 1, contentIndices.size)
                val localCtx = ArrayList<String>(end - start + leftTail.size)
                if (posInContent < contextWindow && leftTail.isNotEmpty()) {
                    val takeLeft = min(contextWindow - posInContent, leftTail.size)
                    for (k in (leftTail.size - takeLeft) until leftTail.size) {
                        val tok = leftTail[k]
                        if (tok.isNotEmpty()) localCtx.add(tok)
                    }
                }
                for (ci in start until end) {
                    val otherSegIdx = contentIndices[ci]
                    if (otherSegIdx == segIdx) continue
                    val tok = contextTokens[otherSegIdx]
                    if (tok != null) localCtx.add(tok)
                }

                val segCaseSlots = caseSlots[segIdx]
                val prevBgKey: String? = if (bigramWeight > 0L) {
                    if (segIdx > 0) {
                        initBgTokens.getOrNull(segIdx - 1)?.let { PpmiUtils.formatBigramKey(it.first) }
                    } else {
                        leftBg1?.let { PpmiUtils.formatBigramKey(it.first) }
                    }
                } else {
                    null
                }
                val nextBgTok: String? = if (bigramWeight > 0L && segIdx + 1 < n) {
                    initBgTokens.getOrNull(segIdx + 1)?.first
                } else {
                    null
                }
                val prevTgKey: String? = if (hasTrigrams && trigramWeight > 0L) {
                    val (p2Opt, p1Opt) = when (segIdx) {
                        0 -> leftBg2 to leftBg1
                        1 -> leftBg1 to initBgTokens.getOrNull(0)
                        else -> initBgTokens.getOrNull(segIdx - 2) to initBgTokens.getOrNull(segIdx - 1)
                    }
                    if (p2Opt != null && p1Opt != null && (p2Opt.second || PpmiUtils.isClassToken(p2Opt.first))) {
                        PpmiUtils.formatTrigramKey(p2Opt.first, p1Opt.first)
                    } else {
                        null
                    }
                } else {
                    null
                }
                val nextTgPair: Pair<String, String>? = if (hasTrigrams && trigramWeight > 0L && segIdx + 2 < n) {
                    val n1Opt = initBgTokens.getOrNull(segIdx + 1)
                    val n2Opt = initBgTokens.getOrNull(segIdx + 2)
                    if (n1Opt != null && n2Opt != null && (n2Opt.second || PpmiUtils.isClassToken(n2Opt.first))) {
                        n1Opt.first to n2Opt.first
                    } else {
                        null
                    }
                } else {
                    null
                }

                if (localCtx.isEmpty() &&
                    segCaseSlots.isEmpty() &&
                    prevBgKey == null &&
                    nextBgTok == null &&
                    prevTgKey == null &&
                    nextTgPair == null &&
                    leftSurfaceSet.isEmpty()
                ) {
                    continue
                }

                val cap = if (hasPerCandRoles) MAX_SPAN_RERANK_CANDIDATES else MAX_RERANK_CANDIDATES
                val rawLimit = min(seg.candidates.size, cap)
                val limit = if (hasPerCandRoles && priorityGapWeight > 0L && rawLimit > 1) {
                    val topPrio = min(seg.candidates[0].priority, Candidate.MAX_DICT_PRIORITY)
                    var eff = 1
                    while (eff < rawLimit) {
                        val p = min(seg.candidates[eff].priority, Candidate.MAX_DICT_PRIORITY)
                        if (topPrio - p > MAX_SPAN_PRIORITY_GAP) break
                        eff++
                    }
                    eff
                } else {
                    rawLimit
                }

                val scored = ArrayList<Pair<Long, Int>>(limit)
                var anyNonZeroPpmi = false
                for (origIdx in 0 until limit) {
                    val cand = seg.candidates[origIdx]
                    var totalPpmi = 0L
                    val key = seg.ppmiKeyFor(cand.surface)
                    val skipRare = minRerankPriority > 0L && origIdx > 0 && cand.priority < minRerankPriority
                    val candRole = if (hasPerCandRoles) {
                        seg.candidateRoles[cand.surface]?.let { RoleFlag.fromByte(it) }
                    } else {
                        null
                    }
                    val isProperRole = candRole?.base?.isProper == true
                    val allowWindowPpmi = candRole == null || candRole.base.isSurfaceContent || isProperRole
                    val allowCaseFrame = candRole == null || candRole.canPred
                    val classKey = candRole?.let { PpmiUtils.baseRoleClassToken(it.base) }
                    val bgPrimaryKey = if (isProperRole) key else (classKey ?: key)
                    val bgFallbackKey = if (isProperRole) classKey else null

                    if (candRole != null && candRole.preferKana && !PpmiUtils.isJapaneseSurface(key)) {
                        totalPpmi += KANA_PREFER_PROTECT_BONUS
                    }

                    if (!skipRare && PpmiUtils.isJapaneseSurface(key)) {
                        if (allowWindowPpmi) {
                            if (key in leftSurfaceSet) {
                                totalPpmi += LEFT_REPEAT_BONUS
                            }
                            for (ctx in localCtx) {
                                if (key == ctx) continue
                                val sc = lookupScore(key, ctx)
                                    ?: (if (bgFallbackKey != null) lookupScore(bgFallbackKey, ctx) else null)
                                if (sc != null) totalPpmi += sc
                            }
                        }
                        if (allowCaseFrame) {
                            for ((caseKey, _) in segCaseSlots) {
                                val cs = lookupScore(caseKey, key)
                                if (cs != null) totalPpmi += cs * caseFrameWeight
                            }
                        }
                        if (prevBgKey != null) {
                            val bs = lookupScore(prevBgKey, bgPrimaryKey)
                                ?: (if (bgFallbackKey != null) lookupScore(prevBgKey, bgFallbackKey) else null)
                            if (bs != null) totalPpmi += bs * bigramWeight
                        }
                        if (nextBgTok != null) {
                            val curBg = PpmiUtils.formatBigramKey(bgPrimaryKey)
                            val bs = lookupScore(curBg, nextBgTok)
                                ?: (if (bgFallbackKey != null) {
                                    lookupScore(PpmiUtils.formatBigramKey(bgFallbackKey), nextBgTok)
                                } else {
                                    null
                                })
                            if (bs != null) totalPpmi += bs * bigramWeight
                        }
                        if (prevTgKey != null) {
                            val ts = lookupScore(prevTgKey, bgPrimaryKey)
                                ?: (if (bgFallbackKey != null) lookupScore(prevTgKey, bgFallbackKey) else null)
                            if (ts != null) totalPpmi += ts * trigramWeight
                        }
                        if (nextTgPair != null) {
                            val (n1, n2) = nextTgPair
                            val curTg = PpmiUtils.formatTrigramKey(bgPrimaryKey, n1)
                            val ts = lookupScore(curTg, n2)
                                ?: (if (bgFallbackKey != null) {
                                    lookupScore(PpmiUtils.formatTrigramKey(bgFallbackKey, n1), n2)
                                } else {
                                    null
                                })
                            if (ts != null) totalPpmi += ts * trigramWeight
                        }
                    }

                    if (totalPpmi > 0L) anyNonZeroPpmi = true
                    val combined = if (priorityGapWeight > 0L) {
                        val prio = min(cand.priority, Candidate.MAX_DICT_PRIORITY)
                        totalPpmi + prio * priorityGapWeight
                    } else {
                        totalPpmi - origIdx.toLong() * rankPenalty
                    }
                    scored.add(combined to origIdx)
                }

                if (!anyNonZeroPpmi) continue

                scored.sortWith(compareByDescending<Pair<Long, Int>> { it.first }.thenBy { it.second })
                if (scored.firstOrNull()?.second != 0) {
                    anyTopChanged = true
                }
                val reordered = ArrayList<Candidate>(seg.candidates.size)
                for ((_, idx) in scored) {
                    reordered.add(seg.candidates[idx])
                }
                for (i in limit until seg.candidates.size) {
                    reordered.add(seg.candidates[i])
                }
                seg.candidates.clear()
                seg.candidates.addAll(reordered)
            }
            if (!anyTopChanged) break
        }
    }
}
