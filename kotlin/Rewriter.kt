package ime.engine

import kotlin.math.abs

/**
 * デコード後の N-best 候補列に対する後段変換（Rewriter パイプライン）。
 * Rust `src/rewriter.rs` と完全一致。
 */
object Rewriter {

    fun applyRewriters(
        input: String,
        results: MutableList<ConversionResult>,
        nBest: Int,
        rules: DecoderStyleRules = DecoderStyleRules(),
    ): MutableList<ConversionResult> {
        if (results.isEmpty() || nBest <= 0) return results

        // 1. Top-1 同音バリエーション 1:1 インターリーブ
        val out = applyTop1VariantInterleave(results, nBest, rules.top1VariantInterleave)

        // 2. NumberRewriter（カンマ区切り・日付/時刻短縮表記）
        if (rules.numberRewriter.enabled) {
            applyNumberRewriter(out, nBest, rules.numberRewriter.maxExtraCandidates)
        }

        // 3. SymbolRewriter（完全一致読みに対する記号候補）
        if (rules.symbolRewriter.enabled && rules.symbolRewriter.entries.isNotEmpty()) {
            applySymbolRewriter(input, out, nBest, rules.symbolRewriter.entries)
        }

        // 4. TransliterationRewriter（カタカナ・ひらがなフォールバック＋文中「・」人名救済）
        if (rules.transliterationRewriter.enabled) {
            applyNakaguroKatakanaRescue(out, nBest)
            applyTransliterationRewriter(input, out, nBest, rules.transliterationRewriter.maxInputChars)
        }

        if (out.size > nBest) {
            out.subList(nBest, out.size).clear()
        }
        return out
    }

    fun applyTop1VariantInterleave(
        results: MutableList<ConversionResult>,
        nBest: Int,
        cfg: Top1VariantInterleaveConfig,
    ): MutableList<ConversionResult> {
        val maxTop1Variants = cfg.maxVariants
        if (maxTop1Variants <= 0 || nBest < 2 || results.isEmpty()) return results

        val top = results[0].deepCopy()
        val segGaps = ArrayList<Pair<Long, Int>>()
        for (idx in top.segments.indices) {
            val seg = top.segments[idx]
            if (seg.candidates.size >= 2) {
                val gap = abs(seg.candidates[0].priority - seg.candidates[1].priority)
                segGaps.add(gap to idx)
            }
        }
        segGaps.sortWith(compareBy<Pair<Long, Int>> { it.first }.thenBy { it.second })

        data class SwapPlan(val gap: Long, val swaps: List<Pair<Int, Int>>)

        val plans = ArrayList<SwapPlan>()
        val topKSegs = minOf(segGaps.size, maxTop1Variants + 4)
        for (k in 0 until topKSegs) {
            val (gap, segIdx) = segGaps[k]
            plans.add(SwapPlan(gap, listOf(segIdx to 1)))
            if (cfg.includeThirdCandidate) {
                val maxCandIdx = minOf(top.segments[segIdx].candidates.size, 4)
                for (candIdx in 2 until maxCandIdx) {
                    val gapK = abs(
                        top.segments[segIdx].candidates[0].priority -
                            top.segments[segIdx].candidates[candIdx].priority
                    )
                    plans.add(SwapPlan(gapK, listOf(segIdx to candIdx)))
                }
            }
        }
        if (cfg.includePairSwaps) {
            val pairK = minOf(segGaps.size, 6)
            for (a in 0 until pairK) {
                for (b in (a + 1) until pairK) {
                    val (ga, ia) = segGaps[a]
                    val (gb, ib) = segGaps[b]
                    plans.add(SwapPlan(ga + gb, listOf(ia to 1, ib to 1)))
                    if (cfg.includeThirdCandidate) {
                        if (top.segments[ia].candidates.size >= 3) {
                            val ga2 = abs(
                                top.segments[ia].candidates[0].priority -
                                    top.segments[ia].candidates[2].priority
                            )
                            plans.add(SwapPlan(ga2 + gb, listOf(ia to 2, ib to 1)))
                        }
                        if (top.segments[ib].candidates.size >= 3) {
                            val gb2 = abs(
                                top.segments[ib].candidates[0].priority -
                                    top.segments[ib].candidates[2].priority
                            )
                            plans.add(SwapPlan(ga + gb2, listOf(ia to 1, ib to 2)))
                        }
                    }
                }
            }
        }
        plans.sortWith { a, b ->
            val c1 = a.gap.compareTo(b.gap)
            if (c1 != 0) return@sortWith c1
            val minLen = minOf(a.swaps.size, b.swaps.size)
            for (i in 0 until minLen) {
                val cs = a.swaps[i].first.compareTo(b.swaps[i].first)
                if (cs != 0) return@sortWith cs
                val cc = a.swaps[i].second.compareTo(b.swaps[i].second)
                if (cc != 0) return@sortWith cc
            }
            a.swaps.size.compareTo(b.swaps.size)
        }

        val existing = HashSet<String>(results.size * 2)
        for (r in results) existing.add(r.topConversion())

        val variants = ArrayList<ConversionResult>(maxTop1Variants)
        val top1Limit = if (results.size >= 2) {
            maxOf(0, maxTop1Variants - 2)
        } else {
            maxTop1Variants
        }
        for (plan in plans) {
            if (variants.size >= top1Limit) break
            val v = top.deepCopy()
            for ((segIdx, candIdx) in plan.swaps) {
                val chosen = v.segments[segIdx].candidates.removeAt(candIdx)
                v.segments[segIdx].candidates.add(0, chosen)
            }
            val surf = v.topConversion()
            if (existing.add(surf)) {
                variants.add(v)
                if (variants.size >= top1Limit) break
            }
        }

        // Top-2 別分割パスの単一 2 位差し替えも追加（分割誤り＋表記ゆれの同時救済）
        if (variants.size < maxTop1Variants && results.size >= 2) {
            val second = results[1].deepCopy()
            val secondGaps = ArrayList<Pair<Long, Int>>()
            for (idx in second.segments.indices) {
                val seg = second.segments[idx]
                if (seg.candidates.size >= 2) {
                    val gap = abs(seg.candidates[0].priority - seg.candidates[1].priority)
                    secondGaps.add(gap to idx)
                }
            }
            secondGaps.sortWith(compareBy<Pair<Long, Int>> { it.first }.thenBy { it.second })
            var addedFromSecond = 0
            for ((_, segIdx) in secondGaps) {
                val v = second.deepCopy()
                val chosen = v.segments[segIdx].candidates.removeAt(1)
                v.segments[segIdx].candidates.add(0, chosen)
                val surf = v.topConversion()
                if (existing.add(surf)) {
                    variants.add(v)
                    addedFromSecond++
                    if (variants.size >= maxTop1Variants || addedFromSecond >= 2) break
                }
            }
        }

        if (variants.isEmpty()) return results

        val merged = ArrayList<ConversionResult>(nBest)
        merged.add(results[0])
        var origIdx = 1
        var varIdx = 0
        while (merged.size < nBest) {
            var progressed = false
            if (varIdx < variants.size) {
                merged.add(variants[varIdx++])
                progressed = true
                if (merged.size >= nBest) break
            }
            if (origIdx < results.size) {
                merged.add(results[origIdx++])
                progressed = true
            }
            if (!progressed) break
        }

        // 空き枠があれば Top-2 分割パスの priority 差最小 1 箇所差し替えを追加（Oracle@10 救済）
        if (merged.size < nBest && results.size >= 2) {
            val top2 = results[1]
            val top2Gaps = ArrayList<Pair<Long, Int>>()
            for (idx in top2.segments.indices) {
                val seg = top2.segments[idx]
                if (seg.candidates.size >= 2) {
                    val gap = abs(seg.candidates[0].priority - seg.candidates[1].priority)
                    top2Gaps.add(gap to idx)
                }
            }
            top2Gaps.sortWith(compareBy<Pair<Long, Int>> { it.first }.thenBy { it.second })
            val addedLimit = minOf(2, top2Gaps.size)
            var added = 0
            for (k in 0 until addedLimit) {
                if (merged.size >= nBest) break
                val segIdx = top2Gaps[k].second
                val v = top2.deepCopy()
                val chosen = v.segments[segIdx].candidates.removeAt(1)
                v.segments[segIdx].candidates.add(0, chosen)
                val surf = v.topConversion()
                if (existing.add(surf)) {
                    merged.add(v)
                    added++
                }
            }
        }
        return merged
    }

    private fun formatWithCommas(digits: String): String? {
        if (digits.length < 4) return null
        for (c in digits) {
            if (c !in '0'..'9') return null
        }
        val sb = StringBuilder(digits.length + digits.length / 3)
        val rem = digits.length % 3
        for (i in digits.indices) {
            if (i > 0 && i >= rem && (i - rem) % 3 == 0) {
                sb.append(',')
            }
            sb.append(digits[i])
        }
        return sb.toString()
    }

    private fun makeSyntheticResult(
        reading: String,
        surface: String,
        role: BaseRole,
        baseCost: Long,
    ): ConversionResult = ConversionResult(
        segments = mutableListOf(
            ConversionSegment(
                reading = reading,
                role = RoleFlag.of(role),
                candidates = mutableListOf(Candidate(surface, Candidate.MAX_DICT_PRIORITY)),
            )
        ),
        eosConnCost = 0,
        totalCost = baseCost,
    )

    fun applyNumberRewriter(
        results: MutableList<ConversionResult>,
        nBest: Int,
        maxExtra: Int,
    ) {
        if (results.isEmpty() || maxExtra <= 0 || nBest < 2) return
        val top = results[0].deepCopy()
        val existing = HashSet<String>(results.size * 2)
        for (r in results) existing.add(r.topConversion())
        val extras = ArrayList<ConversionResult>()

        // 1) 4 桁以上数字のカンマ区切り版
        val commaVariant = top.deepCopy()
        var anyComma = false
        for (seg in commaVariant.segments) {
            val first = seg.candidates.firstOrNull()
            if (first != null) {
                val formatted = formatWithCommas(first.surface)
                if (formatted != null) {
                    seg.candidates.add(0, Candidate(formatted, first.priority))
                    anyComma = true
                }
            }
        }
        if (anyComma && existing.add(commaVariant.topConversion())) {
            extras.add(commaVariant)
        }

        // 2) M月D日 -> M/D、H時M分 -> H:MM
        val topText = top.topConversion()
        if (extras.size < maxExtra) {
            val shortDt = rewriteDateTimeShorthand(topText)
            if (shortDt != null && existing.add(shortDt)) {
                val fullReading = buildString {
                    for (s in top.segments) append(s.reading)
                }
                extras.add(makeSyntheticResult(fullReading, shortDt, BaseRole.Numeral, top.totalCost + 1L))
            }
        }

        var pos = 1
        val limit = minOf(extras.size, maxExtra)
        for (i in 0 until limit) {
            if (pos >= nBest) break
            if (pos <= results.size) {
                results.add(pos, extras[i])
            } else {
                results.add(extras[i])
            }
            pos++
        }
        if (results.size > nBest) {
            results.subList(nBest, results.size).clear()
        }
    }

    private fun rewriteDateTimeShorthand(text: String): String? {
        val n = text.length
        val out = StringBuilder(n)
        var i = 0
        var changed = false

        while (i < n) {
            if (text[i] in '0'..'9') {
                var j = i
                while (j < n && text[j] in '0'..'9') j++
                if (j < n && (text[j] == '月' || text[j] == '時') && j + 1 < n && text[j + 1] in '0'..'9') {
                    val sepChar = text[j]
                    val expectedEnd = if (sepChar == '月') '日' else '分'
                    var k = j + 1
                    while (k < n && text[k] in '0'..'9') k++
                    if (k < n && text[k] == expectedEnd) {
                        val num1 = text.substring(i, j)
                        val num2 = text.substring(j + 1, k)
                        if (sepChar == '月') {
                            out.append(num1).append('/').append(num2)
                        } else {
                            out.append(num1).append(':')
                            if (num2.length == 1) out.append('0')
                            out.append(num2)
                        }
                        changed = true
                        i = k + 1
                        continue
                    }
                }
            }
            out.append(text[i])
            i++
        }
        return if (changed) out.toString() else null
    }

    fun hiraganaToKatakana(s: String): String {
        val sb = StringBuilder(s.length)
        var idx = 0
        while (idx < s.length) {
            val cp = s.codePointAt(idx)
            idx += Character.charCount(cp)
            if (cp in 0x3041..0x3096) {
                sb.appendCodePoint(cp + 0x60)
            } else {
                sb.appendCodePoint(cp)
            }
        }
        return sb.toString()
    }

    fun applyNakaguroKatakanaRescue(results: MutableList<ConversionResult>, nBest: Int) {
        if (results.isEmpty() || nBest < 2) return
        val top = results[0].deepCopy()
        val segs = top.segments

        fun isKanaReading(s: String): Boolean =
            s.isNotEmpty() && s.all { (it in '\u3041'..'\u3096') || it == 'ー' }

        fun isKatakanaSurface(s: String): Boolean =
            s.isNotEmpty() && s.all { (it in '\u30A1'..'\u30FA') || it == 'ー' }

        fun isBoundaryPunct(s: String): Boolean = s in BOUNDARY_PUNCTS

        fun isHardParticle(seg: ConversionSegment): Boolean =
            seg.role.base.isParticle && seg.reading in HARD_PARTICLES

        val dotIndices = ArrayList<Int>()
        for (i in segs.indices) {
            if (segs[i].topSurface == "・") dotIndices.add(i)
        }
        if (dotIndices.isEmpty()) return

        val existing = HashSet<String>(results.size * 2)
        for (r in results) existing.add(r.topConversion())
        val extras = ArrayList<ConversionResult>()

        for (dotIdx in dotIndices) {
            if (dotIdx == 0 || dotIdx + 1 >= segs.size) continue

            var l = dotIdx
            var lChars = 0
            while (l > 0) {
                val seg = segs[l - 1]
                val surf = seg.topSurface
                if (isBoundaryPunct(surf) || !isKanaReading(seg.reading)) break
                if (l < dotIdx && isHardParticle(seg)) break
                val segLen = seg.reading.codePointCount(0, seg.reading.length)
                if (l < dotIdx && lChars + segLen > 10) break
                if (l < dotIdx &&
                    seg.role.base.isCommonNoun &&
                    !isKatakanaSurface(surf) &&
                    segLen >= 2
                ) {
                    break
                }
                l--
                lChars += segLen
                if (isKatakanaSurface(surf) && segLen >= 4) break
            }

            var r = dotIdx + 1
            var rChars = 0
            while (r < segs.size) {
                val seg = segs[r]
                val surf = seg.topSurface
                if (isBoundaryPunct(surf) || !isKanaReading(seg.reading)) break
                if (r > dotIdx + 1 && isHardParticle(seg)) break
                val segLen = seg.reading.codePointCount(0, seg.reading.length)
                if (r > dotIdx + 1 && rChars + segLen > 10) break
                if (r > dotIdx + 1 &&
                    seg.role.base.isCommonNoun &&
                    !isKatakanaSurface(surf) &&
                    segLen >= 3
                ) {
                    break
                }
                r++
                rChars += segLen
                if (isKatakanaSurface(surf) && segLen >= 4) break
            }

            val leftSegs = segs.subList(l, dotIdx)
            val rightSegs = segs.subList(dotIdx + 1, r)
            if (leftSegs.isEmpty() || rightSegs.isEmpty()) continue

            val leftClean = leftSegs.size == 1 && isKatakanaSurface(leftSegs[0].topSurface)
            val rightClean = rightSegs.size == 1 && isKatakanaSurface(rightSegs[0].topSurface)
            if (leftClean && rightClean) continue

            val leftReading = buildString { for (s in leftSegs) append(s.reading) }
            val rightReading = buildString { for (s in rightSegs) append(s.reading) }
            val leftKata = hiraganaToKatakana(leftReading)
            val rightKata = hiraganaToKatakana(rightReading)

            fun buildRescued(rKata: String, trailingParticle: Char?): ConversionResult {
                val newSegs = ArrayList<ConversionSegment>(segs.size)
                for (i in 0 until l) newSegs.add(segs[i].deepCopy())
                newSegs.add(
                    ConversionSegment(
                        reading = "$leftReading・$rightReading",
                        role = RoleFlag.of(BaseRole.Person),
                        candidates = mutableListOf(
                            Candidate("$leftKata・$rKata", Candidate.MAX_DICT_PRIORITY)
                        ),
                    )
                )
                if (trailingParticle != null) {
                    val ps = trailingParticle.toString()
                    newSegs.add(
                        ConversionSegment(
                            reading = ps,
                            role = RoleFlag.of(BaseRole.CaseParticle),
                            candidates = mutableListOf(Candidate(ps, Candidate.MAX_DICT_PRIORITY)),
                        )
                    )
                }
                for (i in r until segs.size) newSegs.add(segs[i].deepCopy())
                return ConversionResult(
                    segments = newSegs,
                    eosConnCost = top.eosConnCost,
                    totalCost = top.totalCost + 1L,
                )
            }

            if (rightReading.length >= 3) {
                val lastCh = rightReading[rightReading.length - 1]
                if (lastCh in TRAILING_PARTICLES) {
                    val stemReading = rightReading.substring(0, rightReading.length - 1)
                    val cand = buildRescued(hiraganaToKatakana(stemReading), lastCh)
                    if (existing.add(cand.topConversion())) {
                        extras.add(cand)
                    }
                }
            }

            val candFull = buildRescued(rightKata, null)
            if (existing.add(candFull.topConversion())) {
                extras.add(candFull)
            }
        }

        if (extras.isEmpty()) return
        var pos = minOf(results.size, 1)
        val limit = minOf(extras.size, 2)
        for (i in 0 until limit) {
            if (pos >= nBest) break
            results.add(pos, extras[i])
            pos++
        }
        if (results.size > nBest) {
            results.subList(nBest, results.size).clear()
        }
    }

    fun applyTransliterationRewriter(
        input: String,
        results: MutableList<ConversionResult>,
        nBest: Int,
        maxInputChars: Int,
    ) {
        if (results.isEmpty() || nBest < 2) return
        val charLen = input.codePointCount(0, input.length)
        if (charLen == 0 || charLen > maxInputChars) return
        val hasHiragana = input.any { it in '\u3041'..'\u3096' }
        if (!hasHiragana) return

        val baseCost = results[0].totalCost + 1L
        val existing = HashSet<String>(results.size * 2)
        for (r in results) existing.add(r.topConversion())
        val extras = ArrayList<ConversionResult>(2)

        val kata = hiraganaToKatakana(input)
        if (existing.add(kata)) {
            extras.add(makeSyntheticResult(input, kata, BaseRole.Noun, baseCost))
        }
        if (existing.add(input)) {
            extras.add(makeSyntheticResult(input, input, BaseRole.Noun, baseCost + 1L))
        }
        if (extras.isEmpty()) return

        val hasProlonged = input.indexOf('ー') >= 0
        val isFragmented = results[0].segments.size >= 2
        if (hasProlonged && isFragmented && charLen <= 12) {
            val insertPos = minOf(results.size, 2)
            val kataRes = extras.removeAt(0)
            results.add(insertPos, kataRes)
            if (results.size > nBest) {
                results.subList(nBest, results.size).clear()
            }
        }

        for (ex in extras.take(2)) {
            if (results.size < nBest) {
                results.add(ex)
            } else {
                break
            }
        }
    }

    fun applySymbolRewriter(
        input: String,
        results: MutableList<ConversionResult>,
        nBest: Int,
        entries: Map<String, List<String>>,
    ) {
        val symbols = entries[input] ?: return
        if (results.isEmpty() || nBest < 2) return
        val baseCost = results[0].totalCost + 1L
        val existing = HashSet<String>(results.size * 2)
        for (r in results) existing.add(r.topConversion())
        val extras = ArrayList<ConversionResult>()
        for (sym in symbols) {
            if (existing.add(sym)) {
                extras.add(makeSyntheticResult(input, sym, BaseRole.Symbol, baseCost))
            }
        }
        if (extras.isEmpty()) return

        var pos = 1
        for (ex in extras) {
            if (pos >= nBest) break
            if (pos <= results.size) {
                results.add(pos, ex)
            } else {
                results.add(ex)
            }
            pos++
        }
        if (results.size > nBest) {
            results.subList(nBest, results.size).clear()
        }
    }

    private val BOUNDARY_PUNCTS = setOf(
        "、", "。", "，", "．", "！", "？", "「", "」", "『", "』", "（", "）",
    )

    private val HARD_PARTICLES = setOf(
        "の", "を", "が", "に", "で", "へ", "と", "から", "まで", "より",
    )

    private val TRAILING_PARTICLES = setOf('が', 'は', 'を', 'に', 'の', 'と', 'も', 'で')
}
