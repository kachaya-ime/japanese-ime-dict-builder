package ime.segmenter

import java.io.BufferedInputStream
import java.io.DataInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.tanh

/**
 * Pure Kotlin Character-level BiLSTM BMES span segmenter for Android IME Stage (1).
 *
 * HMM / Viterbi 連接コストを一切使わず、Char-BiLSTM の BMES 対数確率と辞書存在チェックのみで
 * ひらがな列を上位 N-best スパン列へ分割する（スパン展開＋PPMIリランキング方式 Stage 1）。
 *
 * Reads the exact same `BSEG` v1 INT8 per-row quantized binary (~100-200 KB) exported by
 * `scripts/train_bilstm_seg.py` and verified by Rust `src/bilstm_seg.rs`.
 *
 * Zero external / native (JNI) dependencies.
 */
class BilstmSegmenter private constructor(
    val vocabSize: Int,
    val embedDim: Int,
    val hiddenDim: Int,
    val numLayers: Int,
    val numRoles: Int,
    private val charToId: HashMap<Int, Int>,
    private val embedding: QuantMatrix,
    private val layers: Array<BiLstmLayer>,
    private val headW: QuantMatrix,
    private val headB: FloatArray,
    private val roleHeadW: QuantMatrix?,
    private val roleHeadB: FloatArray?,
) {
    companion object {
        private const val BSEG_VERSION = 1
        private const val BSEG_VERSION_V2 = 2
        private const val QUANT_INT8_PER_ROW = 1
        const val NUM_LABELS = 4 // 0=B, 1=M, 2=E, 3=S
        const val MAX_ROLES = 64 // 6-bit BaseRole limit

        fun load(input: InputStream): BilstmSegmenter {
            val dis = DataInputStream(BufferedInputStream(input, 32768))
            val magic = ByteArray(4)
            dis.readFully(magic)
            require(
                magic[0] == 'B'.code.toByte() &&
                    magic[1] == 'S'.code.toByte() &&
                    magic[2] == 'E'.code.toByte() &&
                    magic[3] == 'G'.code.toByte()
            ) { "Invalid BSEG magic header" }

            val version = readIntLE(dis)
            require(version == BSEG_VERSION || version == BSEG_VERSION_V2) {
                "Unsupported BSEG version: $version"
            }
            val vocabSize = readIntLE(dis)
            val embedDim = readIntLE(dis)
            val hiddenDim = readIntLE(dis)
            val numLayers = readIntLE(dis)
            val numLabels = readIntLE(dis)
            val quantType = readIntLE(dis)
            val numRoles = if (version >= BSEG_VERSION_V2) readIntLE(dis) else 0

            require(quantType == QUANT_INT8_PER_ROW) { "Unsupported quant_type: $quantType" }
            require(numLabels == NUM_LABELS) { "Unsupported num_labels: $numLabels" }
            require(numRoles in 0..MAX_ROLES) { "Unsupported num_roles: $numRoles" }
            require(vocabSize > 0 && embedDim > 0 && hiddenDim > 0 && numLayers > 0) {
                "Invalid model dimensions"
            }

            val charToId = HashMap<Int, Int>(vocabSize * 2)
            for (id in 0 until vocabSize) {
                val cp = readIntLE(dis)
                if (id > 0 && cp > 0) {
                    charToId[cp] = id
                }
            }

            val embedding = QuantMatrix.readFrom(dis, vocabSize, embedDim)
            val layers = Array(numLayers) { l ->
                val inDim = if (l == 0) embedDim else 2 * hiddenDim
                val fwd = UniLstmWeights(
                    wIh = QuantMatrix.readFrom(dis, 4 * hiddenDim, inDim),
                    wHh = QuantMatrix.readFrom(dis, 4 * hiddenDim, hiddenDim),
                    bias = readFloatArrayLE(dis, 4 * hiddenDim),
                )
                val bwd = UniLstmWeights(
                    wIh = QuantMatrix.readFrom(dis, 4 * hiddenDim, inDim),
                    wHh = QuantMatrix.readFrom(dis, 4 * hiddenDim, hiddenDim),
                    bias = readFloatArrayLE(dis, 4 * hiddenDim),
                )
                BiLstmLayer(fwd, bwd)
            }

            val headW = QuantMatrix.readFrom(dis, NUM_LABELS, 2 * hiddenDim)
            val headB = readFloatArrayLE(dis, NUM_LABELS)
            val roleHeadW = if (numRoles > 0) {
                QuantMatrix.readFrom(dis, numRoles, 2 * hiddenDim)
            } else {
                null
            }
            val roleHeadB = if (numRoles > 0) {
                readFloatArrayLE(dis, numRoles)
            } else {
                null
            }

            return BilstmSegmenter(
                vocabSize = vocabSize,
                embedDim = embedDim,
                hiddenDim = hiddenDim,
                numLayers = numLayers,
                numRoles = numRoles,
                charToId = charToId,
                embedding = embedding,
                layers = layers,
                headW = headW,
                headB = headB,
                roleHeadW = roleHeadW,
                roleHeadB = roleHeadB,
            )
        }

        /**
         * Returns BMES log-probability (`<= 0.0`) for span `[start, end)`.
         */
        fun spanLogProb(logProbs: FloatArray, start: Int, end: Int): Double {
            val n = logProbs.size / NUM_LABELS
            if (start < 0 || start >= end || end > n) return Double.NEGATIVE_INFINITY
            val len = end - start
            return when (len) {
                1 -> logProbs[start * 4 + 3].toDouble() // S
                2 -> (logProbs[start * 4 + 0] + logProbs[(start + 1) * 4 + 2]).toDouble() // B + E
                else -> {
                    var sum = (logProbs[start * 4 + 0] + logProbs[(end - 1) * 4 + 2]).toDouble()
                    for (k in (start + 1) until (end - 1)) {
                        sum += logProbs[k * 4 + 1].toDouble() // M
                    }
                    sum
                }
            }
        }

        fun spanCost(logProbs: FloatArray, start: Int, end: Int, weight: Double = 1000.0): Int {
            if (weight <= 0.0) return 0
            val lp = spanLogProb(logProbs, start, end)
            if (lp.isInfinite()) return 0
            return max(0, (-weight * lp).roundToInt())
        }

        fun spanRoleLogProbs(
            roleLogProbs: FloatArray,
            numRoles: Int,
            start: Int,
            end: Int,
        ): FloatArray {
            val avg = FloatArray(numRoles)
            if (numRoles <= 0) return avg
            val n = roleLogProbs.size / numRoles
            if (start < 0 || start >= end || end > n) return avg
            val inv = 1.0f / (end - start).toFloat()
            for (t in start until end) {
                val base = t * numRoles
                for (k in 0 until numRoles) {
                    avg[k] += roleLogProbs[base + k]
                }
            }
            for (k in 0 until numRoles) {
                avg[k] *= inv
            }
            return avg
        }

        /**
         * 事前に計算済みの `logProbs`（BMES）を使って上位 `nBest` 件のスパン分割を返す。
         * `scoreCharsWithRoles()` の 1 パス出力を再利用するために使用する。
         */
        fun decodeSpansFromLogProbs(
            input: String,
            logProbs: FloatArray,
            maxSpanChars: Int = 16,
            nBest: Int = 10,
            bilstmWeight: Double = 1.0,
            unigramWeight: Double = 0.65,
            spanPenalty: Double = -1.2,
            readingUnigramLp: (String) -> Double?,
        ): List<SpanPath> {
            if (nBest <= 0 || input.isEmpty()) return emptyList()
            val n = input.codePointCount(0, input.length)
            if (n == 0 || logProbs.size != n * NUM_LABELS) return emptyList()

            val offsets = IntArray(n + 1)
            var utf16 = 0
            for (i in 0 until n) {
                offsets[i] = utf16
                utf16 += Character.charCount(input.codePointAt(utf16))
            }
            offsets[n] = input.length

            val maxLen = max(1, maxSpanChars)
            val unkFallbackPenalty = -18.0

            val dp = Array(n + 1) { ArrayList<SpanPath>() }
            dp[0].add(SpanPath(emptyList(), 0.0))

            for (start in 0 until n) {
                if (dp[start].isEmpty()) continue
                val maxEnd = kotlin.math.min(n, start + maxLen)
                var matchedAny = false

                for (end in (start + 1)..maxEnd) {
                    val slice = input.substring(offsets[start], offsets[end])
                    val uniLp = readingUnigramLp(slice) ?: continue
                    matchedAny = true
                    val spScore = bilstmWeight * spanLogProb(logProbs, start, end) +
                        unigramWeight * uniLp +
                        spanPenalty
                    for (prev in dp[start]) {
                        val nextSpans = ArrayList<Pair<Int, Int>>(prev.spans.size + 1)
                        nextSpans.addAll(prev.spans)
                        nextSpans.add(start to end)
                        dp[end].add(SpanPath(nextSpans, prev.logProb + spScore))
                    }
                }

                if (!matchedAny) {
                    val end = start + 1
                    val spScore = bilstmWeight * spanLogProb(logProbs, start, end) +
                        unkFallbackPenalty +
                        spanPenalty
                    for (prev in dp[start]) {
                        val nextSpans = ArrayList<Pair<Int, Int>>(prev.spans.size + 1)
                        nextSpans.addAll(prev.spans)
                        nextSpans.add(start to end)
                        dp[end].add(SpanPath(nextSpans, prev.logProb + spScore))
                    }
                }

                val nextPos = start + 1
                if (dp[nextPos].size > nBest) {
                    dp[nextPos].sortByDescending { it.logProb }
                    dp[nextPos].subList(nBest, dp[nextPos].size).clear()
                }
            }

            dp[n].sortByDescending { it.logProb }
            return if (dp[n].size > nBest) dp[n].subList(0, nBest).toList() else dp[n].toList()
        }

        private fun readIntLE(dis: DataInputStream): Int {
            val b0 = dis.readUnsignedByte()
            val b1 = dis.readUnsignedByte()
            val b2 = dis.readUnsignedByte()
            val b3 = dis.readUnsignedByte()
            return b0 or (b1 shl 8) or (b2 shl 16) or (b3 shl 24)
        }

        private fun readFloatArrayLE(dis: DataInputStream, count: Int): FloatArray {
            val bytes = ByteArray(count * 4)
            dis.readFully(bytes)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val out = FloatArray(count)
            bb.asFloatBuffer().get(out)
            return out
        }

        private const val ACT_RANGE = 10.0f
        private const val ACT_STEPS = 4096
        private const val ACT_SCALE = ACT_STEPS / (2.0f * ACT_RANGE)

        // Precomputed linear-interpolation LUTs for sigmoid & tanh (max error < 1e-6, 16 KB each)
        private val SIGMOID_LUT = FloatArray(ACT_STEPS + 2) { i ->
            val x = -ACT_RANGE + (i.coerceAtMost(ACT_STEPS).toDouble() / ACT_STEPS) * (2.0 * ACT_RANGE)
            (1.0 / (1.0 + exp(-x))).toFloat()
        }
        private val TANH_LUT = FloatArray(ACT_STEPS + 2) { i ->
            val x = -ACT_RANGE + (i.coerceAtMost(ACT_STEPS).toDouble() / ACT_STEPS) * (2.0 * ACT_RANGE)
            tanh(x).toFloat()
        }

        private fun fastSigmoid(x: Float): Float {
            if (x <= -ACT_RANGE) return 0f
            if (x >= ACT_RANGE) return 1f
            val pos = (x + ACT_RANGE) * ACT_SCALE
            val idx = pos.toInt()
            val frac = pos - idx
            val v0 = SIGMOID_LUT[idx]
            return v0 + (SIGMOID_LUT[idx + 1] - v0) * frac
        }

        private fun fastTanh(x: Float): Float {
            if (x <= -ACT_RANGE) return -1f
            if (x >= ACT_RANGE) return 1f
            val pos = (x + ACT_RANGE) * ACT_SCALE
            val idx = pos.toInt()
            val frac = pos - idx
            val v0 = TANH_LUT[idx]
            return v0 + (TANH_LUT[idx + 1] - v0) * frac
        }
    }

    data class SpanPath(
        val spans: List<Pair<Int, Int>>,
        val logProb: Double,
    )

    /**
     * HMM / 連接コストを一切使わず、Char-BiLSTM の BMES 対数確率と辞書存在チェックのみで
     * 上位 `nBest` 件のスパン分割を返す。
     */
    fun decodeSpansNbest(
        input: String,
        maxSpanChars: Int = 16,
        nBest: Int = 10,
        hasReading: (String) -> Boolean,
    ): List<SpanPath> = decodeSpansNbestScored(
        input = input,
        maxSpanChars = maxSpanChars,
        nBest = nBest,
        bilstmWeight = 1.0,
        unigramWeight = 0.0,
        spanPenalty = 0.0,
        readingUnigramLp = { sub -> if (hasReading(sub)) 0.0 else null },
    )

    /**
     * HMM / 連接コストを一切使わず、Char-BiLSTM の BMES 対数確率 + 読みユニグラム対数確率
     * + スパン数ペナルティのみで上位 `nBest` 件のスパン分割を返す。
     */
    fun decodeSpansNbestScored(
        input: String,
        maxSpanChars: Int = 16,
        nBest: Int = 10,
        bilstmWeight: Double = 1.0,
        unigramWeight: Double = 0.65,
        spanPenalty: Double = -1.2,
        readingUnigramLp: (String) -> Double?,
    ): List<SpanPath> {
        val logProbs = scoreChars(input)
        return decodeSpansFromLogProbs(
            input = input,
            logProbs = logProbs,
            maxSpanChars = maxSpanChars,
            nBest = nBest,
            bilstmWeight = bilstmWeight,
            unigramWeight = unigramWeight,
            spanPenalty = spanPenalty,
            readingUnigramLp = readingUnigramLp,
        )
    }

    val hasRoleHead: Boolean
        get() = roleHeadW != null

    data class CharScores(
        val bmesLogProbs: FloatArray,
        val roleLogProbs: FloatArray?,
    )

    /**
     * Computes per-character `[logP(B), logP(M), logP(E), logP(S)]` flattened into a `FloatArray`
     * of length `codePointCount * 4`.
     */
    fun scoreChars(input: String): FloatArray = scoreCharsWithRoles(input).bmesLogProbs

    /**
     * Single-pass BiLSTM scoring returning both BMES (4 classes) and optional BaseRole (13 classes)
     * log-probabilities.
     */
    fun scoreCharsWithRoles(input: String): CharScores {
        val n = input.codePointCount(0, input.length)
        if (n == 0) return CharScores(FloatArray(0), if (hasRoleHead) FloatArray(0) else null)

        val charIds = IntArray(n)
        var utf16Idx = 0
        for (i in 0 until n) {
            val cp = input.codePointAt(utf16Idx)
            charIds[i] = charToId[cp] ?: 0
            utf16Idx += Character.charCount(cp)
        }

        val hdim = hiddenDim
        var seqInDim = embedDim
        var curSeq = FloatArray(n * seqInDim)
        for (t in 0 until n) {
            embedding.dequantRow(charIds[t], curSeq, t * seqInDim)
        }

        val gates = FloatArray(4 * hdim)
        val h = FloatArray(hdim)
        val c = FloatArray(hdim)

        for (layer in layers) {
            val nextSeq = FloatArray(n * (2 * hdim))

            h.fill(0f)
            c.fill(0f)
            for (t in 0 until n) {
                runLstmStep(layer.fwd, curSeq, t * seqInDim, seqInDim, h, c, gates)
                System.arraycopy(h, 0, nextSeq, t * (2 * hdim), hdim)
            }

            h.fill(0f)
            c.fill(0f)
            for (t in (n - 1) downTo 0) {
                runLstmStep(layer.bwd, curSeq, t * seqInDim, seqInDim, h, c, gates)
                System.arraycopy(h, 0, nextSeq, t * (2 * hdim) + hdim, hdim)
            }

            curSeq = nextSeq
            seqInDim = 2 * hdim
        }

        val out = FloatArray(n * NUM_LABELS)
        val logits = FloatArray(NUM_LABELS)
        for (t in 0 until n) {
            System.arraycopy(headB, 0, logits, 0, NUM_LABELS)
            headW.matvecAddOffset(curSeq, t * seqInDim, seqInDim, logits)
            var maxL = logits[0]
            for (k in 1 until NUM_LABELS) {
                if (logits[k] > maxL) maxL = logits[k]
            }
            var sumExp = 0.0
            for (k in 0 until NUM_LABELS) {
                sumExp += exp((logits[k] - maxL).toDouble())
            }
            val logZ = (maxL.toDouble() + ln(sumExp)).toFloat()
            val base = t * NUM_LABELS
            for (k in 0 until NUM_LABELS) {
                out[base + k] = logits[k] - logZ
            }
        }

        val rw = roleHeadW
        val rb = roleHeadB
        val rolesOut = if (rw != null && rb != null && numRoles > 0) {
            val nr = numRoles
            val rOut = FloatArray(n * nr)
            val rLogits = FloatArray(nr)
            for (t in 0 until n) {
                System.arraycopy(rb, 0, rLogits, 0, nr)
                rw.matvecAddOffset(curSeq, t * seqInDim, seqInDim, rLogits)
                var maxL = rLogits[0]
                for (k in 1 until nr) {
                    if (rLogits[k] > maxL) maxL = rLogits[k]
                }
                var sumExp = 0.0
                for (k in 0 until nr) {
                    sumExp += exp((rLogits[k] - maxL).toDouble())
                }
                val logZ = (maxL.toDouble() + ln(sumExp)).toFloat()
                val base = t * nr
                for (k in 0 until nr) {
                    rOut[base + k] = rLogits[k] - logZ
                }
            }
            rOut
        } else {
            null
        }
        return CharScores(out, rolesOut)
    }

    private fun runLstmStep(
        w: UniLstmWeights,
        seq: FloatArray,
        xOff: Int,
        xLen: Int,
        h: FloatArray,
        c: FloatArray,
        gates: FloatArray,
    ) {
        val hdim = h.size
        System.arraycopy(w.bias, 0, gates, 0, 4 * hdim)
        w.wIh.matvecAddOffset(seq, xOff, xLen, gates)
        w.wHh.matvecAddZero(h, hdim, gates)

        val h2 = 2 * hdim
        val h3 = 3 * hdim
        for (j in 0 until hdim) {
            val iG = fastSigmoid(gates[j])
            val fG = fastSigmoid(gates[hdim + j])
            val gG = fastTanh(gates[h2 + j])
            val oG = fastSigmoid(gates[h3 + j])
            val cNew = fG * c[j] + iG * gG
            val hNew = oG * fastTanh(cNew)
            c[j] = cNew
            h[j] = hNew
        }
    }

    private class UniLstmWeights(
        val wIh: QuantMatrix,
        val wHh: QuantMatrix,
        val bias: FloatArray,
    )

    private class BiLstmLayer(
        val fwd: UniLstmWeights,
        val bwd: UniLstmWeights,
    )

    /**
     * Pre-dequantized FP32 matrix (expanded once at load time from INT8 per-row quantized weights).
     * For BSEG v2 (~339 KB INT8), this uses ~1.35 MB RAM and eliminates per-step Byte->Float
     * conversions and row scaling inside the hot BiLSTM inner loop.
     */
    private class QuantMatrix(
        val rows: Int,
        val cols: Int,
        val weights: FloatArray,
    ) {
        fun dequantRow(row: Int, out: FloatArray, outOff: Int) {
            System.arraycopy(weights, row * cols, out, outOff, cols)
        }

        fun matvecAddZero(x: FloatArray, xLen: Int, out: FloatArray) {
            val w = weights
            val limit = xLen - 7
            var base = 0
            for (r in 0 until rows) {
                var acc0 = 0f
                var acc1 = 0f
                var acc2 = 0f
                var acc3 = 0f
                var c = 0
                while (c < limit) {
                    acc0 += w[base + c] * x[c] + w[base + c + 4] * x[c + 4]
                    acc1 += w[base + c + 1] * x[c + 1] + w[base + c + 5] * x[c + 5]
                    acc2 += w[base + c + 2] * x[c + 2] + w[base + c + 6] * x[c + 6]
                    acc3 += w[base + c + 3] * x[c + 3] + w[base + c + 7] * x[c + 7]
                    c += 8
                }
                var acc = (acc0 + acc1) + (acc2 + acc3)
                while (c < xLen) {
                    acc += w[base + c] * x[c]
                    c++
                }
                out[r] += acc
                base += cols
            }
        }

        fun matvecAddOffset(x: FloatArray, xOff: Int, xLen: Int, out: FloatArray) {
            val w = weights
            val limit = xLen - 7
            var base = 0
            for (r in 0 until rows) {
                var acc0 = 0f
                var acc1 = 0f
                var acc2 = 0f
                var acc3 = 0f
                var c = 0
                while (c < limit) {
                    val xc = xOff + c
                    acc0 += w[base + c] * x[xc] + w[base + c + 4] * x[xc + 4]
                    acc1 += w[base + c + 1] * x[xc + 1] + w[base + c + 5] * x[xc + 5]
                    acc2 += w[base + c + 2] * x[xc + 2] + w[base + c + 6] * x[xc + 6]
                    acc3 += w[base + c + 3] * x[xc + 3] + w[base + c + 7] * x[xc + 7]
                    c += 8
                }
                var acc = (acc0 + acc1) + (acc2 + acc3)
                while (c < xLen) {
                    acc += w[base + c] * x[xOff + c]
                    c++
                }
                out[r] += acc
                base += cols
            }
        }

        companion object {
            fun readFrom(dis: DataInputStream, rows: Int, cols: Int): QuantMatrix {
                val scales = readFloatArrayLE(dis, rows)
                val data = ByteArray(rows * cols)
                dis.readFully(data)
                val weights = FloatArray(rows * cols)
                var base = 0
                for (r in 0 until rows) {
                    val sc = scales[r]
                    for (c in 0 until cols) {
                        weights[base + c] = data[base + c].toFloat() * sc
                    }
                    base += cols
                }
                return QuantMatrix(rows, cols, weights)
            }
        }
    }
}
