package ime.engine

import java.io.BufferedInputStream
import java.io.DataInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.tanh

private class Conv1dLayer(
    val wConv: QuantMatrix,
    val bias: FloatArray,
    val inDim: Int,
    val outDim: Int,
    val kLen: Int = 5,
)

class CharScores(
    val bmesLogProbs: Array<FloatArray>,
    val roleLogProbs: FloatArray?,
)

class SpanPath(
    val spans: List<Pair<Int, Int>>,
    val score: Float,
) {
    val logProb: Float get() = score
}

/**
 * Pure Kotlin Character-level 1D-CNN BMES span segmenter for Android IME Stage (1).
 * GPU-optimized (DirectML BCNV format) INT8 quantized binary inference model.
 */
class KanaSegmenter private constructor(
    val vocabSize: Int,
    val embedDim: Int,
    val hiddenDim: Int,
    val numLayers: Int,
    val numRoles: Int,
    private val charToId: HashMap<Int, Int>,
    private val embedding: QuantMatrix,
    private val layers: Array<BiLstmLayer>,
    private val convLayers: Array<Conv1dLayer>,
    private val headW: QuantMatrix,
    private val headB: FloatArray,
    private val roleHeadW: QuantMatrix?,
    private val roleHeadB: FloatArray?,
    private val normWeight: FloatArray?,
    private val normBias: FloatArray?,
    val isConv1d: Boolean,
) {
    companion object {
        private const val BSEG_VERSION = 1
        private const val BSEG_VERSION_V2 = 2
        private const val QUANT_INT8_PER_ROW = 1
        const val NUM_LABELS = 4 // 0=B, 1=M, 2=E, 3=S
        const val MAX_ROLES = 64 // 6-bit BaseRole limit

        fun load(input: InputStream): KanaSegmenter {
            val dis = DataInputStream(BufferedInputStream(input, 32768))
            val magic = ByteArray(4)
            dis.readFully(magic)
            val isConv1d = magic[0] == 'B'.code.toByte() &&
                    magic[1] == 'C'.code.toByte() &&
                    magic[2] == 'N'.code.toByte() &&
                    magic[3] == 'V'.code.toByte()
            val isBseg = magic[0] == 'B'.code.toByte() &&
                    magic[1] == 'S'.code.toByte() &&
                    magic[2] == 'E'.code.toByte() &&
                    magic[3] == 'G'.code.toByte()
            val isBgru = magic[0] == 'B'.code.toByte() &&
                    magic[1] == 'G'.code.toByte() &&
                    magic[2] == 'R'.code.toByte() &&
                    magic[3] == 'U'.code.toByte()
            require(isConv1d || isBseg || isBgru) { "Invalid BSEG/BCNV magic header" }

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
            val kernelSize = if (isConv1d) readIntLE(dis) else 5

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

            val layers: Array<BiLstmLayer>
            val convLayers: Array<Conv1dLayer>

            if (isConv1d) {
                layers = emptyArray()
                convLayers = Array(numLayers) { l ->
                    val inDim = if (l == 0) embedDim else hiddenDim
                    val outDim = hiddenDim
                    val wConv = QuantMatrix.readFrom(dis, outDim, inDim * kernelSize)
                    val bias = readFloatArrayLE(dis, outDim)
                    Conv1dLayer(wConv, bias, inDim, outDim, kernelSize)
                }
            } else {
                convLayers = emptyArray()
                layers = Array(numLayers) { l ->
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
            }

            val inProjDim = if (isConv1d) hiddenDim else 2 * hiddenDim
            val normWeight = if (isConv1d) readFloatArrayLE(dis, hiddenDim) else null
            val normBias = if (isConv1d) readFloatArrayLE(dis, hiddenDim) else null

            val headW = QuantMatrix.readFrom(dis, NUM_LABELS, inProjDim)
            val headB = readFloatArrayLE(dis, NUM_LABELS)
            val roleHeadW = if (numRoles > 0) {
                QuantMatrix.readFrom(dis, numRoles, inProjDim)
            } else {
                null
            }
            val roleHeadB = if (numRoles > 0) {
                readFloatArrayLE(dis, numRoles)
            } else {
                null
            }

            return KanaSegmenter(
                vocabSize = vocabSize,
                embedDim = embedDim,
                hiddenDim = hiddenDim,
                numLayers = numLayers,
                numRoles = numRoles,
                charToId = charToId,
                embedding = embedding,
                layers = layers,
                convLayers = convLayers,
                headW = headW,
                headB = headB,
                roleHeadW = roleHeadW,
                roleHeadB = roleHeadB,
                normWeight = normWeight,
                normBias = normBias,
                isConv1d = isConv1d,
            )
        }

        private fun readIntLE(dis: DataInputStream): Int {
            val b0 = dis.readUnsignedByte()
            val b1 = dis.readUnsignedByte()
            val b2 = dis.readUnsignedByte()
            val b3 = dis.readUnsignedByte()
            return b0 or (b1 shl 8) or (b2 shl 16) or (b3 shl 24)
        }

        private fun readFloatArrayLE(dis: DataInputStream, size: Int): FloatArray {
            val bytes = ByteArray(size * 4)
            dis.readFully(bytes)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val fa = FloatArray(size)
            for (i in 0 until size) {
                fa[i] = bb.float
            }
            return fa
        }

        fun spanRoleLogProbs(
            roleLps: FloatArray?,
            numRoles: Int,
            start: Int,
            end: Int,
        ): FloatArray? {
            if (roleLps == null || numRoles == 0 || end <= start) return null
            val len = end - start
            val avg = FloatArray(numRoles)
            for (t in start until end) {
                val base = t * numRoles
                for (k in 0 until numRoles) {
                    avg[k] += roleLps[base + k]
                }
            }
            for (k in 0 until numRoles) {
                avg[k] /= len.toFloat()
            }
            return avg
        }

        fun decodeSpansFromLogProbs(
            input: String,
            logProbs: Array<FloatArray>,
            maxSpanChars: Int,
            nBest: Int,
            segWeight: Float = 1.0f,
            unigramWeight: Float = 0.65f,
            spanPenalty: Float = 0.0f,
            roleLogProbs: FloatArray? = null,
            numRoles: Int = 32,
            roleWeight: Float = 0.0f,
            readingUnigramLp: (String) -> Float? = { null },
            isCancelled: () -> Boolean = { false },
        ): List<SpanPath> {
            val n = input.length
            if (n == 0 || isCancelled()) return emptyList()

            class PathNode(val score: Float, val spans: List<Pair<Int, Int>>)

            val lattice = Array(n + 1) { ArrayList<PathNode>() }
            lattice[0].add(PathNode(0.0f, emptyList()))

            for (i in 0 until n) {
                if (isCancelled()) return emptyList()
                val currentPaths = lattice[i]
                if (currentPaths.isEmpty()) continue

                if (currentPaths.size > nBest) {
                    currentPaths.sortByDescending { it.score }
                    val topScore = currentPaths[0].score
                    val pruned = ArrayList<PathNode>(nBest)
                    for (idx in 0 until currentPaths.size) {
                        val p = currentPaths[idx]
                        if (topScore - p.score > 20.0f) break
                        pruned.add(p)
                        if (pruned.size >= nBest) break
                    }
                    lattice[i] = pruned
                }

                val limit = minOf(n, i + maxSpanChars)
                for (j in (i + 1)..limit) {
                    val sub = input.substring(i, j)
                    val uniLp = readingUnigramLp(sub) ?: -12.0f
                    var spanLp = 0.0f
                    var roleLpSum = 0.0f
                    for (k in i until j) {
                        val tag = if (j - i == 1) 3 else if (k == i) 0 else if (k == j - 1) 2 else 1
                        spanLp += logProbs[k][tag]
                        if (roleLogProbs != null && numRoles > 0 && roleWeight > 0.0f) {
                            val baseOffset = k * numRoles
                            var maxR = -100.0f
                            for (rIdx in 0 until numRoles) {
                                if (baseOffset + rIdx < roleLogProbs.size) {
                                    val rVal = roleLogProbs[baseOffset + rIdx]
                                    if (rVal > maxR) maxR = rVal
                                }
                            }
                            roleLpSum += maxR
                        }
                    }
                    val stepScore = (spanLp * segWeight) + (roleLpSum * roleWeight) + (uniLp * unigramWeight) - spanPenalty

                    val dest = lattice[j]
                    for (pIdx in 0 until currentPaths.size) {
                        val path = currentPaths[pIdx]
                        dest.add(PathNode(path.score + stepScore, path.spans + Pair(i, j)))
                    }
                    if (dest.size > nBest * 2) {
                        dest.sortByDescending { it.score }
                        val trimmed = ArrayList<PathNode>(nBest)
                        for (idx in 0 until dest.size) {
                            trimmed.add(dest[idx])
                            if (trimmed.size >= nBest) break
                        }
                        lattice[j] = trimmed
                    }
                }
            }

            lattice[n].sortByDescending { it.score }
            return lattice[n].take(nBest).map { SpanPath(it.spans, it.score) }
        }
    }

    val hasRoleHead: Boolean
        get() = roleHeadW != null && roleHeadB != null

    fun scoreChars(input: String): Array<FloatArray> {
        return scoreCharsWithRoles(input).bmesLogProbs
    }

    fun scoreCharsWithRoles(
        input: String,
        temperature: Float = 1.0f,
        isCancelled: () -> Boolean = { false },
    ): CharScores {
        val res = if (isConv1d) {
            scoreCharsConv1d(input, temperature, isCancelled)
        } else {
            scoreCharsLstm(input, temperature, isCancelled)
        }
        return CharScores(res.first, res.second)
    }

    private fun scoreCharsLstm(
        input: String,
        temperature: Float = 1.0f,
        isCancelled: () -> Boolean = { false },
    ): Pair<Array<FloatArray>, FloatArray?> {
        val charIds = IntArray(input.length)
        var n = 0
        var idx = 0
        while (idx < input.length) {
            val cp = input.codePointAt(idx)
            charIds[n++] = charToId[cp] ?: 0
            idx += Character.charCount(cp)
        }
        if (n == 0) return Pair(emptyArray(), null)

        val hdim = hiddenDim
        val seqInDim = embedDim
        var curSeq = Array(n) { FloatArray(seqInDim) }
        for (t in 0 until n) {
            embedding.dequantRow(charIds[t], curSeq[t])
        }

        val gates = FloatArray(4 * hdim)
        val h = FloatArray(hdim)
        val c = FloatArray(hdim)

        for (l in 0 until numLayers) {
            if (isCancelled()) throw DecodeCancelledException()
            val layer = layers[l]
            val nextSeq = Array(n) { FloatArray(2 * hdim) }

            // Forward
            h.fill(0.0f)
            c.fill(0.0f)
            for (t in 0 until n) {
                stepLstm(layer.fwd, curSeq[t], h, c, gates)
                System.arraycopy(h, 0, nextSeq[t], 0, hdim)
            }

            // Backward
            h.fill(0.0f)
            c.fill(0.0f)
            for (t in n - 1 downTo 0) {
                stepLstm(layer.bwd, curSeq[t], h, c, gates)
                System.arraycopy(h, 0, nextSeq[t], hdim, hdim)
            }

            curSeq = nextSeq
        }

        val out = Array(n) { FloatArray(NUM_LABELS) }
        val rolesOut = if (numRoles > 0 && roleHeadW != null && roleHeadB != null) {
            FloatArray(n * numRoles)
        } else null

        for (t in 0 until n) {
            val bmesLogits = headB.clone()
            headW.matvecAdd(curSeq[t], bmesLogits)
            var maxL = Float.NEGATIVE_INFINITY
            for (v in bmesLogits) if (v > maxL) maxL = v
            var sumExp = 0.0f
            for (v in bmesLogits) sumExp += exp(v - maxL)
            val logZ = maxL + ln(sumExp)
            for (k in 0 until NUM_LABELS) {
                out[t][k] = bmesLogits[k] - logZ
            }

            if (rolesOut != null && roleHeadW != null && roleHeadB != null) {
                val rLogits = roleHeadB.clone()
                roleHeadW.matvecAdd(curSeq[t], rLogits)
                var rMaxL = Float.NEGATIVE_INFINITY
                for (v in rLogits) if (v > rMaxL) rMaxL = v
                var rSumExp = 0.0f
                for (v in rLogits) rSumExp += exp(v - rMaxL)
                val rLogZ = rMaxL + ln(rSumExp)
                val base = t * numRoles
                for (k in 0 until numRoles) {
                    rolesOut[base + k] = rLogits[k] - rLogZ
                }
            }
        }

        return Pair(out, rolesOut)
    }

    private fun scoreCharsConv1d(
        input: String,
        temperature: Float = 1.0f,
        isCancelled: () -> Boolean = { false },
    ): Pair<Array<FloatArray>, FloatArray?> {
        var n = 0
        var idx = 0
        val charIds = IntArray(input.length)
        while (idx < input.length) {
            val cp = input.codePointAt(idx)
            charIds[n++] = charToId[cp] ?: 0
            idx += Character.charCount(cp)
        }
        if (n == 0) return Pair(emptyArray(), null)

        var curr = Array(n) { FloatArray(embedDim) }
        for (i in 0 until n) {
            embedding.dequantRow(charIds[i], curr[i])
        }

        for (l in convLayers.indices) {
            if (isCancelled()) throw DecodeCancelledException()
            val layer = convLayers[l]
            val inD = layer.inDim
            val outD = layer.outDim
            val kLen = layer.kLen
            val half = kLen / 2

            val paddedN = n + 2 * half
            val padded = Array(paddedN) { FloatArray(inD) }
            for (i in 0 until n) {
                System.arraycopy(curr[i], 0, padded[half + i], 0, inD)
            }

            val nextVec = Array(n) { FloatArray(outD) }
            for (t in 0 until n) {
                for (r in 0 until outD) {
                    var acc = 0.0f
                    val scale = layer.wConv.scales[r]
                    val rowData = layer.wConv.data
                    val rowBase = r * (inD * kLen)

                    for (k in 0 until kLen) {
                        val srcSlice = padded[t + k]
                        var d = 0
                        var qSum = 0.0f
                        while (d < inD) {
                            val wOffset = rowBase + d * kLen + k
                            qSum += rowData[wOffset].toFloat() * srcSlice[d]
                            d++
                        }
                        acc += qSum
                    }
                    val sum = layer.bias[r] + acc * scale
                    nextVec[t][r] = max(0.0f, sum).coerceAtMost(100.0f)
                }
                if (inD == outD) {
                    for (d in 0 until outD) {
                        nextVec[t][d] = (nextVec[t][d] + curr[t][d]).coerceAtMost(100.0f)
                    }
                }
            }
            curr = nextVec
        }

        if (normWeight != null && normBias != null) {
            for (t in 0 until n) {
                val vec = curr[t]
                var sum = 0.0f
                for (v in vec) sum += v
                val mean = sum / hiddenDim
                var varSum = 0.0f
                for (v in vec) {
                    val diff = v - mean
                    varSum += diff * diff
                }
                val std = kotlin.math.sqrt(varSum / hiddenDim + 1e-5f)
                for (d in 0 until hiddenDim) {
                    vec[d] = ((vec[d] - mean) / std) * normWeight[d] + normBias[d]
                }
            }
        }

        val out = Array(n) { FloatArray(NUM_LABELS) }
        val rolesOut = if (numRoles > 0 && roleHeadW != null && roleHeadB != null) {
            FloatArray(n * numRoles)
        } else null

        for (t in 0 until n) {
            val bmesLogits = headB.clone()
            headW.matvecAdd(curr[t], bmesLogits)
            var maxL = Float.NEGATIVE_INFINITY
            for (v in bmesLogits) {
                if (v.isFinite() && v > maxL) {
                    maxL = v
                }
            }
            if (!maxL.isFinite() || maxL == Float.NEGATIVE_INFINITY) {
                maxL = 0.0f
            }
            var sumExp = 0.0f
            for (v in bmesLogits) {
                val diff = if (v.isFinite()) (v - maxL).coerceIn(-80.0f, 0.0f) else -80.0f
                sumExp += exp(diff)
            }
            val logZ = maxL + ln(max(1e-8f, sumExp))
            for (k in 0 until NUM_LABELS) {
                val valK = if (bmesLogits[k].isFinite()) bmesLogits[k] else -20.0f
                out[t][k] = valK - logZ
            }

            if (rolesOut != null && roleHeadW != null && roleHeadB != null) {
                val rLogits = roleHeadB.clone()
                roleHeadW.matvecAdd(curr[t], rLogits)
                var rMaxL = Float.NEGATIVE_INFINITY
                for (v in rLogits) if (v.isFinite() && v > rMaxL) rMaxL = v
                if (!rMaxL.isFinite()) rMaxL = 0.0f
                var rSumExp = 0.0f
                for (v in rLogits) rSumExp += exp((v - rMaxL).coerceIn(-80.0f, 0.0f))
                val rLogZ = rMaxL + ln(max(1e-8f, rSumExp))
                val base = t * numRoles
                for (k in 0 until numRoles) {
                    rolesOut[base + k] = rLogits[k] - rLogZ
                }
            }
        }

        return Pair(out, rolesOut)
    }

    private fun stepLstm(
        weights: UniLstmWeights,
        x: FloatArray,
        h: FloatArray,
        c: FloatArray,
        gatesBuf: FloatArray,
    ) {
        val hdim = hiddenDim
        System.arraycopy(weights.bias, 0, gatesBuf, 0, 4 * hdim)
        weights.wIh.matvecAdd(x, gatesBuf)
        weights.wHh.matvecAdd(h, gatesBuf)

        for (i in 0 until hdim) {
            val iG = sigmoid(gatesBuf[i])
            val fG = sigmoid(gatesBuf[hdim + i])
            val gG = tanh(gatesBuf[2 * hdim + i])
            val oG = sigmoid(gatesBuf[3 * hdim + i])

            val cNext = fG * c[i] + iG * gG
            val hNext = oG * tanh(cNext)
            c[i] = cNext
            h[i] = hNext
        }
    }

    private fun sigmoid(x: Float): Float {
        return if (x >= 0.0f) {
            1.0f / (1.0f + exp(-x))
        } else {
            val z = exp(x)
            z / (1.0f + z)
        }
    }
}

private class QuantMatrix private constructor(
    val rows: Int,
    val cols: Int,
    val scales: FloatArray,
    val data: ByteArray,
) {
    companion object {
        fun readFrom(dis: DataInputStream, rows: Int, cols: Int): QuantMatrix {
            val scales = readFloatArrayLE(dis, rows)
            val data = ByteArray(rows * cols)
            dis.readFully(data)
            return QuantMatrix(rows, cols, scales, data)
        }

        private fun readFloatArrayLE(dis: DataInputStream, size: Int): FloatArray {
            val bytes = ByteArray(size * 4)
            dis.readFully(bytes)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val fa = FloatArray(size)
            for (i in 0 until size) {
                fa[i] = bb.float
            }
            return fa
        }
    }

    fun dequantRow(row: Int, out: FloatArray) {
        val scale = scales[row]
        val base = row * cols
        for (j in 0 until cols) {
            out[j] = data[base + j].toFloat() * scale
        }
    }

    fun dotRow(row: Int, x: FloatArray): Float {
        val scale = scales[row]
        val base = row * cols
        var acc0 = 0.0f
        var acc1 = 0.0f
        var acc2 = 0.0f
        var acc3 = 0.0f
        val limit = cols and 3.inv()
        var j = 0
        while (j < limit) {
            acc0 += data[base + j].toFloat() * x[j]
            acc1 += data[base + j + 1].toFloat() * x[j + 1]
            acc2 += data[base + j + 2].toFloat() * x[j + 2]
            acc3 += data[base + j + 3].toFloat() * x[j + 3]
            j += 4
        }
        var acc = acc0 + acc1 + acc2 + acc3
        while (j < cols) {
            acc += data[base + j].toFloat() * x[j]
            j++
        }
        val res = acc * scale
        return if (res.isFinite()) res else 0.0f
    }

    fun matvecAdd(x: FloatArray, out: FloatArray) {
        for (r in 0 until rows) {
            out[r] += dotRow(r, x)
        }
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
