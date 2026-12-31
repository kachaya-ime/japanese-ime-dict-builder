package ime.engine

/**
 * Stage (1)〜(3) を貫通する基本ロール（`RoleFlag` 下位 6 bit・最大 64 枠・現在 32 クラス）。
 * Rust `src/span_dict.rs` の `BaseRole` と完全一致。
 */
enum class BaseRole(val code: Int) {
    /** 終助詞・準体助詞等（`ね`, `よ`, `の`） */
    OtherParticle(0),
    /** 主要格助詞（`を`, `が`, `に`, `で`, `へ`, `と`, `から`） */
    CaseParticle(1),
    /** 係助詞・副助詞（`は`, `も`, `だけ`, `さえ`, `こそ`） */
    TopicParticle(2),
    /** 接続助詞（`て`, `ば`, `けど`, `ので`, `ながら`, 接続助詞`が`） */
    ConjParticle(3),
    /** 助動詞・補助用言（`た`, `だ`, `ない`, `ます`, `です`, `いる`, `ある`） */
    Aux(4),
    /** 一般普通名詞（`卵`, `版画`, `土蔵`） */
    Noun(5),
    /** サ変可能名詞（`依頼`, `専攻`, `盗難`, `選択`） */
    SahenNoun(6),
    /** 形式・非自立名詞（`こと`, `もの`, `ため`, `よう`, `ところ`） */
    FormalNoun(7),
    /** 副詞可能・時間名詞（`今日`, `当時`, `現在`, `すべて`） */
    TempNoun(8),
    /** 代名詞（`これ`, `それ`, `彼`, `私`, `どれ`） */
    Pronoun(9),
    /** 自立動詞（連用形以外: 終止・連体・未然等） */
    Verb(10),
    /** 自立動詞・連用形（`描き`, `残し`, `行い`） */
    VerbRenyou(11),
    /** 形容詞・形状詞（`痛い`, `固い`, `重要`, `高い`） */
    Adj(12),
    /** 副詞（`例えば`, `もっとも`, `そのまま`） */
    Adv(13),
    /** 連体詞（`この`, `その`, `ある`, `大きな`, `あらゆる`） */
    Adnominal(14),
    /** 接続詞（`しかし`, `あるいは`, `また`, `および`） */
    Conjunction(15),
    /** 接頭辞（`多`, `不`, `再`, `最`, `非`, `お`, `ご`） */
    Prefix(16),
    /** 接尾辞（助数詞以外: `上`, `的`, `さん`, `化`） */
    Suffix(17),
    /** 助数詞・単位（`点`, `円`, `年`, `人`, `回`, `個`） */
    Counter(18),
    /** 数詞（`<数詞>`） */
    Numeral(19),
    /** 固有名詞-地名（`<地名>`） */
    Place(20),
    /** 固有名詞-国名（`<国名>`） */
    Country(21),
    /** 固有名詞-人名（`<人名>`） */
    Person(22),
    /** その他固有名詞（`<固有>`） */
    Proper(23),
    /** 句読点・括弧・補助記号（`、`, `。`, `「`） */
    Symbol(24),
    /** 補助動詞・非自立用言（`いる`, `いく`, `くる`, `みる`, `おく`, `しまう`） */
    AuxVerb(25),
    /** 感動詞（`こんにちは`, `はい`, `えっ`, `ありがとう`） */
    Interjection(26),
    /** 格助詞「が」 */
    CaseParticleGa(27),
    /** 格助詞「を」 */
    CaseParticleWo(28),
    /** 格助詞「に」 */
    CaseParticleNi(29),
    /** 打ち消し助動詞（`ない`, `ぬ`, `ん`, `なく`, `なかっ`） */
    AuxNeg(30),
    /** 過去・完了助動詞（`た`, `だ`） */
    AuxPast(31);

    val bit: Long
        get() = 1L shl code

    val canPred: Boolean
        get() = this == SahenNoun || this == Verb || this == VerbRenyou || this == Adj

    val isSurfaceContent: Boolean
        get() = when (this) {
            Noun, SahenNoun, FormalNoun, TempNoun,
            Verb, VerbRenyou, Adj, Adv,
            Prefix, Suffix, Counter -> true
            else -> false
        }

    val isProper: Boolean
        get() = this == Place || this == Country || this == Person || this == Proper

    val isParticle: Boolean
        get() = this == OtherParticle || this == CaseParticle || this == TopicParticle || this == ConjParticle ||
            this == CaseParticleGa || this == CaseParticleWo || this == CaseParticleNi

    val isBigramParticle: Boolean
        get() = this == CaseParticle || this == TopicParticle || this == OtherParticle ||
            this == ConjParticle || this == Pronoun || this == Adnominal || this == Conjunction ||
            this == Aux || this == AuxVerb || this == CaseParticleGa || this == CaseParticleWo ||
            this == CaseParticleNi || this == AuxNeg || this == AuxPast

    val isCommonNoun: Boolean
        get() = this == Noun || this == SahenNoun || this == FormalNoun || this == TempNoun

    val isClauseBoundary: Boolean
        get() = this == Symbol || this == Conjunction

    val isStrictPredicate: Boolean
        get() = this == Verb || this == VerbRenyou || this == Adj

    val isVerbOrAux: Boolean
        get() = this == Verb || this == VerbRenyou || this == Aux || this == AuxVerb ||
            this == AuxNeg || this == AuxPast

    val coocClass: PpmiUtils.CoocPosClass
        get() = when (this) {
            Place -> PpmiUtils.CoocPosClass.ClassToken(PpmiUtils.CLASS_PLACE)
            Country -> PpmiUtils.CoocPosClass.ClassToken(PpmiUtils.CLASS_COUNTRY)
            Person -> PpmiUtils.CoocPosClass.ClassToken(PpmiUtils.CLASS_PERSON)
            Proper -> PpmiUtils.CoocPosClass.ClassToken(PpmiUtils.CLASS_PROPER)
            Numeral -> PpmiUtils.CoocPosClass.ClassToken(PpmiUtils.CLASS_NUMERAL)
            else -> if (isSurfaceContent) PpmiUtils.CoocPosClass.Surface else PpmiUtils.CoocPosClass.Exclude
        }

    val classToken: String?
        get() = (coocClass as? PpmiUtils.CoocPosClass.ClassToken)?.token

    companion object {
        private val BY_CODE = Array(64) { OtherParticle }.apply {
            for (r in values()) {
                this[r.code] = r
            }
        }

        fun fromCode(raw: Int): BaseRole = BY_CODE[raw and 0x3F]
    }
}

/**
 * 1 バイト役割フラグ（下位 6 bit: [BaseRole], bit 6: `ATTR_PREFER_KANA`, bit 7: `ATTR_USER_LEARNED`）。
 * Rust `src/span_dict.rs` の `RoleFlag` と完全一致。
 */
@JvmInline
value class RoleFlag(val raw: Int) {
    val base: BaseRole
        get() = BaseRole.fromCode(raw)

    val canPred: Boolean
        get() = base.canPred

    val isCounter: Boolean
        get() = base == BaseRole.Counter

    val preferKana: Boolean
        get() = (raw and ATTR_PREFER_KANA) != 0

    val isUserLearned: Boolean
        get() = (raw and ATTR_USER_LEARNED) != 0

    fun isCaseParticle(surface: String): Boolean =
        (base == BaseRole.CaseParticle || base == BaseRole.CaseParticleGa || base == BaseRole.CaseParticleWo || base == BaseRole.CaseParticleNi) &&
            PpmiUtils.isCaseParticleSurface(surface)

    companion object {
        const val ATTR_PREFER_KANA = 1 shl 6 // 0x40
        const val ATTR_USER_LEARNED = 1 shl 7 // 0x80

        fun of(base: BaseRole, attrs: Int = 0): RoleFlag =
            RoleFlag((base.code and 0x3F) or (attrs and 0xC0))

        fun fromByte(value: Int): RoleFlag = RoleFlag(value and 0xFF)
    }
}

/**
 * `span_dict.db` (`span_candidates`) の 1 行。
 */
data class SpanCandidateRow(
    val surface: String,
    val priority: Long,
    val roleFlag: RoleFlag,
    val roleMask: Long,
    val baseForm: String,
)

/**
 * 変換候補（表記と優先度）。
 * システム辞書の初期優先度は上限 `MAX_DICT_PRIORITY = 10_000L`。
 * ユーザー学習語は `> MAX_DICT_PRIORITY`（例: UNIX タイムスタンプ）を付与する。
 */
data class Candidate(
    val surface: String,
    val priority: Long,
) {
    companion object {
        const val MAX_DICT_PRIORITY = 10_000L
        const val MIN_LEARNED_PRIORITY = 10_001L
    }
}

/**
 * 変換結果の 1 スパン（文節／形態素）。
 * Rust `ConversionSegment` 相当。
 */
data class ConversionSegment(
    val reading: String,
    var role: RoleFlag,
    val emitCost: Int = 0,
    val connCost: Int = 0,
    val candidates: MutableList<Candidate>,
    val candidateBaseForms: Map<String, String> = emptyMap(),
    val candidateRoles: MutableMap<String, Int> = HashMap(),
    val isUnk: Boolean = false,
) {
    val topSurface: String
        get() = candidates.firstOrNull()?.surface ?: reading

    fun roleFor(surface: String): RoleFlag =
        candidateRoles[surface]?.let { RoleFlag.fromByte(it) } ?: role

    fun ppmiKeyFor(surface: String): String = candidateBaseForms[surface] ?: surface

    fun deepCopy(): ConversionSegment = ConversionSegment(
        reading = reading,
        role = role,
        emitCost = emitCost,
        connCost = connCost,
        candidates = ArrayList(candidates),
        candidateBaseForms = candidateBaseForms,
        candidateRoles = HashMap(candidateRoles),
        isUnk = isUnk,
    )
}

/**
 * 1 つの変換パス結果。
 * Rust `ConversionResult` 相当。
 */
data class ConversionResult(
    val segments: MutableList<ConversionSegment>,
    val eosConnCost: Int = 0,
    val totalCost: Long = 0L,
) {
    fun topConversion(): String = buildString {
        for (seg in segments) append(seg.topSurface)
    }

    fun readingSegmentation(): String = segments.joinToString(" / ") { it.reading }

    fun deepCopy(): ConversionResult = ConversionResult(
        segments = segments.mapTo(ArrayList(segments.size)) { it.deepCopy() },
        eosConnCost = eosConnCost,
        totalCost = totalCost,
    )
}

/**
 * リランカー設定（`config/engine_config.json` 相当）。
 */
data class EngineConfig(
    val contextWindow: Int = 4,
    val pathPpmiWeight: Long = 3L,
    val caseFrameWeight: Long = 3L,
    val bigramWeight: Long = 1L,
    val trigramWeight: Long = 1L,
    val rankPenalty: Long = 100L,
    val priorityGapWeight: Long = 1L,
    val surfaceBeamWidth: Int = 4,
    val pathPriorityWeight: Long = 0L,
    val minRerankPriority: Long = 0L,
    val roleTransWeight: Long = 40L,
    val leftTopicWeight: Long = 100L,
)

data class VerbStyleByContextConfig(
    val targetPosPrefix: String = "動詞-非自立可能",
    val mainVerbKanjiAnyCase: List<String> = listOf("見る", "置く", "上げる"),
    val mainVerbKanjiNonWo: List<String> = listOf("行く", "来る", "出る"),
    val auxVerbHiraganaAfterTe: List<String> = listOf(
        "見る", "置く", "行く", "来る", "上げる", "呉れる", "貰う",
        "仕舞う", "居る", "有る", "在る", "おる", "折る", "頂く", "下さる", "致す",
    ),
)

data class Top1VariantInterleaveConfig(
    val maxVariants: Int = 3,
    val includePairSwaps: Boolean = true,
    val includeThirdCandidate: Boolean = true,
)

data class NumberRewriterConfig(
    val enabled: Boolean = true,
    val maxExtraCandidates: Int = 2,
)

data class TransliterationRewriterConfig(
    val enabled: Boolean = true,
    val maxInputChars: Int = 16,
)

data class SymbolRewriterConfig(
    val enabled: Boolean = true,
    val entries: Map<String, List<String>> = DEFAULT_ENTRIES,
) {
    companion object {
        val DEFAULT_ENTRIES: Map<String, List<String>> = mapOf(
            "かっこ" to listOf("（）", "「」", "『』", "【】"),
            "やじるし" to listOf("→", "←", "↑", "↓"),
            "まる" to listOf("○", "◎", "●", "◯"),
            "こめ" to listOf("※"),
            "ど" to listOf("℃", "°"),
            "ぱーせんと" to listOf("%", "％"),
            "なみ" to listOf("～", "〜"),
            "なかぐろ" to listOf("・"),
        )
    }
}

/**
 * デコーダ・リランカー・Rewriter のスタイルルール設定（`config/decoder_style_rules.json` 相当）。
 */
data class DecoderStyleRules(
    val verbStyleByContext: VerbStyleByContextConfig = VerbStyleByContextConfig(),
    val top1VariantInterleave: Top1VariantInterleaveConfig = Top1VariantInterleaveConfig(),
    val numberRewriter: NumberRewriterConfig = NumberRewriterConfig(),
    val transliterationRewriter: TransliterationRewriterConfig = TransliterationRewriterConfig(),
    val symbolRewriter: SymbolRewriterConfig = SymbolRewriterConfig(),
)
