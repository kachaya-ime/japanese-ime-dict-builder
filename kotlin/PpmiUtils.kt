package ime.engine

/**
 * PPMI / Kneser-Ney リランカー用の品詞・表記・キー生成ユーティリティ。
 * Rust `src/ppmi.rs` と完全一致。
 */
object PpmiUtils {
    const val CLASS_PLACE = "<地名>"
    const val CLASS_COUNTRY = "<国名>"
    const val CLASS_PERSON = "<人名>"
    const val CLASS_PROPER = "<固有>"
    const val CLASS_NUMERAL = "<数詞>"

    sealed interface CoocPosClass {
        object Exclude : CoocPosClass
        object Surface : CoocPosClass
        data class ClassToken(val token: String) : CoocPosClass
    }

    fun isClassToken(s: String): Boolean =
        s == CLASS_PLACE || s == CLASS_COUNTRY || s == CLASS_PERSON ||
            s == CLASS_PROPER || s == CLASS_NUMERAL

    fun isCaseParticleSurface(s: String): Boolean =
        s == "を" || s == "が" || s == "に" || s == "で" ||
            s == "へ" || s == "と" || s == "から"

    fun formatCaseKey(arg: String, particle: String): String = "$arg:$particle"

    fun formatBigramKey(prev: String): String = ">$prev"

    fun formatTrigramKey(prev2: String, prev1: String): String = ">>$prev2:$prev1"

    fun baseRoleClassToken(role: BaseRole): String? = role.classToken

    /**
     * 表記が日本語文字のみで構成され、かつ「少なくとも 1 文字以上の漢字を含む」または
     * 「2 文字以上のカタカナ語（長音含む）」であるかを判定する。
     */
    fun isJapaneseSurface(s: String): Boolean {
        if (s.isEmpty()) return false
        var hasKanji = false
        var allKatakana = true
        var hasKatakanaLetter = false
        var charCount = 0

        var idx = 0
        while (idx < s.length) {
            val cp = s.codePointAt(idx)
            idx += Character.charCount(cp)
            charCount++

            val isKanji = (cp in 0x4E00..0x9FFF) ||
                (cp in 0x3400..0x4DBF) ||
                (cp in 0xF900..0xFAFF)
            if (isKanji) {
                hasKanji = true
                allKatakana = false
                continue
            }
            val isKataLetter = cp in 0x30A1..0x30F6
            val isProlonged = cp == 0x30FC
            if (isKataLetter) {
                hasKatakanaLetter = true
                continue
            }
            if (isProlonged) {
                continue
            }
            allKatakana = false
            val isHiraOrIter = (cp in 0x3040..0x309F) ||
                (cp in 0x30A0..0x30FF) ||
                cp == 0x3005
            if (!isHiraOrIter) {
                return false
            }
        }

        return hasKanji || (allKatakana && hasKatakanaLetter && charCount >= 2)
    }
}
