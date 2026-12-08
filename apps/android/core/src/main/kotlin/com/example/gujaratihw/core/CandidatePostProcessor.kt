package com.example.gujaratihw.core

/**
 * Re-ranks/augments raw recognizer output before display (keep in sync with the iOS keyboard).
 *
 * 1. Confusable partners are always shown: for each of the top [partnerDepth] candidates, its
 *    visually-confusable partner is inserted right after it if not already in the list.
 *    Pairs come from ml/runs/confusions_top20*.md: ર/૨, પ/૫, ચ/ય, ફ/ક, ૬/૭. A syllable whose base
 *    is in a pair also gets the partner syllable (ચિ -> યિ). Matra siblings: િ/ી, ુ/ૂ, ે/ૈ, ો/ૌ
 *    (કિ -> કી), also for the bare signs.
 * 2. Digit context: if the character before the cursor is a digit (Gujarati or ASCII), digit
 *    partners are added for every candidate and all single-digit candidates move to the front
 *    (stable). So drawing "૨" after "૧" yields ૨ even if the model said ર.
 *
 * Partners are only added if they are valid labels ([labels] = model label set; null = allow all).
 */
class CandidatePostProcessor(
    private val labels: Set<String>? = null,
    private val partnerDepth: Int = 3,
) {
    fun process(raw: List<Candidate>, previousChar: Int?, limit: Int = 10): List<Candidate> {
        if (raw.isEmpty()) return raw
        val digitContext = previousChar != null && Character.isDigit(previousChar)
        val out = raw.toMutableList()

        val depth = if (digitContext) raw.size else minOf(partnerDepth, raw.size)
        for (c in raw.take(depth)) {
            if (c.kind != Candidate.Kind.CHARACTER) continue
            var insertAt = out.indexOf(c) + 1
            for (p in partners(c.text)) {
                if (out.none { it.text == p } && isLabel(p)) {
                    out.add(insertAt++, Candidate(p, c.score * PARTNER_SCORE_FACTOR))
                }
            }
        }

        if (digitContext) {
            val (digits, rest) = out.partition { it.kind == Candidate.Kind.CHARACTER && isDigit(it.text) }
            out.clear()
            out += digits
            out += rest
        }
        return out.take(limit)
    }

    private fun isLabel(s: String) = labels == null || s in labels

    companion object {
        const val PARTNER_SCORE_FACTOR = 0.5f

        /** Symmetric base-character confusions. */
        val BASE_PAIRS: Map<String, String> = listOf(
            "ર" to "૨", "પ" to "૫", "ચ" to "ય", "ફ" to "ક", "૬" to "૭",
        ).flatMap { (a, b) -> listOf(a to b, b to a) }.toMap()

        /** Symmetric dependent-vowel-sign siblings. */
        val MATRA_PAIRS: Map<Char, Char> = listOf(
            'િ' to 'ી', // િ / ી
            'ુ' to 'ૂ', // ુ / ૂ
            'ે' to 'ૈ', // ે / ૈ
            'ો' to 'ૌ', // ો / ૌ
        ).flatMap { (a, b) -> listOf(a to b, b to a) }.toMap()

        fun isDigit(s: String): Boolean =
            s.codePointCount(0, s.length) == 1 && Character.isDigit(s.codePointAt(0))

        /** Partner labels of [label] (may include non-labels; caller filters). */
        fun partners(label: String): List<String> {
            if (label.isEmpty()) return emptyList()
            val res = ArrayList<String>(2)
            BASE_PAIRS[label]?.let { res += it }
            // Syllable with a confusable base consonant: ચિ -> યિ
            if (label.length > 1) {
                val base = label.substring(0, 1)
                val tail = label.substring(1)
                if (!isDigit(base)) BASE_PAIRS[base]?.takeIf { !isDigit(it) }?.let { res += it + tail }
            }
            // Matra sibling on the last code unit: કિ -> કી, િ -> ી
            MATRA_PAIRS[label.last()]?.let { res += label.dropLast(1) + it }
            return res
        }
    }
}
