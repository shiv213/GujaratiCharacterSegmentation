package com.example.gujaratihw.core

/**
 * Word completion / next-word prediction for the candidate bar.
 * Backed by data/wordlist/gu_freq.tsv ("word\tcount") and gu_bigrams.tsv ("w1\tw2\tcount"),
 * trimmed at build time (see app/build.gradle.kts `syncModel`).
 */
interface Suggester {
    /** Words starting with [prefix] (strictly longer), best first. [previousWord] boosts bigram matches. */
    fun complete(prefix: String, previousWord: String? = null, limit: Int = 5): List<Candidate>

    /** Likely words after [previousWord] (empty current word, e.g. right after a space). */
    fun nextWords(previousWord: String, limit: Int = 5): List<Candidate> = emptyList()
}

/** Stub used when no word list is bundled. */
object NoOpSuggester : Suggester {
    override fun complete(prefix: String, previousWord: String?, limit: Int): List<Candidate> = emptyList()
}

/**
 * Prefix lookup over a lexicographically sorted word array: binary search finds the contiguous
 * range of words sharing the prefix (UTF-16 order is consistent with startsWith), then a top-k
 * selection by score. ~40k words: O(log n + range) per query, well under 1 ms even for 1-char
 * prefixes. Bigram matches with the previous word rank above plain unigram frequency.
 */
class WordSuggester(
    unigrams: List<Pair<String, Long>>,
    bigrams: List<Triple<String, String, Long>> = emptyList(),
) : Suggester {
    private val words: Array<String>
    private val counts: LongArray
    private val total: Double
    private val next: Map<String, List<Pair<String, Long>>>

    init {
        val sorted = unigrams.distinctBy { it.first }.sortedBy { it.first }
        words = Array(sorted.size) { sorted[it].first }
        counts = LongArray(sorted.size) { sorted[it].second }
        total = counts.sum().coerceAtLeast(1L).toDouble()
        next = bigrams.groupBy({ it.first }, { it.second to it.third })
            .mapValues { (_, v) -> v.sortedByDescending { it.second } }
    }

    val size: Int get() = words.size

    private fun lowerBound(key: String): Int {
        var lo = 0
        var hi = words.size
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (words[mid] < key) lo = mid + 1 else hi = mid
        }
        return lo
    }

    override fun complete(prefix: String, previousWord: String?, limit: Int): List<Candidate> {
        if (prefix.isEmpty() || limit <= 0) return emptyList()
        val bi: Map<String, Long> = previousWord?.let { p -> next[p]?.toMap() }.orEmpty()
        val start = lowerBound(prefix)
        // Top-k by score over the prefix range (small insertion-sorted buffer).
        val best = ArrayList<Pair<Int, Double>>(limit + 1)
        var i = start
        while (i < words.size && words[i].startsWith(prefix)) {
            val w = words[i]
            if (w.length > prefix.length) {
                val b = bi[w]
                val score = if (b != null) 1e12 + b else counts[i].toDouble()
                if (best.size < limit || score > best.last().second) {
                    var pos = best.size
                    while (pos > 0 && best[pos - 1].second < score) pos--
                    best.add(pos, i to score)
                    if (best.size > limit) best.removeAt(best.lastIndex)
                }
            }
            i++
        }
        return best.map { (idx, _) -> Candidate(words[idx], (counts[idx] / total).toFloat(), Candidate.Kind.WORD) }
    }

    override fun nextWords(previousWord: String, limit: Int): List<Candidate> {
        val n = next[previousWord] ?: return emptyList()
        val sum = n.sumOf { it.second }.coerceAtLeast(1L).toFloat()
        return n.take(limit).map { Candidate(it.first, it.second / sum, Candidate.Kind.WORD) }
    }

    companion object {
        /** Parses "word\tcount" lines; malformed lines and '#' comments are skipped. */
        fun parseUnigrams(lines: Sequence<String>): List<Pair<String, Long>> = lines.mapNotNull { line ->
            if (line.isBlank() || line.startsWith("#")) return@mapNotNull null
            val parts = line.split('\t')
            if (parts.size < 2) return@mapNotNull null
            val count = parts[1].trim().toLongOrNull() ?: return@mapNotNull null
            parts[0].trim().takeIf { it.isNotEmpty() }?.let { it to count }
        }.toList()

        /** Parses "w1\tw2\tcount" lines. */
        fun parseBigrams(lines: Sequence<String>): List<Triple<String, String, Long>> = lines.mapNotNull { line ->
            val parts = line.split('\t')
            if (parts.size < 3 || line.startsWith("#")) return@mapNotNull null
            val count = parts[2].trim().toLongOrNull() ?: return@mapNotNull null
            if (parts[0].isEmpty() || parts[1].isEmpty()) null else Triple(parts[0], parts[1], count)
        }.toList()
    }
}

object TextUtil {
    /**
     * The trailing "word" of [textBeforeCursor]: the maximal suffix with no whitespace or
     * common punctuation (Gujarati letters and combining marks are kept together).
     */
    fun currentWord(textBeforeCursor: CharSequence?): String {
        if (textBeforeCursor.isNullOrEmpty()) return ""
        var i = textBeforeCursor.length
        while (i > 0 && !isSeparator(textBeforeCursor[i - 1])) i--
        return textBeforeCursor.substring(i)
    }

    /** The word before the current word (skipping spaces only); null at sentence punctuation/start. */
    fun previousWord(textBeforeCursor: CharSequence?): String? {
        if (textBeforeCursor.isNullOrEmpty()) return null
        var end = textBeforeCursor.length - currentWord(textBeforeCursor).length
        if (end == 0 || !textBeforeCursor[end - 1].isWhitespace()) return null
        while (end > 0 && textBeforeCursor[end - 1].isWhitespace()) end--
        return currentWord(textBeforeCursor.subSequence(0, end)).ifEmpty { null }
    }

    fun isSeparator(c: Char): Boolean =
        c.isWhitespace() || c in ".,;:!?\"'()[]{}<>/\\|-–—…।॥"

    /** Last code point before the cursor (or null). */
    fun lastChar(textBeforeCursor: CharSequence?): Int? {
        if (textBeforeCursor.isNullOrEmpty()) return null
        return Character.codePointBefore(textBeforeCursor, textBeforeCursor.length)
    }

    /**
     * Number of UTF-16 units to delete for one backspace: removes a whole surrogate pair,
     * otherwise a single code unit (so a vowel sign can be removed from a consonant).
     */
    fun backspaceLength(textBeforeCursor: CharSequence?): Int {
        if (textBeforeCursor.isNullOrEmpty()) return 0
        val n = textBeforeCursor.length
        return if (n >= 2 && Character.isLowSurrogate(textBeforeCursor[n - 1]) &&
            Character.isHighSurrogate(textBeforeCursor[n - 2])
        ) 2 else 1
    }
}
