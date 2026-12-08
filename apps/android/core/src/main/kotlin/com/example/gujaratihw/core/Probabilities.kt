package com.example.gujaratihw.core

import kotlin.math.exp

object Probabilities {
    /** Numerically stable softmax. Empty input -> empty output. */
    fun softmax(logits: FloatArray): FloatArray {
        if (logits.isEmpty()) return FloatArray(0)
        var m = Float.NEGATIVE_INFINITY
        for (v in logits) if (v > m) m = v
        val out = FloatArray(logits.size)
        var sum = 0.0
        for (i in logits.indices) {
            val e = exp((logits[i] - m).toDouble())
            out[i] = e.toFloat()
            sum += e
        }
        for (i in out.indices) out[i] = (out[i] / sum).toFloat()
        return out
    }

    /**
     * Indices of the k largest values, sorted by value descending; ties keep the lower index first.
     * NaN values are ranked last.
     */
    fun topK(values: FloatArray, k: Int): IntArray {
        if (k <= 0 || values.isEmpty()) return IntArray(0)
        val n = minOf(k, values.size)
        fun key(i: Int): Float = values[i].let { if (it.isNaN()) Float.NEGATIVE_INFINITY else it }
        // Partial selection: maintain a small sorted list (k is ~8, N is a few hundred).
        val best = IntArray(n) { -1 }
        var filled = 0
        for (i in values.indices) {
            val v = key(i)
            if (filled == n && v <= key(best[n - 1])) continue
            var pos = if (filled < n) filled else n - 1
            while (pos > 0 && key(best[pos - 1]) < v) {
                best[pos] = best[pos - 1]
                pos--
            }
            best[pos] = i
            if (filled < n) filled++
        }
        return best
    }

    /** Convenience: logits -> top-k (label, probability). */
    fun rank(logits: FloatArray, labels: List<String>, k: Int): List<Candidate> {
        val probs = softmax(logits)
        return topK(probs, k)
            .filter { it < labels.size }
            .map { Candidate(labels[it], probs[it]) }
    }
}
