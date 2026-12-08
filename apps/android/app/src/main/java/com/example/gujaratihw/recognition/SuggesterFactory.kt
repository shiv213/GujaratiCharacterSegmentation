package com.example.gujaratihw.recognition

import android.content.Context
import android.util.Log
import com.example.gujaratihw.core.NoOpSuggester
import com.example.gujaratihw.core.Suggester
import com.example.gujaratihw.core.WordSuggester

/**
 * Word completion source: assets/gu_freq.tsv (top-40k of data/wordlist/gu_freq.tsv) and optional
 * assets/gu_bigrams.tsv (trimmed by the Gradle syncModel task). Falls back to the no-op stub.
 */
object SuggesterFactory {
    const val WORDLIST_ASSET = "gu_freq.tsv"
    const val BIGRAMS_ASSET = "gu_bigrams.tsv"

    @Volatile private var shared: Suggester? = null

    fun get(context: Context): Suggester = shared ?: synchronized(this) {
        shared ?: load(context.applicationContext).also { shared = it }
    }

    private fun load(context: Context): Suggester = runCatching {
        val t0 = System.nanoTime()
        val uni = context.assets.open(WORDLIST_ASSET).bufferedReader().useLines { WordSuggester.parseUnigrams(it) }
        val bi = runCatching {
            context.assets.open(BIGRAMS_ASSET).bufferedReader().useLines { WordSuggester.parseBigrams(it) }
        }.getOrDefault(emptyList())
        WordSuggester(uni, bi).also {
            Log.i("SuggesterFactory", "Loaded ${it.size} words, ${bi.size} bigrams in ${(System.nanoTime() - t0) / 1_000_000} ms")
        }
    }.getOrDefault(NoOpSuggester)
}
