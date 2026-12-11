package com.example.gujaratihw.recognition

import android.content.Context
import android.util.Log
import com.example.gujaratihw.core.Candidate
import com.example.gujaratihw.core.Stroke
import org.json.JSONArray
import org.json.JSONObject

interface Recognizer : AutoCloseable {
    /** True when this is the placeholder (no model asset shipped). */
    val isMock: Boolean

    /** Model label set (for post-processing partner validation). */
    val labels: List<String>

    /** Blocking; call off the main thread. */
    fun recognize(strokes: List<Stroke>, k: Int = 8): List<Candidate>

    override fun close() {}
}

/**
 * Used when assets/gujarati_hw.onnx is missing. Returns deterministic pseudo-candidates drawn
 * from charset.json tier 1 so the UI flow (candidate bar, auto-commit) can be exercised.
 */
class MockRecognizer(override val labels: List<String>) : Recognizer {
    override val isMock = true

    override fun recognize(strokes: List<Stroke>, k: Int): List<Candidate> {
        if (strokes.isEmpty() || labels.isEmpty()) return emptyList()
        val n = strokes.sumOf { it.points.size }
        val seed = strokes.size * 7919 + n * 31
        return (0 until minOf(k, labels.size)).map { i ->
            Candidate(labels[(seed + i * 13).mod(labels.size)], 1f / (i + 2))
        }
    }
}

object RecognizerFactory {
    private const val TAG = "RecognizerFactory"
    /** Tried in order; the first that loads and survives a warm-up run wins. */
    val MODEL_ASSETS = listOf("gujarati_hw.int8.onnx", "gujarati_hw.onnx")
    const val LABELS_ASSET = "labels.json"
    const val CHARSET_ASSET = "charset.json"

    @Volatile private var shared: Recognizer? = null

    /** Process-wide recognizer (IME and container app share it). */
    fun get(context: Context): Recognizer =
        shared ?: synchronized(this) { shared ?: create(context.applicationContext).also { shared = it } }

    /** Name of the loaded model asset, or null for the mock. */
    @Volatile var loadedModel: String? = null
        private set

    private fun create(context: Context): Recognizer {
        val assets = context.assets.list("")?.toSet().orEmpty()
        if (LABELS_ASSET in assets) {
            val labels = runCatching {
                parseLabels(context.assets.open(LABELS_ASSET).bufferedReader().readText())
            }.getOrNull()
            for (name in MODEL_ASSETS) {
                if (labels == null || name !in assets) continue
                try {
                    val bytes = context.assets.open(name).use { it.readBytes() }
                    val r = OnnxRecognizer(bytes, labels)
                    r.warmUp() // fails fast if e.g. a quantized op is unsupported on this build
                    loadedModel = name
                    Log.i(TAG, "Loaded $name (${labels.size} labels)")
                    return r
                } catch (t: Throwable) {
                    Log.e(TAG, "Failed to load $name, trying next", t)
                }
            }
        }
        Log.w(TAG, "No usable ONNX model in assets; using MockRecognizer")
        return MockRecognizer(Charset.load(context).filter { it.tier == 1 }.map { it.label })
    }

    fun parseLabels(json: String): List<String> {
        val arr = JSONArray(json)
        return List(arr.length()) { arr.getString(it) }
    }
}

/** Entry of shared/charset.json. */
data class CharClass(val label: String, val group: String, val tier: Int)

object Charset {
    @Volatile private var cache: List<CharClass>? = null

    fun load(context: Context): List<CharClass> = cache ?: synchronized(this) {
        cache ?: runCatching {
            parse(context.assets.open(RecognizerFactory.CHARSET_ASSET).bufferedReader().readText())
        }.getOrElse { FALLBACK }.also { cache = it }
    }

    fun parse(json: String): List<CharClass> {
        val classes = JSONObject(json).getJSONArray("classes")
        return List(classes.length()) {
            val o = classes.getJSONObject(it)
            CharClass(o.getString("label"), o.optString("group"), o.optInt("tier", 1))
        }
    }

    private val FALLBACK = "અઆઇઈઉઊએઐઓઔકખગઘચછજઝટઠડઢણતથદધનપફબભમયરલવશષસહળ"
        .map { CharClass(it.toString(), "fallback", 1) }
}
