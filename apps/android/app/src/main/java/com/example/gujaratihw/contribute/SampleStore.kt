package com.example.gujaratihw.contribute

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.core.content.FileProvider
import com.example.gujaratihw.BuildConfig
import com.example.gujaratihw.core.Stroke
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/**
 * Local, opt-in store of labelled handwriting samples for future training.
 * Format (samples.json):
 * {
 *   "format": "gujhw-samples", "version": 1, "contract_version": 1,
 *   "samples": [ { "id", "label", "codepoints": ["U+0A95"], "created_at": ISO-8601 UTC,
 *                  "pad": {"width", "height"}, "strokes": [ [ [x, y, t_ms], ... ], ... ],
 *                  "app_version" } ]
 * }
 * x/y are view pixels (y down); t_ms is relative to the first point of the sample.
 * Nothing is uploaded: the user exports the file through the Android share sheet.
 */
class SampleStore(private val context: Context) {
    private val dir = File(context.filesDir, "samples").apply { mkdirs() }
    val file = File(dir, "samples.json")
    private val lock = Any()

    fun count(): Int = synchronized(lock) { readArray().length() }

    fun add(label: String, strokes: List<Stroke>, padWidth: Int, padHeight: Int) = synchronized(lock) {
        val arr = readArray()
        arr.put(toJson(label, strokes, padWidth, padHeight))
        write(arr)
    }

    /** Removes the most recently saved sample. */
    fun undoLast(): Boolean = synchronized(lock) {
        val arr = readArray()
        if (arr.length() == 0) return false
        arr.remove(arr.length() - 1)
        write(arr)
        true
    }

    fun deleteAll() = synchronized(lock) { file.delete() }

    fun shareIntent(): Intent? {
        if (!file.exists() || count() == 0) return null
        val uri: Uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        return Intent(Intent.ACTION_SEND).apply {
            type = "application/json"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "Gujarati handwriting samples")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }

    private fun readArray(): JSONArray {
        if (!file.exists()) return JSONArray()
        return runCatching { JSONObject(file.readText()).getJSONArray("samples") }.getOrElse { JSONArray() }
    }

    private fun write(samples: JSONArray) {
        val root = JSONObject()
            .put("format", "gujhw-samples")
            .put("version", 1)
            .put("contract_version", 1)
            .put("samples", samples)
        val tmp = File(dir, "samples.json.tmp")
        tmp.writeText(root.toString())
        if (!tmp.renameTo(file)) {
            file.writeText(root.toString())
            tmp.delete()
        }
    }

    companion object {
        fun toJson(label: String, strokes: List<Stroke>, padWidth: Int, padHeight: Int): JSONObject {
            val t0 = strokes.firstOrNull()?.points?.firstOrNull()?.t ?: 0L
            val strokesJson = JSONArray()
            for (s in strokes) {
                val pts = JSONArray()
                for (p in s.points) {
                    pts.put(JSONArray().put(round2(p.x)).put(round2(p.y)).put(p.t - t0))
                }
                strokesJson.put(pts)
            }
            val iso = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
                .apply { timeZone = TimeZone.getTimeZone("UTC") }
                .format(Date())
            return JSONObject()
                .put("id", java.util.UUID.randomUUID().toString())
                .put("label", label)
                .put("codepoints", JSONArray(label.codePoints().toArray().map { "U+%04X".format(it) }))
                .put("created_at", iso)
                .put("pad", JSONObject().put("width", padWidth).put("height", padHeight))
                .put("strokes", strokesJson)
                .put("app_version", BuildConfig.VERSION_NAME)
        }

        private fun round2(v: Float): Double = Math.round(v * 100.0) / 100.0
    }
}
