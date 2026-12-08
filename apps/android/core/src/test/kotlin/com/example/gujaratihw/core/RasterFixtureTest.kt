package com.example.gujaratihw.core

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class RasterFixtureTest {

    private fun st(vararg xy: Float) = Stroke(xy.toList().chunked(2).map { InkPoint(it[0], it[1]) })

    @Test fun emptyIsAllZero() {
        val img = ContractRasterizer.rasterize(emptyList())
        assertEquals(64 * 64, img.size)
        assertTrue(img.all { it == 0f })
    }

    @Test fun horizontalLineProfile() {
        val img = ContractRasterizer.rasterize(listOf(st(0f, 0f, 100f, 0f)))
        // Line maps to y=32, x 6..58. Pixel centers at 31.5/32.5 -> d=.5 -> 1; 30.5/33.5 -> .5; else 0.
        assertEquals(1f, img[32 * 64 + 32], 0f)
        assertEquals(1f, img[31 * 64 + 32], 0f)
        assertEquals(0.5f, img[30 * 64 + 32], 1e-4f)
        assertEquals(0.5f, img[33 * 64 + 32], 1e-4f)
        assertEquals(0f, img[29 * 64 + 32], 0f)
        assertEquals(0f, img[34 * 64 + 32], 0f)
        // Round caps.
        assertEquals(1f, img[32 * 64 + 5], 0f)
        assertEquals(0.41886f, img[32 * 64 + 4], 1e-4f) // d = sqrt(1.5² + 0.5²)
        assertEquals(0f, img[32 * 64 + 3], 0f)
        assertEquals(0.41886f, img[32 * 64 + 59], 1e-4f)
        assertEquals(0f, img[32 * 64 + 60], 0f)
    }

    @Test fun singlePointIsCenteredDot() {
        val img = ContractRasterizer.rasterize(listOf(st(5f, 5f)))
        for ((r, c) in listOf(31 to 31, 31 to 32, 32 to 31, 32 to 32)) assertEquals(1f, img[r * 64 + c], 0f)
        assertEquals(img.sum(), ContractRasterizer.rasterize(listOf(st(9f, 9f, 9f, 9f))).sum(), 0f)
    }

    /** Checked-in fixtures generated from ml/gujhw/raster.py (scripts/gen_local_raster_fixtures.py). */
    @Test fun matchesLocalReferenceFixtures() {
        val text = javaClass.classLoader!!.getResource("raster_fixtures_local.json")!!.readText()
        checkFixtures(parseCases(text), "local")
    }

    /** Canonical cross-platform fixtures from ml/ — skipped until shared/raster_fixtures.json exists. */
    @Test fun matchesSharedGoldenFixtures() {
        val root = System.getProperty("gujhw.repoRoot")?.let(::File)
        val f = root?.let { File(it, "shared/raster_fixtures.json") }
        assumeTrue("shared/raster_fixtures.json not present; skipping", f != null && f.exists())
        val cases = parseCases(f!!.readText())
        assumeTrue("no fixture cases parsed", cases.isNotEmpty())
        checkFixtures(cases, "shared")
    }

    private fun checkFixtures(cases: List<Case>, tag: String) {
        assertTrue(cases.isNotEmpty())
        val failures = mutableListOf<String>()
        for (c in cases) {
            val got = ContractRasterizer.rasterize(c.strokes)
            var maxErr = 0f
            var worst = -1
            for (i in got.indices) {
                val d = abs(got[i] - c.image[i])
                if (d > maxErr) { maxErr = d; worst = i }
            }
            println("[$tag] %-22s maxAbsErr=%.2e".format(c.name, maxErr))
            if (maxErr > c.tol) {
                failures += "${c.name}: maxAbsErr=$maxErr at (row ${worst / 64}, col ${worst % 64}) " +
                    "got=${got[worst]} expected=${c.image[worst]}"
            }
        }
        assertTrue("Rasterizer deviates from $tag fixtures:\n" + failures.joinToString("\n"), failures.isEmpty())
    }

    data class Case(val name: String, val strokes: List<Stroke>, val image: FloatArray, val tol: Float = MAX_ABS_ERR)

    companion object {
        /** Reference states ports agree to ~1e-4; allow a little slack for 8-bit-ish rounding. */
        const val MAX_ABS_ERR = 2e-3f

        /**
         * Accepts: [case...] or {"fixtures"|"cases"|"samples": [case...]};
         * case = {"name"?, "strokes": [[[x,y(,t)]|{"x","y"}...]...],
         *         "image"|"pixels"|"raster"|"expected"|"output": 64x64 nested or flat 4096 (0..1 or 0..255)}.
         */
        fun parseCases(text: String): List<Case> {
            val trimmed = text.trimStart()
            var fileTol: Float? = null
            val arr: JSONArray = if (trimmed.startsWith("[")) JSONArray(trimmed) else {
                val o = JSONObject(trimmed)
                if (o.has("tolerance")) fileTol = o.getDouble("tolerance").toFloat()
                o.optJSONArray("fixtures") ?: o.optJSONArray("cases") ?: o.optJSONArray("samples") ?: JSONArray()
            }
            return List(arr.length()) { i ->
                val c = arr.getJSONObject(i)
                val strokesJson = c.getJSONArray("strokes")
                val strokes = List(strokesJson.length()) { s ->
                    val pts = strokesJson.getJSONArray(s)
                    Stroke(List(pts.length()) { p ->
                        when (val pt = pts.get(p)) {
                            is JSONArray -> InkPoint(pt.getDouble(0).toFloat(), pt.getDouble(1).toFloat())
                            is JSONObject -> InkPoint(pt.getDouble("x").toFloat(), pt.getDouble("y").toFloat())
                            else -> error("bad point $pt")
                        }
                    })
                }
                val b64 = c.optString("expected_f32_b64", "")
                if (b64.isNotEmpty()) {
                    // ml/ format: base64 of 4096 little-endian float32, row-major.
                    val buf = java.nio.ByteBuffer.wrap(java.util.Base64.getDecoder().decode(b64))
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    require(buf.remaining() == 64 * 64) { "fixture $i: expected 4096 floats, got ${buf.remaining()}" }
                    val img = FloatArray(64 * 64).also { buf.get(it) }
                    return@List Case(c.optString("name", "case$i"), strokes, img, fileTol ?: MAX_ABS_ERR)
                }
                val key = listOf("image", "pixels", "raster", "expected", "output").first { c.has(it) }
                val flat = ArrayList<Float>(4096)
                fun flatten(a: JSONArray) {
                    for (k in 0 until a.length()) {
                        val v = a.get(k)
                        if (v is JSONArray) flatten(v) else flat += (v as Number).toFloat()
                    }
                }
                flatten(c.getJSONArray(key))
                require(flat.size == 64 * 64) { "fixture $i: expected 4096 pixels, got ${flat.size}" }
                val max = flat.maxOrNull() ?: 0f
                val quantized = max > 1.5f // uint8 fixtures: allow half a quantization step
                Case(
                    c.optString("name", "case$i"), strokes,
                    FloatArray(flat.size) { if (quantized) flat[it] / 255f else flat[it] },
                    if (quantized) 0.5f / 255f + MAX_ABS_ERR else (fileTol ?: MAX_ABS_ERR),
                )
            }
        }
    }
}
