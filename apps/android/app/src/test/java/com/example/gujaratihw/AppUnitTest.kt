package com.example.gujaratihw

import androidx.test.core.app.ApplicationProvider
import com.example.gujaratihw.contribute.SampleStore
import com.example.gujaratihw.core.InkPoint
import com.example.gujaratihw.core.Stroke
import com.example.gujaratihw.recognition.Charset
import com.example.gujaratihw.recognition.MockRecognizer
import com.example.gujaratihw.recognition.RecognizerFactory
import com.example.gujaratihw.recognition.SuggesterFactory
import com.example.gujaratihw.core.WordSuggester
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class AppUnitTest {
    private val ctx get() = ApplicationProvider.getApplicationContext<android.content.Context>()

    @Test fun parsesLabels() {
        assertEquals(listOf("અ", "ક"), RecognizerFactory.parseLabels("""["અ","ક"]"""))
    }

    @Test fun parsesSharedCharset() {
        val f = generateSequence(File("").absoluteFile) { it.parentFile }
            .map { File(it, "shared/charset.json") }.firstOrNull { it.exists() }
        org.junit.Assume.assumeTrue(f != null)
        val classes = Charset.parse(f!!.readText())
        assertTrue(classes.size > 80)
        assertTrue(classes.any { it.label == "ક" && it.tier == 1 })
    }

    @Test fun recognizerAlwaysUsable() {
        // Under Robolectric the ORT native lib can't load, so this exercises the fallback chain
        // (int8 -> fp32 -> mock). On a device the int8 model loads (see OnnxModelTest for the JVM run).
        val r = RecognizerFactory.get(ctx)
        val c = r.recognize(listOf(Stroke(listOf(InkPoint(0f, 0f), InkPoint(10f, 10f)))), 8)
        assertTrue(c.isNotEmpty() && c.size <= 8)
        assertTrue(r.labels.isNotEmpty())
    }

    @Test fun bundledWordListLoads() {
        org.junit.Assume.assumeTrue(ctx.assets.list("")?.contains(SuggesterFactory.WORDLIST_ASSET) == true)
        val s = SuggesterFactory.get(ctx)
        assertTrue(s is WordSuggester)
        val words = s.complete("ગુજ", null, 5).map { it.text }
        println("complete(ગુજ) = $words; next(હું) = ${s.nextWords("હું", 5).map { it.text }}")
        assertEquals(5, words.size)
        assertTrue(words.all { it.startsWith("ગુજ") })
    }

    @Test fun mockIsDeterministicAndEmptyForNoInk() {
        val m = MockRecognizer(listOf("અ", "આ", "ઇ"))
        assertTrue(m.recognize(emptyList(), 8).isEmpty())
        val s = listOf(Stroke(listOf(InkPoint(0f, 0f))))
        assertEquals(m.recognize(s, 3), m.recognize(s, 3))
    }

    @Test fun sampleStoreRoundTrip() {
        val store = SampleStore(ctx)
        store.deleteAll()
        assertEquals(0, store.count())
        val strokes = listOf(
            Stroke(listOf(InkPoint(1f, 2f, 1000), InkPoint(3.333f, 4f, 1016))),
            Stroke(listOf(InkPoint(5f, 6f, 1200))),
        )
        store.add("ક", strokes, 300, 200)
        store.add("ખ", strokes, 300, 200)
        assertEquals(2, store.count())
        val root = JSONObject(store.file.readText())
        assertEquals("gujhw-samples", root.getString("format"))
        val s0 = root.getJSONArray("samples").getJSONObject(0)
        assertEquals("ક", s0.getString("label"))
        assertEquals("U+0A95", s0.getJSONArray("codepoints").getString(0))
        val p1 = s0.getJSONArray("strokes").getJSONArray(0).getJSONArray(1)
        assertEquals(3.33, p1.getDouble(0), 1e-9)
        assertEquals(16, p1.getLong(2))
        assertTrue(store.undoLast())
        assertEquals(1, store.count())
        store.deleteAll()
        assertFalse(store.undoLast())
    }
}
