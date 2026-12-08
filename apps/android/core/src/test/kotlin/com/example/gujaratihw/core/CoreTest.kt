package com.example.gujaratihw.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ProbabilitiesTest {
    @Test fun softmaxSumsToOneAndPreservesOrder() {
        val p = Probabilities.softmax(floatArrayOf(1f, 2f, 3f))
        assertEquals(1.0, p.sum().toDouble(), 1e-6)
        assertTrue(p[2] > p[1] && p[1] > p[0])
        assertEquals(0.66524096f, p[2], 1e-6f)
    }

    @Test fun softmaxIsStableForHugeLogits() {
        val p = Probabilities.softmax(floatArrayOf(1000f, 1000f, -1000f))
        assertEquals(0.5f, p[0], 1e-6f)
        assertEquals(0.5f, p[1], 1e-6f)
        assertEquals(0f, p[2], 1e-6f)
        assertTrue(p.none { it.isNaN() })
    }

    @Test fun softmaxEmpty() {
        assertEquals(0, Probabilities.softmax(FloatArray(0)).size)
    }

    @Test fun topKSortedDescendingWithStableTies() {
        val v = floatArrayOf(0.1f, 0.5f, 0.3f, 0.5f, 0.05f, Float.NaN)
        assertArrayEquals(intArrayOf(1, 3, 2), Probabilities.topK(v, 3))
        assertArrayEquals(intArrayOf(1, 3, 2, 0, 4, 5), Probabilities.topK(v, 10))
        assertEquals(0, Probabilities.topK(v, 0).size)
    }

    @Test fun topKMatchesFullSortOnRandomData() {
        val rnd = java.util.Random(42)
        repeat(50) {
            val v = FloatArray(300) { rnd.nextFloat() }
            val expected = v.indices.sortedByDescending { v[it] }.take(8).toIntArray()
            assertArrayEquals(expected, Probabilities.topK(v, 8))
        }
    }

    @Test fun rankMapsLabels() {
        val c = Probabilities.rank(floatArrayOf(0f, 5f, 1f), listOf("ક", "ખ", "ગ"), 2)
        assertEquals(listOf("ખ", "ગ"), c.map { it.text })
    }
}

class RasterGeometryTest {
    private fun st(vararg xy: Float) = Stroke(xy.toList().chunked(2).map { InkPoint(it[0], it[1]) })

    @Test fun wideStrokeFitsBoxAndCentersVertically() {
        val tf = RasterGeometry.fit(listOf(st(10f, 20f, 110f, 70f)))!!
        assertEquals(0.52f, tf.scale, 1e-6f)
        assertEquals(6f, tf.mapX(10f), 1e-5f)
        assertEquals(58f, tf.mapX(110f), 1e-5f)
        // h*scale = 26 -> offset 19
        assertEquals(19f, tf.mapY(20f), 1e-5f)
        assertEquals(45f, tf.mapY(70f), 1e-5f)
    }

    @Test fun tallMultiStroke() {
        val tf = RasterGeometry.fit(listOf(st(0f, 0f, 0f, 200f), st(50f, 100f)))!!
        assertEquals(0.26f, tf.scale, 1e-6f)
        assertEquals(6f, tf.mapY(0f), 1e-5f)
        assertEquals(58f, tf.mapY(200f), 1e-5f)
        // w*scale = 13 -> offset 25.5
        assertEquals(25.5f, tf.mapX(0f), 1e-5f)
        assertEquals(38.5f, tf.mapX(50f), 1e-5f)
    }

    @Test fun singlePointUsesUnitScaleAndCenters() {
        val tf = RasterGeometry.fit(listOf(st(5f, 7f)))!!
        assertEquals(52f, tf.scale, 1e-6f)
        assertEquals(32f, tf.mapX(5f), 1e-6f)
        assertEquals(32f, tf.mapY(7f), 1e-6f)
    }

    @Test fun emptyReturnsNull() {
        assertNull(RasterGeometry.fit(emptyList()))
        assertNull(RasterGeometry.fit(listOf(Stroke(emptyList()))))
        assertTrue(RasterGeometry.normalize(emptyList()).isEmpty())
    }
}

class AutoCommitPolicyTest {
    private val p = AutoCommitPolicy(enabled = true, delayMs = 900)

    @Test fun commitsOnlyAfterPauseWithPendingInk() {
        assertTrue(p.shouldCommitBeforeNewStroke(2, true, 1000, 1900))
        assertFalse(p.shouldCommitBeforeNewStroke(2, true, 1000, 1899))
        assertFalse(p.shouldCommitBeforeNewStroke(0, true, 1000, 5000))
        assertFalse(p.shouldCommitBeforeNewStroke(1, false, 1000, 5000))
        assertFalse(p.copy(enabled = false).shouldCommitBeforeNewStroke(1, true, 0, 5000))
    }
}

class SuggesterTest {
    private val s = WordSuggester(
        WordSuggester.parseUnigrams(
            sequenceOf("# comment", "કમળ\t5", "કર\t10", "bad line", "કરવું\t20", "ખાવું\t50", "ક\t99", "કરી\t15"),
        ),
        WordSuggester.parseBigrams(sequenceOf("હું\tકરી\t7", "હું\tખાવું\t3", "bad")),
    )

    @Test fun prefixRankedByCount() {
        assertEquals(listOf("કરવું", "કરી", "કર", "કમળ"), s.complete("ક", null, 5).map { it.text })
        assertEquals(listOf("કરવું", "કરી"), s.complete("કર", null, 5).map { it.text })
        assertEquals(listOf("કરવું"), s.complete("ક", null, 1).map { it.text })
        assertTrue(s.complete("").isEmpty())
        assertTrue(s.complete("zz").isEmpty())
        assertTrue(NoOpSuggester.complete("ક").isEmpty())
    }

    @Test fun bigramBoostAndNextWords() {
        assertEquals(listOf("કરી", "કરવું"), s.complete("કર", "હું", 5).map { it.text })
        assertEquals(listOf("કરી", "ખાવું"), s.nextWords("હું", 5).map { it.text })
        assertTrue(s.nextWords("નથી").isEmpty())
    }

    @Test fun matchesBruteForceOnRandomVocab() {
        val rnd = java.util.Random(1)
        val alphabet = "કખગઘચછ"
        val vocab = (0 until 3000).map { (1..(1 + rnd.nextInt(4))).map { alphabet[rnd.nextInt(alphabet.length)] }.joinToString("") }
            .distinct().map { it to rnd.nextInt(1_000_000).toLong() }
        val ws = WordSuggester(vocab)
        for (p in listOf("ક", "કખ", "ગઘચ", "છ")) {
            val expected = vocab.filter { it.first.startsWith(p) && it.first.length > p.length }
                .sortedByDescending { it.second }.take(5).map { it.first }
            assertEquals(expected, ws.complete(p, null, 5).map { it.text })
        }
    }

    @Test fun textUtils() {
        assertEquals("કર", TextUtil.currentWord("હું કર"))
        assertEquals("", TextUtil.currentWord("હું "))
        assertEquals("", TextUtil.currentWord(null))
        assertEquals("હું", TextUtil.previousWord("હું  કર"))
        assertEquals("હું", TextUtil.previousWord("તે હું "))
        assertNull(TextUtil.previousWord("હું. "))
        assertNull(TextUtil.previousWord("કર"))
        assertEquals(0x0AE7, TextUtil.lastChar("અ૧"))
        assertEquals(1, TextUtil.backspaceLength("કા"))
        assertEquals(2, TextUtil.backspaceLength("a\uD83D\uDE00"))
        assertEquals(0, TextUtil.backspaceLength(""))
    }
}

class CandidatePostProcessorTest {
    private fun c(vararg t: String) = t.mapIndexed { i, s -> Candidate(s, 1f / (i + 1)) }
    private val pp = CandidatePostProcessor(labels = null)

    @Test fun partnersOf() {
        assertEquals(listOf("૨"), CandidatePostProcessor.partners("ર"))
        assertEquals(listOf("યિ", "ચી"), CandidatePostProcessor.partners("ચિ"))
        assertEquals(listOf("ફિ", "કી"), CandidatePostProcessor.partners("કિ"))
        assertEquals(listOf("ી"), CandidatePostProcessor.partners("િ"))
        assertEquals(listOf("ફ"), CandidatePostProcessor.partners("ક"))
        assertTrue(CandidatePostProcessor.partners("અ").isEmpty())
    }

    @Test fun insertsMissingPartnerAfterSource() {
        assertEquals(listOf("ર", "૨", "ટ", "રે", "રૈ"), pp.process(c("ર", "ટ", "રે"), null).map { it.text })
        // Already present -> unchanged order.
        assertEquals(listOf("ર", "ટ", "૨"), pp.process(c("ર", "ટ", "૨"), null).map { it.text })
        assertEquals(listOf("કિ", "કી", "ફિ", "ફી"), pp.process(c("કિ", "ફિ"), 'અ'.code).map { it.text })
        assertEquals(listOf("ચ", "ય", "ક"), pp.process(c("ચ", "ક"), null, limit = 3).map { it.text })
    }

    @Test fun onlyValidLabels() {
        val p = CandidatePostProcessor(labels = setOf("ચિ", "ચી"))
        assertEquals(listOf("ચિ", "ચી"), p.process(c("ચિ"), null).map { it.text })
    }

    @Test fun digitContextPrefersDigits() {
        assertEquals(listOf("૨", "ર", "ટ"), pp.process(c("ર", "ટ"), '૧'.code).map { it.text })
        assertEquals(listOf("૫", "પ", "મ"), pp.process(c("પ", "મ"), '3'.code).map { it.text })
        // No digit context: model order kept.
        assertEquals(listOf("પ", "૫", "મ"), pp.process(c("પ", "મ"), 'ક'.code).map { it.text })
    }

    @Test fun limitAndEmpty() {
        assertTrue(pp.process(emptyList(), null).isEmpty())
        assertEquals(2, pp.process(c("ર", "પ", "ચ"), null, limit = 2).size)
    }
}
