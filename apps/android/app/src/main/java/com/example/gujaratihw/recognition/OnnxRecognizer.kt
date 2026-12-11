package com.example.gujaratihw.recognition

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.example.gujaratihw.core.Candidate
import com.example.gujaratihw.core.Probabilities
import com.example.gujaratihw.core.RasterGeometry
import com.example.gujaratihw.core.Stroke
import java.nio.FloatBuffer

/** ONNX Runtime recognizer per MODEL_CONTRACT v1: input `image` [1,1,64,64] -> `logits` [1,N]. */
class OnnxRecognizer(modelBytes: ByteArray, override val labels: List<String>) : Recognizer {
    override val isMock = false

    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(
        modelBytes,
        OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        },
    )
    private val inputName = if ("image" in session.inputNames) "image" else session.inputNames.first()
    private val outputName = if ("logits" in session.outputNames) "logits" else session.outputNames.first()
    private val lock = Any()

    /** One inference on a blank image; throws if the model can't run on this ORT build. */
    fun warmUp() {
        val n = FloatArray(RasterGeometry.SIZE * RasterGeometry.SIZE)
        check(run(n).size == labels.size) { "logits size != labels size" }
    }

    override fun recognize(strokes: List<Stroke>, k: Int): List<Candidate> {
        if (strokes.isEmpty()) return emptyList()
        return Probabilities.rank(run(Rasterizer.rasterize(strokes)), labels, k)
    }

    private fun run(pixels: FloatArray): FloatArray {
        val n = RasterGeometry.SIZE.toLong()
        synchronized(lock) {
            OnnxTensor.createTensor(env, FloatBuffer.wrap(pixels), longArrayOf(1, 1, n, n)).use { input ->
                session.run(mapOf(inputName to input), setOf(outputName)).use { result ->
                    @Suppress("UNCHECKED_CAST")
                    return (result[0].value as Array<FloatArray>)[0]
                }
            }
        }
    }

    override fun close() {
        session.close()
    }
}
