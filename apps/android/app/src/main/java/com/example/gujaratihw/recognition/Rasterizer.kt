package com.example.gujaratihw.recognition

import com.example.gujaratihw.core.ContractRasterizer
import com.example.gujaratihw.core.Stroke

/**
 * Model-input rasterizer (MODEL_CONTRACT v1). Delegates to the pure-Kotlin [ContractRasterizer],
 * a 1:1 port of ml/gujhw/raster.py (analytic distance-ramp AA). android.graphics.Canvas is
 * deliberately not used: Skia's coverage AA differs from the training-time reference at stroke
 * edges, while the port matches it to ~1e-6 and is unit-testable on the JVM.
 */
object Rasterizer {
    fun rasterize(strokes: List<Stroke>): FloatArray = ContractRasterizer.rasterize(strokes)
}
