package com.example.gujaratihw.core

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Pure-Kotlin port of the reference rasterizer `ml/gujhw/raster.py` (MODEL_CONTRACT v1).
 *
 * Steps 1-4 (bbox / scale / centering) are [RasterGeometry]. Step 5 is analytic anti-aliasing:
 * for each pixel center (i + 0.5, j + 0.5), d = min distance to any stroke segment (a single
 * point is a degenerate segment), value = clamp(r + 0.5 - d, 0, 1) with r = 1.5, i.e. a round-cap,
 * round-join polyline of width 3 with a 1-px linear coverage ramp. Double precision throughout,
 * so it matches the numpy reference to ~1e-6. No android.graphics dependency -> JVM-testable and
 * identical on every device (Skia's AA would differ slightly from the training data).
 *
 * Output: row-major FloatArray(64*64), index = row * 64 + col, 0 = background, 1 = ink.
 */
object ContractRasterizer {

    fun rasterize(strokes: List<Stroke>): FloatArray =
        rasterizePixels(RasterGeometry.normalize(strokes))

    /** Step 5 for strokes already in canvas pixel coordinates. */
    fun rasterizePixels(
        strokesPx: List<Stroke>,
        size: Int = RasterGeometry.SIZE,
        lineWidth: Float = RasterGeometry.LINE_WIDTH,
    ): FloatArray {
        val r = lineWidth / 2.0
        val reach = r + 0.5
        val dmin2 = DoubleArray(size * size) { Double.POSITIVE_INFINITY }

        for (s in strokesPx) {
            val pts = s.points
            if (pts.isEmpty()) continue
            val segs = if (pts.size == 1) 1 else pts.size - 1
            for (k in 0 until segs) {
                val p0 = pts[k]
                val p1 = if (pts.size == 1) pts[0] else pts[k + 1]
                val x0 = p0.x.toDouble()
                val y0 = p0.y.toDouble()
                val x1 = p1.x.toDouble()
                val y1 = p1.y.toDouble()
                val xmin = max(floor(min(x0, x1) - reach - 0.5).toInt(), 0)
                val xmax = min(ceil(max(x0, x1) + reach + 0.5).toInt(), size - 1)
                val ymin = max(floor(min(y0, y1) - reach - 0.5).toInt(), 0)
                val ymax = min(ceil(max(y0, y1) + reach + 0.5).toInt(), size - 1)
                if (xmin > xmax || ymin > ymax) continue
                val dx = x1 - x0
                val dy = y1 - y0
                val l2 = dx * dx + dy * dy
                for (j in ymin..ymax) {
                    val cy = j + 0.5
                    val row = j * size
                    for (i in xmin..xmax) {
                        val cx = i + 0.5
                        val d2 = if (l2 < 1e-12) {
                            (cx - x0) * (cx - x0) + (cy - y0) * (cy - y0)
                        } else {
                            val t = (((cx - x0) * dx + (cy - y0) * dy) / l2).coerceIn(0.0, 1.0)
                            val ex = cx - (x0 + t * dx)
                            val ey = cy - (y0 + t * dy)
                            ex * ex + ey * ey
                        }
                        if (d2 < dmin2[row + i]) dmin2[row + i] = d2
                    }
                }
            }
        }

        val out = FloatArray(size * size)
        for (idx in out.indices) {
            val d2 = dmin2[idx]
            if (d2.isInfinite()) continue
            out[idx] = (r + 0.5 - sqrt(d2)).coerceIn(0.0, 1.0).toFloat()
        }
        return out
    }
}
