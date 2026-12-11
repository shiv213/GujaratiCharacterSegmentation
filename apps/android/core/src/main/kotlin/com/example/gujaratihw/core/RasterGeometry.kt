package com.example.gujaratihw.core

import kotlin.math.max

/**
 * Pure math of the rasterization step of shared/MODEL_CONTRACT.md (v1):
 * bounding box over all points, uniform scale into a [BOX]-px box, centered in [SIZE]x[SIZE].
 * Drawing (anti-aliased round-cap polylines, width [LINE_WIDTH]) is platform-specific.
 */
object RasterGeometry {
    const val SIZE = 64
    const val BOX = 52f
    const val LINE_WIDTH = 3f

    data class Transform(
        val minX: Float,
        val minY: Float,
        val scale: Float,
        val offsetX: Float,
        val offsetY: Float,
    ) {
        fun mapX(x: Float): Float = (x - minX) * scale + offsetX
        fun mapY(y: Float): Float = (y - minY) * scale + offsetY
        fun map(p: InkPoint): InkPoint = InkPoint(mapX(p.x), mapY(p.y), p.t)
    }

    /** Returns null if there are no points at all. */
    fun fit(strokes: List<Stroke>, size: Int = SIZE, box: Float = BOX): Transform? {
        var minX = Float.POSITIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        var any = false
        for (s in strokes) for (p in s.points) {
            any = true
            if (p.x < minX) minX = p.x
            if (p.y < minY) minY = p.y
            if (p.x > maxX) maxX = p.x
            if (p.y > maxY) maxY = p.y
        }
        if (!any) return null
        val w = (maxX - minX).toDouble()
        val h = (maxY - minY).toDouble()
        var s = max(w, h)
        if (s < 1e-6) s = 1.0
        val scale = box / s
        val offX = (size - w * scale) / 2.0
        val offY = (size - h * scale) / 2.0
        return Transform(minX, minY, scale.toFloat(), offX.toFloat(), offY.toFloat())
    }

    /** Strokes mapped into the [SIZE]-px canvas space. Empty strokes are dropped. */
    fun normalize(strokes: List<Stroke>): List<Stroke> {
        val tf = fit(strokes) ?: return emptyList()
        return strokes.filter { it.points.isNotEmpty() }.map { st -> Stroke(st.points.map(tf::map)) }
    }
}
