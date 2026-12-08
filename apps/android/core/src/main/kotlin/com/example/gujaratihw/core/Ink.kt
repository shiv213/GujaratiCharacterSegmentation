package com.example.gujaratihw.core

/** A single touch sample. x right, y down, any unit (view pixels on Android). [t] = uptime millis. */
data class InkPoint(val x: Float, val y: Float, val t: Long = 0L)

/** One pen-down .. pen-up trace. */
data class Stroke(val points: List<InkPoint>) {
    val isDot: Boolean
        get() = points.size == 1 || points.all { it.x == points[0].x && it.y == points[0].y }
}

/** A recognition / completion candidate shown in the candidate bar. */
data class Candidate(
    val text: String,
    val score: Float,
    val kind: Kind = Kind.CHARACTER,
) {
    enum class Kind { CHARACTER, WORD }
}
