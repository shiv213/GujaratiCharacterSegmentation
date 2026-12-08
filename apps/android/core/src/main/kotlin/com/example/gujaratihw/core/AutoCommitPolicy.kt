package com.example.gujaratihw.core

/**
 * iOS-handwriting-style auto commit: if the user starts a new stroke after pausing at least
 * [delayMs] since the previous stroke ended, and didn't pick a candidate, the top candidate of
 * the pending character is committed and the pad is cleared before the new stroke begins.
 */
data class AutoCommitPolicy(
    val enabled: Boolean = true,
    val delayMs: Long = DEFAULT_DELAY_MS,
) {
    fun shouldCommitBeforeNewStroke(
        pendingStrokes: Int,
        hasTopCandidate: Boolean,
        lastStrokeEndMs: Long,
        nowMs: Long,
    ): Boolean = enabled &&
        pendingStrokes > 0 &&
        hasTopCandidate &&
        nowMs - lastStrokeEndMs >= delayMs

    companion object {
        const val DEFAULT_DELAY_MS = 900L
        const val MIN_DELAY_MS = 400L
        const val MAX_DELAY_MS = 2000L
    }
}
