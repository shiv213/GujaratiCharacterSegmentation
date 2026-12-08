package com.example.gujaratihw.keyboard

import android.content.Context
import android.content.res.Configuration
import android.util.TypedValue

/** Colors for the View-based keyboard (works inside InputMethodService without Compose). */
data class KeyboardTheme(
    val background: Int,
    val pad: Int,
    val padHint: Int,
    val padGuide: Int,
    val ink: Int,
    val key: Int,
    val specialKey: Int,
    val keyPressed: Int,
    val text: Int,
    val secondaryText: Int,
    val accent: Int,
) {
    companion object {
        fun isDark(context: Context): Boolean =
            (context.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
                Configuration.UI_MODE_NIGHT_YES

        fun from(context: Context): KeyboardTheme = if (isDark(context)) DARK else LIGHT

        val LIGHT = KeyboardTheme(
            background = 0xFFD2D5DB.toInt(),
            pad = 0xFFFFFFFF.toInt(),
            padHint = 0xFF9AA0A6.toInt(),
            padGuide = 0xFFE8EAED.toInt(),
            ink = 0xFF111111.toInt(),
            key = 0xFFFFFFFF.toInt(),
            specialKey = 0xFFAEB3BE.toInt(),
            keyPressed = 0xFF8E949F.toInt(),
            text = 0xFF000000.toInt(),
            secondaryText = 0xFF5F6368.toInt(),
            accent = 0xFF0A66D8.toInt(),
        )

        val DARK = KeyboardTheme(
            background = 0xFF1C1C1E.toInt(),
            pad = 0xFF2C2C2E.toInt(),
            padHint = 0xFF8E8E93.toInt(),
            padGuide = 0xFF3A3A3C.toInt(),
            ink = 0xFFF2F2F7.toInt(),
            key = 0xFF4A4A4E.toInt(),
            specialKey = 0xFF333336.toInt(),
            keyPressed = 0xFF6A6A70.toInt(),
            text = 0xFFFFFFFF.toInt(),
            secondaryText = 0xFFAEAEB2.toInt(),
            accent = 0xFF4DA3FF.toInt(),
        )
    }
}

fun Context.dp(v: Float): Float =
    TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics)

fun Context.dpi(v: Float): Int = dp(v).toInt()
