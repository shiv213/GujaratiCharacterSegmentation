package com.example.gujaratihw

import android.content.Context
import android.content.SharedPreferences
import com.example.gujaratihw.core.AutoCommitPolicy

/** Settings shared by the IME and the container app (same process, same prefs file). */
class Prefs(context: Context) {
    private val sp: SharedPreferences =
        context.applicationContext.getSharedPreferences("gujhw_settings", Context.MODE_PRIVATE)

    var autoCommit: Boolean
        get() = sp.getBoolean(KEY_AUTO_COMMIT, true)
        set(v) = sp.edit().putBoolean(KEY_AUTO_COMMIT, v).apply()

    var autoCommitDelayMs: Long
        get() = sp.getLong(KEY_AUTO_COMMIT_DELAY, AutoCommitPolicy.DEFAULT_DELAY_MS)
            .coerceIn(AutoCommitPolicy.MIN_DELAY_MS, AutoCommitPolicy.MAX_DELAY_MS)
        set(v) = sp.edit().putLong(KEY_AUTO_COMMIT_DELAY, v).apply()

    var haptics: Boolean
        get() = sp.getBoolean(KEY_HAPTICS, true)
        set(v) = sp.edit().putBoolean(KEY_HAPTICS, v).apply()

    /** Explicit opt-in for recording handwriting samples (local only). */
    var contributeOptIn: Boolean
        get() = sp.getBoolean(KEY_CONTRIBUTE, false)
        set(v) = sp.edit().putBoolean(KEY_CONTRIBUTE, v).apply()

    var contributeIncludeTier2: Boolean
        get() = sp.getBoolean(KEY_TIER2, false)
        set(v) = sp.edit().putBoolean(KEY_TIER2, v).apply()

    fun autoCommitPolicy() = AutoCommitPolicy(autoCommit, autoCommitDelayMs)

    companion object {
        const val KEY_AUTO_COMMIT = "auto_commit"
        const val KEY_AUTO_COMMIT_DELAY = "auto_commit_delay_ms"
        const val KEY_HAPTICS = "haptics"
        const val KEY_CONTRIBUTE = "contribute_opt_in"
        const val KEY_TIER2 = "contribute_tier2"
    }
}
