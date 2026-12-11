package com.example.gujaratihw.keyboard

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.StateListDrawable
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.TextView
import com.example.gujaratihw.Prefs
import com.example.gujaratihw.R
import com.example.gujaratihw.core.AutoCommitPolicy
import com.example.gujaratihw.core.CandidatePostProcessor
import com.example.gujaratihw.core.Candidate
import com.example.gujaratihw.core.NoOpSuggester
import com.example.gujaratihw.core.Stroke
import com.example.gujaratihw.core.Suggester
import com.example.gujaratihw.core.TextUtil
import com.example.gujaratihw.recognition.Recognizer
import com.example.gujaratihw.recognition.RecognizerFactory
import com.example.gujaratihw.recognition.SuggesterFactory
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * The full handwriting keyboard: candidate bar, drawing pad (or digits panel) and a bottom key row.
 * Used both by [com.example.gujaratihw.ime.GujaratiImeService] and the in-app playground.
 */
@SuppressLint("ViewConstructor")
class HandwritingKeyboardView(
    context: Context,
    private val sink: InputSink,
    private val showSwitchKey: Boolean = true,
) : LinearLayout(context), HandwritingPadView.Listener {

    private val prefs = Prefs(context)
    private var policy: AutoCommitPolicy = prefs.autoCommitPolicy()
    private var hapticsOn = prefs.haptics
    private val theme = KeyboardTheme.from(context)

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val recognizer: Deferred<Recognizer> =
        scope.async(Dispatchers.IO) { RecognizerFactory.get(context) }
    private var suggester: Suggester = NoOpSuggester
    private var postProcessor = CandidatePostProcessor()
    private var recognizeJob: Job? = null

    // State
    private var inkGeneration = 0
    private var candidates: List<Candidate> = emptyList()
    private var candidatesGeneration = -1
    private var lastStrokeEndMs = 0L
    private var digitsMode = false
    private var recognizerIsMock = false

    // Views
    private val candidateRow = LinearLayout(context).apply {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
    }
    private val candidateScroll = HorizontalScrollView(context).apply {
        isHorizontalScrollBarEnabled = false
        addView(candidateRow, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
    }
    val pad = HandwritingPadView(context).also { it.listener = this }
    private val digitsPanel = buildDigitsPanel()
    private val area = FrameLayout(context)
    private lateinit var modeKey: TextView
    private lateinit var enterKey: TextView
    private lateinit var switchKey: TextView

    init {
        orientation = VERTICAL
        setBackgroundColor(theme.background)
        val p = context.dpi(4f)
        setPadding(p, 0, p, context.dpi(6f))

        addView(candidateScroll, LayoutParams(LayoutParams.MATCH_PARENT, context.dpi(50f)))

        area.addView(pad, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        area.addView(digitsPanel, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        digitsPanel.visibility = GONE
        // ~230dp like the iOS pad, but never more than ~42% of the screen (landscape phones).
        val padHeight = minOf(context.dp(230f), resources.displayMetrics.heightPixels * 0.42f).toInt()
        addView(area, LayoutParams(LayoutParams.MATCH_PARENT, padHeight).apply {
            setMargins(p, 0, p, p * 2)
        })

        addView(buildBottomRow(), LayoutParams(LayoutParams.MATCH_PARENT, context.dpi(48f)))

        scope.launch {
            suggester = withContext(Dispatchers.IO) { SuggesterFactory.get(context) }
            val r = recognizer.await()
            recognizerIsMock = r.isMock
            postProcessor = CandidatePostProcessor(labels = r.labels.toHashSet())
            renderCandidates()
        }
        renderCandidates()
    }

    // ---------------------------------------------------------------- lifecycle

    /** Call when a new editor gets focus (IME onStartInputView). */
    fun onStartInput() {
        policy = prefs.autoCommitPolicy()
        hapticsOn = prefs.haptics
        clearInk()
        setDigitsMode(false)
        updateEnterKey()
        showCompletions()
    }

    /** Call when input finishes; drops any uncommitted ink. */
    fun onFinishInput() {
        clearInk()
    }

    fun release() {
        scope.cancel()
    }

    // ---------------------------------------------------------------- pad callbacks

    override fun onStrokeStart(pad: HandwritingPadView, uptimeMs: Long) {
        val top = topCandidateForCurrentInk()
        if (policy.shouldCommitBeforeNewStroke(pad.strokeCount, top != null, lastStrokeEndMs, uptimeMs)) {
            commitCandidate(top!!, haptic = false)
        }
    }

    override fun onStrokesChanged(pad: HandwritingPadView, strokes: List<Stroke>) {
        inkGeneration++
        lastStrokeEndMs = SystemClock.uptimeMillis()
        if (strokes.isEmpty()) {
            recognizeJob?.cancel()
            showCompletions()
        } else {
            scheduleRecognition(strokes)
        }
    }

    private fun scheduleRecognition(strokes: List<Stroke>) {
        recognizeJob?.cancel()
        val gen = inkGeneration
        recognizeJob = scope.launch {
            delay(RECOGNITION_DEBOUNCE_MS)
            val r = recognizer.await()
            val raw = withContext(Dispatchers.Default) { r.recognize(strokes, MAX_CANDIDATES) }
            if (gen == inkGeneration) {
                val before = sink.textBeforeCursor(64)
                val chars = postProcessor.process(raw, TextUtil.lastChar(before), MAX_CANDIDATES + 2)
                // Then completions of the current word with the top candidate appended.
                val top = chars.firstOrNull()
                val words = if (top == null) emptyList() else
                    suggester.complete(TextUtil.currentWord(before) + top.text, TextUtil.previousWord(before), MAX_COMPLETIONS)
                        .filter { w -> chars.none { it.text == w.text } }
                candidates = chars + words
                candidatesGeneration = gen
                renderCandidates()
            }
        }
    }

    private fun topCandidateForCurrentInk(): Candidate? =
        if (candidatesGeneration == inkGeneration && pad.strokeCount > 0)
            candidates.firstOrNull { it.kind == Candidate.Kind.CHARACTER } else null

    // ---------------------------------------------------------------- actions

    private fun commitCandidate(c: Candidate, haptic: Boolean = true) {
        if (haptic) haptic()
        if (c.kind == Candidate.Kind.WORD) {
            val prefix = TextUtil.currentWord(sink.textBeforeCursor(64))
            sink.deleteBefore(prefix.length)
            sink.commitText(c.text + " ")
        } else {
            sink.commitText(c.text)
        }
        clearInk()
        showCompletions()
    }

    /** Commits the top candidate if there is pending ink. Returns true if something was committed. */
    private fun commitPending(): Boolean {
        if (pad.strokeCount == 0) return false
        val top = topCandidateForCurrentInk()
        if (top != null) {
            commitCandidate(top, haptic = false)
        } else {
            clearInk() // recognition not done yet; drop ink rather than commit garbage
        }
        return top != null
    }

    private fun clearInk() {
        recognizeJob?.cancel()
        pad.clear()
        inkGeneration++
        candidates = emptyList()
        candidatesGeneration = -1
        renderCandidates()
    }

    /** No pending ink: completions of the current word, or next-word predictions after a space. */
    private fun showCompletions() {
        val before = sink.textBeforeCursor(64)
        val word = TextUtil.currentWord(before)
        val prev = TextUtil.previousWord(before)
        candidates = if (word.isEmpty()) {
            prev?.let { suggester.nextWords(it, MAX_COMPLETIONS) }.orEmpty()
        } else {
            suggester.complete(word, prev, MAX_COMPLETIONS)
        }
        candidatesGeneration = -1
        renderCandidates()
    }

    private fun onDelete() {
        if (pad.strokeCount > 0) {
            pad.undoStroke() // triggers onStrokesChanged
        } else {
            sink.deleteBackward()
            showCompletions()
        }
    }

    private fun onSpace() {
        commitPending()
        sink.commitText(" ")
        showCompletions()
    }

    private fun onEnter() {
        commitPending()
        sink.performEnter()
        showCompletions()
    }

    private fun setDigitsMode(on: Boolean) {
        digitsMode = on
        pad.visibility = if (on) GONE else VISIBLE
        digitsPanel.visibility = if (on) VISIBLE else GONE
        if (::modeKey.isInitialized) {
            modeKey.text = if (on) "ગુ" else "123"
            modeKey.contentDescription = context.getString(if (on) R.string.cd_mode_handwriting else R.string.cd_mode_digits)
        }
    }

    fun updateEnterKey() {
        if (!::enterKey.isInitialized) return
        val label = sink.enterLabel
        enterKey.text = label ?: "⏎"
        enterKey.setTextSize(TypedValue.COMPLEX_UNIT_SP, if (label == null) 22f else 15f)
        enterKey.contentDescription = label ?: context.getString(R.string.cd_enter)
        switchKey.visibility = if (showSwitchKey && sink.canSwitchKeyboard) VISIBLE else GONE
    }

    private fun haptic() {
        if (hapticsOn) performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
    }

    // ---------------------------------------------------------------- candidate bar

    private fun renderCandidates() {
        candidateRow.removeAllViews()
        if (candidates.isEmpty()) {
            val msg = when {
                recognizerIsMock -> context.getString(R.string.mock_recognizer_notice)
                else -> ""
            }
            candidateRow.addView(TextView(context).apply {
                text = msg
                setTextColor(theme.secondaryText)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                setPadding(context.dpi(12f), 0, 0, 0)
                gravity = Gravity.CENTER_VERTICAL
            }, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT))
            return
        }
        val autoTarget = topCandidateForCurrentInk()
        candidates.forEachIndexed { i, c ->
            val tv = TextView(context).apply {
                text = c.text
                gravity = Gravity.CENTER
                minWidth = context.dpi(52f)
                setPadding(context.dpi(12f), 0, context.dpi(12f), 0)
                setTextColor(theme.text)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, if (c.kind == Candidate.Kind.WORD) 19f else 26f)
                if (c === autoTarget) {
                    setTypeface(typeface, Typeface.BOLD)
                    background = rounded(theme.key, theme.keyPressed)
                } else {
                    background = rounded(0, theme.keyPressed)
                }
                contentDescription = context.getString(R.string.cd_candidate, c.text, i + 1, candidates.size)
                setOnClickListener { commitCandidate(c) }
            }
            val lp = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT)
            lp.setMargins(context.dpi(2f), context.dpi(5f), context.dpi(2f), context.dpi(5f))
            candidateRow.addView(tv, lp)
        }
        candidateScroll.scrollTo(0, 0)
    }

    // ---------------------------------------------------------------- keys

    private fun rounded(color: Int, pressed: Int): StateListDrawable {
        val r = context.dp(7f)
        fun shape(c: Int) = GradientDrawable().apply { cornerRadius = r; setColor(c) }
        return StateListDrawable().apply {
            addState(intArrayOf(android.R.attr.state_pressed), shape(pressed))
            addState(intArrayOf(), shape(color))
        }
    }

    private fun key(label: String, cd: String, special: Boolean, sizeSp: Float = 18f, onClick: () -> Unit): TextView =
        TextView(context).apply {
            text = label
            gravity = Gravity.CENTER
            setTextColor(theme.text)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, sizeSp)
            background = rounded(if (special) theme.specialKey else theme.key, theme.keyPressed)
            contentDescription = cd
            isClickable = true
            isFocusable = true
            setOnClickListener {
                haptic()
                onClick()
            }
        }

    private fun LinearLayout.addKey(v: View, weight: Float) {
        val m = context.dpi(3f)
        addView(v, LayoutParams(0, LayoutParams.MATCH_PARENT, weight).apply { setMargins(m, m, m, m) })
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun buildBottomRow(): LinearLayout = LinearLayout(context).apply {
        orientation = HORIZONTAL
        modeKey = key("123", context.getString(R.string.cd_mode_digits), special = true, sizeSp = 16f) {
            commitPending()
            setDigitsMode(!digitsMode)
        }
        addKey(modeKey, 1.3f)

        switchKey = key("🌐", context.getString(R.string.cd_switch), special = true) {
            commitPending()
            sink.switchKeyboard(picker = false)
        }.apply {
            setOnLongClickListener {
                haptic()
                sink.switchKeyboard(picker = true)
                true
            }
        }
        addKey(switchKey, 1.1f)

        addKey(key("space", context.getString(R.string.cd_space), special = false, sizeSp = 15f) { onSpace() }, 3.6f)

        addKey(key("✕", context.getString(R.string.cd_clear), special = true) { clearInk(); showCompletions() }, 1.1f)

        val deleteKey = key("⌫", context.getString(R.string.cd_delete), special = true, sizeSp = 20f) {}
        deleteKey.setOnClickListener(null)
        deleteKey.setOnTouchListener(RepeatTouchListener {
            haptic()
            onDelete()
        })
        addKey(deleteKey, 1.3f)

        enterKey = key("⏎", context.getString(R.string.cd_enter), special = true, sizeSp = 22f) { onEnter() }
        addKey(enterKey, 1.6f)
        updateEnterKey()
    }

    private fun buildDigitsPanel(): LinearLayout = LinearLayout(context).apply {
        orientation = VERTICAL
        for (row in DIGIT_ROWS) {
            val r = LinearLayout(context).apply { orientation = HORIZONTAL }
            for (k in row) {
                r.addKey(key(k, k, special = false, sizeSp = 20f) {
                    sink.commitText(k)
                    showCompletions()
                }, 1f)
            }
            addView(r, LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f))
        }
    }

    /** Fires on down, then repeats while held (delete key). */
    private class RepeatTouchListener(private val action: () -> Unit) : OnTouchListener {
        private val handler = Handler(Looper.getMainLooper())
        private val repeater = object : Runnable {
            override fun run() {
                action()
                handler.postDelayed(this, REPEAT_INTERVAL_MS)
            }
        }

        @SuppressLint("ClickableViewAccessibility")
        override fun onTouch(v: View, event: MotionEvent): Boolean {
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    v.isPressed = true
                    action()
                    handler.postDelayed(repeater, REPEAT_START_MS)
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    v.isPressed = false
                    handler.removeCallbacks(repeater)
                    if (event.actionMasked == MotionEvent.ACTION_UP) v.performClick()
                }
            }
            return true
        }
    }

    companion object {
        const val RECOGNITION_DEBOUNCE_MS = 60L
        const val MAX_CANDIDATES = 8
        const val MAX_COMPLETIONS = 5
        const val REPEAT_START_MS = 400L
        const val REPEAT_INTERVAL_MS = 60L

        val DIGIT_ROWS = listOf(
            listOf("૧", "૨", "૩", "૪", "૫", "૬", "૭", "૮", "૯", "૦"),
            listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"),
            listOf("।", ",", ".", "?", "!", "'", "\"", "-", ":", "₹"),
            listOf("(", ")", "/", "@", "#", "%", "+", "=", "ઃ", "ૐ"),
        )
    }
}
