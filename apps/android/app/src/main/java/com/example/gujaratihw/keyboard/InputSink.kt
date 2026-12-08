package com.example.gujaratihw.keyboard

import android.view.KeyEvent
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import com.example.gujaratihw.core.TextUtil

/** Where the keyboard sends text. Implemented by the IME (InputConnection) and the playground. */
interface InputSink {
    fun commitText(text: String)
    fun deleteBackward()
    /** Deletes [n] UTF-16 units before the cursor (used to replace the current word). */
    fun deleteBefore(n: Int)
    fun textBeforeCursor(maxChars: Int): CharSequence?
    fun performEnter()
    /** Switch to the next IME; [picker] = show the system IME picker instead. */
    fun switchKeyboard(picker: Boolean)
    val canSwitchKeyboard: Boolean
    /** Label for the enter key, e.g. "Go", "Search"; null = return glyph. */
    val enterLabel: String?
}

/** InputSink backed by an InputConnection supplier (the IME's currentInputConnection). */
abstract class InputConnectionSink(
    private val ic: () -> InputConnection?,
    private val editorInfo: () -> EditorInfo?,
) : InputSink {
    override fun commitText(text: String) {
        ic()?.commitText(text, 1)
    }

    override fun deleteBackward() {
        val conn = ic() ?: return
        val selected = conn.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            conn.commitText("", 1)
            return
        }
        val before = conn.getTextBeforeCursor(2, 0)
        if (before == null) {
            // Editor doesn't expose text: fall back to a key event.
            conn.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_DEL))
            conn.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_DEL))
            return
        }
        val n = TextUtil.backspaceLength(before)
        if (n > 0) conn.deleteSurroundingText(n, 0)
    }

    override fun deleteBefore(n: Int) {
        if (n > 0) ic()?.deleteSurroundingText(n, 0)
    }

    override fun textBeforeCursor(maxChars: Int): CharSequence? = ic()?.getTextBeforeCursor(maxChars, 0)

    private fun action(): Int? {
        val info = editorInfo() ?: return null
        if (info.imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION != 0) return null
        val a = info.imeOptions and EditorInfo.IME_MASK_ACTION
        return if (a == EditorInfo.IME_ACTION_NONE || a == EditorInfo.IME_ACTION_UNSPECIFIED) null else a
    }

    override fun performEnter() {
        val conn = ic() ?: return
        val a = action()
        if (a != null) {
            conn.performEditorAction(a)
        } else {
            conn.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_ENTER))
            conn.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_ENTER))
        }
    }

    override val enterLabel: String?
        get() {
            editorInfo()?.actionLabel?.let { if (it.isNotEmpty()) return it.toString() }
            return when (action()) {
                EditorInfo.IME_ACTION_GO -> "Go"
                EditorInfo.IME_ACTION_SEARCH -> "Search"
                EditorInfo.IME_ACTION_SEND -> "Send"
                EditorInfo.IME_ACTION_NEXT -> "Next"
                EditorInfo.IME_ACTION_DONE -> "Done"
                EditorInfo.IME_ACTION_PREVIOUS -> "Prev"
                else -> null
            }
        }
}
