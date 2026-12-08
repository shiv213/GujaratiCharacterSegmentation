package com.example.gujaratihw.ime

import android.content.Context
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import com.example.gujaratihw.keyboard.HandwritingKeyboardView
import com.example.gujaratihw.keyboard.InputConnectionSink

/** The Gujarati handwriting IME. All recognition runs on-device (ONNX Runtime). */
class GujaratiImeService : InputMethodService() {

    private var keyboard: HandwritingKeyboardView? = null

    private val sink = object : InputConnectionSink({ currentInputConnection }, { currentInputEditorInfo }) {
        override fun switchKeyboard(picker: Boolean) {
            val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
            if (picker) {
                imm.showInputMethodPicker()
                return
            }
            val switched = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                switchToNextInputMethod(false)
            } else {
                @Suppress("DEPRECATION")
                window.window?.attributes?.token?.let { imm.switchToNextInputMethod(it, false) } ?: false
            }
            if (!switched) imm.showInputMethodPicker()
        }

        override val canSwitchKeyboard: Boolean
            get() = true
    }

    override fun onCreateInputView(): View {
        keyboard?.release()
        return HandwritingKeyboardView(this, sink, showSwitchKey = true).also { keyboard = it }
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        keyboard?.onStartInput()
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        keyboard?.onFinishInput()
        super.onFinishInputView(finishingInput)
    }

    /** Never go fullscreen-extract in landscape; the pad needs the space and a visible editor. */
    override fun onEvaluateFullscreenMode(): Boolean = false

    override fun onDestroy() {
        keyboard?.release()
        keyboard = null
        super.onDestroy()
    }
}
