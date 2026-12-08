package com.example.gujaratihw.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.example.gujaratihw.R
import com.example.gujaratihw.core.TextUtil
import com.example.gujaratihw.keyboard.HandwritingKeyboardView
import com.example.gujaratihw.keyboard.InputSink

/** "Try it": the same keyboard view as the IME, writing into a local text buffer. */
@Composable
fun PlaygroundScreen(onBack: () -> Unit) {
    var text by remember { mutableStateOf("") }
    fun appendText(t: String) { text += t }
    val sink = remember {
        object : InputSink {
            override fun commitText(text: String) { appendText(text) }
            override fun deleteBackward() {
                val n = TextUtil.backspaceLength(text)
                text = text.dropLast(n)
            }
            override fun deleteBefore(n: Int) { text = text.dropLast(n.coerceAtMost(text.length)) }
            override fun textBeforeCursor(maxChars: Int): CharSequence = text.takeLast(maxChars)
            override fun performEnter() { text += "\n" }
            override fun switchKeyboard(picker: Boolean) {}
            override val canSwitchKeyboard = false
            override val enterLabel: String? = null
        }
    }
    var keyboard by remember { mutableStateOf<HandwritingKeyboardView?>(null) }
    DisposableEffect(Unit) { onDispose { keyboard?.release() } }

    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(Modifier.safeDrawingPadding()) {
            Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = onBack) { Text(stringResource(R.string.back)) }
                Text(stringResource(R.string.try_it), style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
                TextButton(onClick = { text = "" }) { Text(stringResource(R.string.clear_text)) }
            }
            val outputCd = stringResource(R.string.cd_playground_output)
            OutlinedCard(
                Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .padding(12.dp),
            ) {
                Box(
                    Modifier
                        .fillMaxSize()
                        .verticalScroll(rememberScrollState())
                        .padding(12.dp)
                        .semantics {
                            contentDescription = outputCd
                            liveRegion = LiveRegionMode.Polite
                        },
                ) {
                    Text(
                        if (text.isEmpty()) stringResource(R.string.playground_placeholder) else "$text▏",
                        fontSize = 28.sp,
                        color = if (text.isEmpty()) MaterialTheme.colorScheme.onSurfaceVariant else MaterialTheme.colorScheme.onSurface,
                    )
                }
            }
            AndroidView(
                factory = { ctx ->
                    HandwritingKeyboardView(ctx, sink, showSwitchKey = false).also {
                        keyboard = it
                        it.onStartInput()
                    }
                },
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}
