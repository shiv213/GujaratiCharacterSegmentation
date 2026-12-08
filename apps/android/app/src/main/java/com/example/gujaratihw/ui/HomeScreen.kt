package com.example.gujaratihw.ui

import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.view.inputmethod.InputMethodManager
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.LifecycleResumeEffect
import com.example.gujaratihw.Prefs
import com.example.gujaratihw.R
import com.example.gujaratihw.core.AutoCommitPolicy
import com.example.gujaratihw.recognition.RecognizerFactory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private fun isEnabled(context: Context): Boolean {
    val imm = context.getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
    return imm.enabledInputMethodList.any { it.packageName == context.packageName }
}

private fun isSelected(context: Context): Boolean {
    val current = Settings.Secure.getString(context.contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD) ?: return false
    return current.startsWith(context.packageName + "/")
}

@Composable
fun HomeScreen(onNavigate: (Screen) -> Unit) {
    val context = LocalContext.current
    val prefs = remember { Prefs(context) }
    var enabled by remember { mutableStateOf(isEnabled(context)) }
    var selected by remember { mutableStateOf(isSelected(context)) }
    var modelInfo by remember { mutableStateOf("…") }

    LifecycleResumeEffect(Unit) {
        enabled = isEnabled(context)
        selected = isSelected(context)
        onPauseOrDispose { }
    }
    LaunchedEffect(Unit) {
        modelInfo = withContext(Dispatchers.IO) {
            val r = RecognizerFactory.get(context)
            if (r.isMock) context.getString(R.string.model_mock)
            else context.getString(R.string.model_onnx) + " (${RecognizerFactory.loadedModel})" + metaSummary(context)
        }
    }

    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(
            Modifier
                .safeDrawingPadding()
                .verticalScroll(rememberScrollState())
                .padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Text(stringResource(R.string.app_name), style = MaterialTheme.typography.headlineMedium)
            Text(stringResource(R.string.home_intro), style = MaterialTheme.typography.bodyMedium)

            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(stringResource(R.string.setup_title), style = MaterialTheme.typography.titleMedium)
                    StepRow(1, stringResource(R.string.step_enable), enabled)
                    Button(
                        onClick = { context.startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS)) },
                        modifier = Modifier.fillMaxWidth(),
                    ) { Text(stringResource(R.string.open_ime_settings)) }
                    StepRow(2, stringResource(R.string.step_select), selected)
                    Button(
                        onClick = {
                            (context.getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager)
                                .showInputMethodPicker()
                        },
                        enabled = enabled,
                        modifier = Modifier.fillMaxWidth(),
                    ) { Text(stringResource(R.string.open_ime_picker)) }
                    Text(stringResource(R.string.privacy_note), style = MaterialTheme.typography.bodySmall)
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                FilledTonalButton(onClick = { onNavigate(Screen.Playground) }, modifier = Modifier.weight(1f)) {
                    Text(stringResource(R.string.try_it))
                }
                OutlinedButton(onClick = { onNavigate(Screen.Contribute) }, modifier = Modifier.weight(1f)) {
                    Text(stringResource(R.string.contribute))
                }
            }

            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(stringResource(R.string.settings_title), style = MaterialTheme.typography.titleMedium)
                    var autoCommit by remember { mutableStateOf(prefs.autoCommit) }
                    var delay by remember { mutableFloatStateOf(prefs.autoCommitDelayMs.toFloat()) }
                    var haptics by remember { mutableStateOf(prefs.haptics) }
                    SwitchRow(stringResource(R.string.setting_auto_commit), autoCommit) {
                        autoCommit = it; prefs.autoCommit = it
                    }
                    Text(
                        stringResource(R.string.setting_delay, delay.toLong()),
                        style = MaterialTheme.typography.bodySmall,
                    )
                    val delayCd = stringResource(R.string.setting_delay, delay.toLong())
                    Slider(
                        value = delay,
                        onValueChange = { delay = it },
                        onValueChangeFinished = { prefs.autoCommitDelayMs = delay.toLong() },
                        valueRange = AutoCommitPolicy.MIN_DELAY_MS.toFloat()..AutoCommitPolicy.MAX_DELAY_MS.toFloat(),
                        steps = 15,
                        enabled = autoCommit,
                        modifier = Modifier.semantics { contentDescription = delayCd },
                    )
                    SwitchRow(stringResource(R.string.setting_haptics), haptics) {
                        haptics = it; prefs.haptics = it
                    }
                }
            }

            Text(modelInfo, style = MaterialTheme.typography.bodySmall)
        }
    }
}

private fun metaSummary(context: Context): String = runCatching {
    val o = org.json.JSONObject(context.assets.open("meta.json").bufferedReader().readText())
    val n = o.optInt("num_classes", -1)
    val top1 = o.optDouble("val_top1", Double.NaN)
    buildString {
        if (n > 0) append(" · $n classes")
        if (!top1.isNaN()) append(" · val top-1 %.1f%%".format(if (top1 <= 1.0) top1 * 100 else top1))
    }
}.getOrDefault("")

@Composable
private fun StepRow(n: Int, label: String, done: Boolean) {
    val status = stringResource(if (done) R.string.status_done else R.string.status_todo)
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier.semantics(mergeDescendants = true) { contentDescription = "$n. $label: $status" },
    ) {
        Text(if (done) "✓" else "$n", style = MaterialTheme.typography.titleMedium,
            color = if (done) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface)
        Spacer(Modifier.width(12.dp))
        Text(label, style = MaterialTheme.typography.bodyLarge)
    }
}

@Composable
fun SwitchRow(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
        Text(label, Modifier.weight(1f))
        Switch(
            checked = checked,
            onCheckedChange = onChange,
            modifier = Modifier.semantics { contentDescription = label },
        )
    }
}
