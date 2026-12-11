package com.example.gujaratihw.ui

import android.content.Intent
import android.widget.Toast
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.example.gujaratihw.Prefs
import com.example.gujaratihw.R
import com.example.gujaratihw.contribute.SampleStore
import com.example.gujaratihw.recognition.Charset
import com.example.gujaratihw.keyboard.HandwritingPadView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Opt-in, local-only recording of labelled handwriting samples (prompts from charset.json). */
@Composable
fun ContributeScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val prefs = remember { Prefs(context) }
    val store = remember { SampleStore(context) }
    val scope = rememberCoroutineScope()

    var optIn by remember { mutableStateOf(prefs.contributeOptIn) }
    var includeTier2 by remember { mutableStateOf(prefs.contributeIncludeTier2) }
    var prompts by remember { mutableStateOf<List<String>>(emptyList()) }
    var index by remember { mutableIntStateOf(0) }
    var saved by remember { mutableIntStateOf(0) }
    var hasInk by remember { mutableStateOf(false) }
    var confirmDelete by remember { mutableStateOf(false) }
    var pad by remember { mutableStateOf<HandwritingPadView?>(null) }

    LaunchedEffect(includeTier2) {
        prompts = withContext(Dispatchers.IO) {
            Charset.load(context).filter { includeTier2 || it.tier == 1 }.map { it.label }.shuffled()
        }
        index = 0
        saved = withContext(Dispatchers.IO) { store.count() }
    }

    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(
            Modifier.safeDrawingPadding().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = onBack) { Text(stringResource(R.string.back)) }
                Text(stringResource(R.string.contribute), style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
            }

            if (!optIn) {
                Card(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text(stringResource(R.string.contribute_consent_title), style = MaterialTheme.typography.titleMedium)
                        Text(stringResource(R.string.contribute_consent_body))
                        Button(onClick = { optIn = true; prefs.contributeOptIn = true }) {
                            Text(stringResource(R.string.contribute_opt_in))
                        }
                    }
                }
                return@Column
            }

            SwitchRow(stringResource(R.string.contribute_tier2), includeTier2) {
                includeTier2 = it; prefs.contributeIncludeTier2 = it
            }

            val prompt = prompts.getOrNull(index % prompts.size.coerceAtLeast(1)) ?: ""
            val promptCd = stringResource(R.string.cd_prompt, prompt)
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                Text(
                    prompt,
                    fontSize = 56.sp,
                    modifier = Modifier.semantics { contentDescription = promptCd },
                )
                Text(
                    stringResource(R.string.contribute_saved_count, saved),
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.weight(1f).padding(start = 16.dp),
                )
            }

            AndroidView(
                factory = { ctx ->
                    HandwritingPadView(ctx).also { v ->
                        v.hint = ctx.getString(R.string.contribute_pad_hint)
                        v.listener = object : HandwritingPadView.Listener {
                            override fun onStrokesChanged(pad: HandwritingPadView, strokes: List<com.example.gujaratihw.core.Stroke>) {
                                hasInk = strokes.isNotEmpty()
                            }
                        }
                        pad = v
                    }
                },
                modifier = Modifier
                    .fillMaxWidth()
                    .widthIn(max = 480.dp)
                    .aspectRatio(1.4f)
                    .align(Alignment.CenterHorizontally),
            )

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                OutlinedButton(onClick = { pad?.clear(); hasInk = false }, modifier = Modifier.weight(1f)) {
                    Text(stringResource(R.string.clear))
                }
                OutlinedButton(onClick = { pad?.clear(); hasInk = false; index++ }, modifier = Modifier.weight(1f)) {
                    Text(stringResource(R.string.skip))
                }
                Button(
                    enabled = hasInk && prompt.isNotEmpty(),
                    onClick = {
                        val p = pad ?: return@Button
                        val strokes = p.strokes
                        val w = p.width
                        val h = p.height
                        scope.launch {
                            saved = withContext(Dispatchers.IO) {
                                store.add(prompt, strokes, w, h)
                                store.count()
                            }
                        }
                        p.clear(); hasInk = false; index++
                    },
                    modifier = Modifier.weight(1f),
                ) { Text(stringResource(R.string.save)) }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                TextButton(onClick = {
                    scope.launch {
                        saved = withContext(Dispatchers.IO) { store.undoLast(); store.count() }
                    }
                }, enabled = saved > 0) { Text(stringResource(R.string.undo_last)) }
                TextButton(onClick = {
                    val intent = store.shareIntent()
                    if (intent == null) {
                        Toast.makeText(context, R.string.nothing_to_export, Toast.LENGTH_SHORT).show()
                    } else {
                        context.startActivity(Intent.createChooser(intent, context.getString(R.string.export)))
                    }
                }, enabled = saved > 0) { Text(stringResource(R.string.export)) }
                TextButton(onClick = { confirmDelete = true }, enabled = saved > 0) {
                    Text(stringResource(R.string.delete_all))
                }
            }
            Text(stringResource(R.string.contribute_local_note), style = MaterialTheme.typography.bodySmall)
        }
    }

    if (confirmDelete) {
        AlertDialog(
            onDismissRequest = { confirmDelete = false },
            title = { Text(stringResource(R.string.delete_all)) },
            text = { Text(stringResource(R.string.delete_all_confirm, saved)) },
            confirmButton = {
                TextButton(onClick = {
                    confirmDelete = false
                    scope.launch { saved = withContext(Dispatchers.IO) { store.deleteAll(); store.count() } }
                }) { Text(stringResource(R.string.delete_all)) }
            },
            dismissButton = { TextButton(onClick = { confirmDelete = false }) { Text(stringResource(R.string.cancel)) } },
        )
    }
}
