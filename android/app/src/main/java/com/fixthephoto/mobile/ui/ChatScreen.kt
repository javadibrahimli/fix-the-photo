package com.fixthephoto.mobile.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Send
import androidx.compose.material.icons.outlined.MoreVert
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.IconButton
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.fixthephoto.mobile.R
import com.fixthephoto.mobile.domain.Comparison
import com.fixthephoto.mobile.domain.ComparisonAnswer
import com.fixthephoto.mobile.domain.Delivery
import com.fixthephoto.mobile.domain.ImageVariant
import com.fixthephoto.mobile.domain.Preferences
import com.fixthephoto.mobile.domain.Problem
import com.fixthephoto.mobile.domain.Scan
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull

@Composable
internal fun ChatScreen(
    scan: Scan, settings: Preferences, connected: Boolean, model: StudioViewModel, onSettings: () -> Unit,
) {
    val feed = remember(scan.id) { model.comparisons(scan.id) }
    val comparisons by feed.collectAsStateWithLifecycle(initialValue = emptyList())
    val streaming by model.chat.collectAsStateWithLifecycle()
    val chat = streaming?.takeIf { it.scanId == scan.id }
    val isActive = chat?.active == true
    val elsewhere = streaming?.active == true && !isActive
    val configured = !scan.legacy && settings.hasKey && settings.model.isNotBlank()
    val lazyState = rememberLazyListState()
    val keyboard = LocalSoftwareKeyboardController.current
    var question by rememberSaveable(scan.id) { mutableStateOf("") }
    var followLatest by remember { mutableStateOf(false) }
    val composer = remember { FocusRequester() }
    var deleteId by rememberSaveable(scan.id) { mutableStateOf<Long?>(null) }
    comparisons.firstOrNull { it.id == deleteId }?.let { selected ->
        AlertDialog(
            onDismissRequest = { deleteId = null },
            title = { Text(stringResource(R.string.comparison_delete_title)) },
            text = { Text(stringResource(R.string.comparison_delete_body)) },
            confirmButton = {
                TextButton({ deleteId = null; model.deleteComparison(scan, selected) }) {
                    Text(stringResource(R.string.comparison_delete))
                }
            },
            dismissButton = { TextButton({ deleteId = null }) { Text(stringResource(R.string.cancel)) } },
        )
    }

    LaunchedEffect(comparisons.size) {
        if (followLatest && comparisons.isNotEmpty()) {
            lazyState.animateScrollToItem(comparisons.size)
            followLatest = false
        }
    }

    Box(Modifier.fillMaxSize().imePadding(), contentAlignment = Alignment.TopCenter) {
        Column(Modifier.widthIn(max = 760.dp).fillMaxSize().padding(horizontal = 16.dp)) {
            LazyColumn(
                Modifier.weight(1f).fillMaxWidth(), state = lazyState,
                contentPadding = PaddingValues(vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(18.dp),
            ) {
                item("sources") {
                    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            SourceTile(scan.original, R.string.result_input, Modifier.weight(1f))
                            SourceTile(scan.color, R.string.result_color, Modifier.weight(1f))
                        }
                        Text(stringResource(R.string.baseline), style = MaterialTheme.typography.bodySmall)
                        if (scan.legacy) {
                            Text(stringResource(R.string.legacy_scan), style = MaterialTheme.typography.labelLarge)
                        } else if (configured) {
                            val host = settings.endpoint.toHttpUrlOrNull()?.host ?: settings.endpoint
                            Text(stringResource(R.string.chat_model, settings.model), style = MaterialTheme.typography.labelLarge)
                            Text(stringResource(R.string.chat_privacy, host), style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant)
                        } else {
                            InfoPanel(stringResource(R.string.error_configuration))
                            TextButton(onSettings) { Text(stringResource(R.string.chat_settings)) }
                        }
                    }
                }
                items(comparisons, key = { it.id }) { comparison ->
                    ComparisonCard(
                        comparison, chat, configured && connected && !isActive && !elsewhere,
                        retry = { model.retryAnswer(scan, it) },
                        edit = if (scan.legacy) null else {
                            { question = comparison.question.take(4000); composer.requestFocus() }
                        },
                        delete = { deleteId = comparison.id },
                    )
                }
                if (isActive && chat?.pending?.isEmpty() == true) item("pending") {
                    Waiting(stringResource(R.string.chat_busy))
                }
                if (chat?.problem != null) item("problem") {
                    InfoPanel(stringResource(chat.problem.textRes), error = true)
                }
            }
            if (!scan.legacy) {
                if (elsewhere) Text(stringResource(R.string.chat_busy_elsewhere), style = MaterialTheme.typography.bodySmall)
                if (!connected && chat?.problem == null) InfoPanel(stringResource(R.string.error_offline), Modifier.padding(bottom = 6.dp))
                Row(
                    Modifier.fillMaxWidth().padding(bottom = 10.dp, top = 4.dp),
                    verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    OutlinedTextField(
                        value = question, onValueChange = { question = it.take(4000) }, modifier = Modifier.weight(1f).focusRequester(composer),
                        label = { Text(stringResource(R.string.chat_placeholder)) },
                        supportingText = if (question.length > 3600) {
                            { Text(stringResource(R.string.chat_question_limit, question.length, 4000)) }
                        } else null, minLines = 1, maxLines = 4,
                    )
                    if (isActive) {
                        FilledIconButton(onClick = model::stopReply) {
                            Icon(painterResource(R.drawable.ic_stop), stringResource(R.string.chat_stop))
                        }
                    } else {
                        FilledIconButton(
                            onClick = {
                                if (model.ask(scan, question)) {
                                    followLatest = true
                                    question = ""
                                    keyboard?.hide()
                                }
                            },
                            enabled = configured && connected && !elsewhere && question.isNotBlank(),
                        ) { Icon(Icons.AutoMirrored.Outlined.Send, stringResource(R.string.chat_send)) }
                    }
                }
            }
        }
    }
}

@Composable
private fun SourceTile(file: java.io.File, label: Int, modifier: Modifier = Modifier) {
    Surface(modifier, cardShape, color = MaterialTheme.colorScheme.surfaceContainerLow) {
        Column(Modifier.padding(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Photo(file, null, Modifier.size(58.dp).align(Alignment.CenterHorizontally), ContentScale.Fit)
            Text(stringResource(label), Modifier.align(Alignment.CenterHorizontally),
                style = MaterialTheme.typography.labelMedium)
        }
    }
}

@Composable
private fun ComparisonCard(
    comparison: Comparison, chat: ChatState?, canRetry: Boolean,
    retry: (Long) -> Unit, edit: (() -> Unit)?, delete: () -> Unit,
) {
    var menu by remember(comparison.id) { mutableStateOf(false) }
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(comparison.question, Modifier.semantics { heading() }, style = MaterialTheme.typography.titleLarge)
                comparison.model?.let {
                    Text(it, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            Box {
                IconButton({ menu = true }) {
                    Icon(Icons.Outlined.MoreVert, stringResource(R.string.comparison_actions))
                }
                DropdownMenu(menu, onDismissRequest = { menu = false }) {
                    if (edit != null) DropdownMenuItem(
                        text = { Text(stringResource(R.string.comparison_edit)) },
                        onClick = { menu = false; edit() },
                    )
                    DropdownMenuItem(
                        text = { Text(stringResource(R.string.comparison_delete)) },
                        onClick = { menu = false; delete() },
                    )
                }
            }
        }
        BoxWithConstraints(Modifier.fillMaxWidth()) {
            if (maxWidth >= 545.dp && comparison.answers.size == 2) {
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    comparison.answers.forEach { answer ->
                        AnswerCard(answer, chat, canRetry && comparison.model != null, retry, Modifier.weight(1f))
                    }
                }
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    comparison.answers.forEach { answer ->
                        AnswerCard(answer, chat, canRetry && comparison.model != null, retry, Modifier.fillMaxWidth())
                    }
                }
            }
        }
    }
}

@Composable
private fun AnswerCard(
    answer: ComparisonAnswer, chat: ChatState?, canRetry: Boolean, retry: (Long) -> Unit, modifier: Modifier,
) {
    val original = answer.variant == ImageVariant.Original
    val pending = answer.id in chat?.pending.orEmpty() ||
        (chat?.active == true && answer.delivery == Delivery.Pending && answer.id !in chat.failures)
    val draft = if (answer.delivery == Delivery.Pending) chat?.drafts?.get(answer.id) ?: answer.text else answer.text
    val failure: Problem? = chat?.failures?.get(answer.id)
    val tone = if (original) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.primary
    Surface(
        modifier, cardShape, color = MaterialTheme.colorScheme.surfaceContainerLow,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(stringResource(if (original) R.string.answer_original else R.string.answer_processed),
                color = tone, style = MaterialTheme.typography.titleMedium, modifier = Modifier.semantics { heading() })
            if (draft.isNotBlank()) SelectionContainer { Text(draft, style = MaterialTheme.typography.bodyLarge) }
            if (pending && draft.isBlank()) Waiting(stringResource(R.string.chat_busy))
            if (pending && draft.isNotBlank()) Text(stringResource(R.string.answer_streaming),
                style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (failure != null || (!pending && answer.delivery != Delivery.Complete)) {
                Text(stringResource(failure?.textRes ?: R.string.chat_interrupted),
                    color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium)
            }
            if (canRetry && answer.delivery == Delivery.Interrupted) {
                TextButton({ retry(answer.id) }) { Text(stringResource(R.string.chat_retry)) }
            }
        }
    }
}

@Composable
private fun Waiting(label: String) {
    Row(
        Modifier.padding(vertical = 4.dp).semantics { liveRegion = LiveRegionMode.Polite },
        horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically,
    ) {
        CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
        Text(label, style = MaterialTheme.typography.bodyMedium)
    }
}
