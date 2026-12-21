@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package com.fixthephoto.mobile.ui

import com.fixthephoto.mobile.domain.RunMode

import androidx.activity.compose.BackHandler
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowForward
import androidx.compose.material.icons.outlined.MoreVert
import androidx.compose.material.icons.outlined.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.fixthephoto.mobile.R
import com.fixthephoto.mobile.domain.Decision
import com.fixthephoto.mobile.domain.Scan
import com.fixthephoto.mobile.domain.Stage
import com.fixthephoto.mobile.domain.Step
import com.fixthephoto.mobile.domain.totalProcessingNanos
import java.text.DateFormat
import java.util.Date

@Composable
internal fun OnboardingScreen(start: () -> Unit) {
    ScreenBody(Modifier.verticalScroll(rememberScrollState()).padding(top = 20.dp)) {
        DocumentPanel(Modifier.fillMaxWidth().heightIn(min = 174.dp).aspectRatio(1.85f))
        Text(stringResource(R.string.onboarding_title), Modifier.semantics { heading() }, style = MaterialTheme.typography.displaySmall)
        Text(stringResource(R.string.onboarding_body), style = MaterialTheme.typography.bodyLarge)
        Text(stringResource(R.string.onboarding_privacy), style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        Button(start, Modifier.fillMaxWidth().heightIn(min = 52.dp)) { Text(stringResource(R.string.continue_label)) }
    }
}

@Composable
private fun DocumentPanel(modifier: Modifier) {
    Surface(modifier, cardShape, color = Color(0xFF201940)) {
        Box(Modifier.lensTexture(), contentAlignment = Alignment.Center) {
            FramingGuide(Modifier.fillMaxSize().padding(horizontal = 30.dp, vertical = 24.dp), lightTrace.copy(alpha = 0.8f))
            Surface(
                Modifier.graphicsLayer { rotationZ = -13f; translationX = -28.dp.toPx() }.size(86.dp, 108.dp),
                RoundedStep, color = Color(0x772A2056), contentColor = Color(0xFFD8CCFF),
                border = BorderStroke(1.dp, Color(0xFFA99CDE)),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(painterResource(R.drawable.ic_document), null, Modifier.size(37.dp))
                }
            }
            Surface(
                Modifier.graphicsLayer { rotationZ = 9f; translationX = 29.dp.toPx() }.size(86.dp, 108.dp),
                RoundedStep, color = Color(0xFFEDE6FF), contentColor = Color(0xFF3D2B80),
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Icon(painterResource(R.drawable.ic_scan), null, Modifier.size(40.dp))
                }
            }
        }
    }
}

@Composable
internal fun HomeScreen(
    mode: RunMode, changeMode: () -> Unit,
    latest: Scan?, onCamera: () -> Unit, onGallery: () -> Unit,
    onScan: (String) -> Unit, onHistory: () -> Unit, onSample: (Int) -> Unit,
) {
    ScreenBody(Modifier.verticalScroll(rememberScrollState())) {
        Heading(stringResource(R.string.home_title), stringResource(R.string.home_body))
        Surface(onClick = changeMode, modifier = Modifier.fillMaxWidth(), shape = cardShape) {
            Row(Modifier.lensTexture().padding(14.dp), verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Surface(shape = MaterialTheme.shapes.large) {
                    androidx.compose.foundation.Image(painterResource(R.drawable.scan_crystal), null, Modifier.size(84.dp))
                }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(stringResource(R.string.run_mode), color = lightTrace, style = MaterialTheme.typography.labelMedium)
                    Text(stringResource(mode.label), color = androidx.compose.ui.graphics.Color.White,
                        style = MaterialTheme.typography.headlineSmall)
                    Text(stringResource(R.string.mode_change) + "  →", color = lightTrace,
                        style = MaterialTheme.typography.labelLarge)
                }
            }
        }
        Button(onCamera, Modifier.fillMaxWidth().heightIn(min = 52.dp)) {
            Icon(painterResource(R.drawable.ic_camera), null, Modifier.padding(end = 8.dp).size(21.dp))
            Text(stringResource(R.string.capture))
        }
        OutlinedButton(onGallery, Modifier.fillMaxWidth().heightIn(min = 50.dp)) {
            Icon(painterResource(R.drawable.ic_gallery), null, Modifier.padding(end = 8.dp).size(21.dp))
            Text(stringResource(R.string.pick))
        }
        SampleGallery(onSample)
        if (latest != null) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Text(stringResource(R.string.recent), Modifier.weight(1f).semantics { heading() }, style = MaterialTheme.typography.titleLarge)
                TextButton(onHistory) { Text(stringResource(R.string.all_history)) }
            }
            HistoryCard(latest) { onScan(latest.id) }
        }
    }
}

@Composable
internal fun HistoryScreen(history: List<Scan>?, onScan: (String) -> Unit, onHome: () -> Unit) {
    when {
        history == null -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) { CircularProgressIndicator() }
        history.isEmpty() -> ScreenBody(Modifier.verticalScroll(rememberScrollState())) {
            Icon(painterResource(R.drawable.ic_history), null, Modifier.size(42.dp), tint = MaterialTheme.colorScheme.primary)
            Heading(stringResource(R.string.history_empty_title), stringResource(R.string.history_empty_body))
            Button(onHome) { Text(stringResource(R.string.home)) }
        }
        else -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
            LazyColumn(
                modifier = Modifier.fillMaxSize(),
                contentPadding = PaddingValues(vertical = 12.dp),
            ) {
                items(history, key = { it.id }) { scan ->
                    ScreenBody(Modifier.padding(vertical = 0.dp)) {
                        HistoryCard(scan) { onScan(scan.id) }
                    }
                }
            }
        }
    }
}

@Composable
private fun HistoryCard(scan: Scan, open: () -> Unit) {
    val configuration = androidx.compose.ui.platform.LocalConfiguration.current
    val date = remember(scan.createdAt, configuration) {
        DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT, configuration.locales[0]).format(Date(scan.createdAt))
    }
    Surface(onClick = open, modifier = Modifier.fillMaxWidth(), shape = cardShape, color = MaterialTheme.colorScheme.surfaceContainerLow) {
        Row(Modifier.padding(10.dp), horizontalArrangement = Arrangement.spacedBy(14.dp), verticalAlignment = Alignment.CenterVertically) {
            Photo(scan.color, null, Modifier.size(70.dp), ContentScale.Crop)
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(stringResource(R.string.history_item, date), style = MaterialTheme.typography.titleMedium)
                if (scan.runMode != RunMode.Lesson) {
                    Text(stringResource(scan.runMode.label) + " · " + duration(scan.totalNanos),
                        style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                }
                if (scan.legacy) Text(stringResource(R.string.legacy_scan), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Icon(Icons.AutoMirrored.Outlined.ArrowForward, null, Modifier.padding(end = 6.dp))
        }
    }
}

@Composable
internal fun ProcessingScreen(
    state: Processing,
    onCancel: () -> Unit,
    retry: () -> Unit,
    onResult: (String) -> Unit,
) {
    var confirm by rememberSaveable { mutableStateOf(false) }
    LaunchedEffect(state) {
        if (state is Processing.Finished) onResult(state.scan.id)
    }
    BackHandler(enabled = state is Processing.Working) { confirm = true }
    if (confirm && state is Processing.Working) AlertDialog(
        onDismissRequest = { confirm = false },
        title = { Text(stringResource(R.string.processing_cancel_title)) },
        text = { Text(stringResource(R.string.processing_cancel_body)) },
        confirmButton = { TextButton({ confirm = false; onCancel() }) { Text(stringResource(R.string.processing_cancel_confirm)) } },
        dismissButton = { TextButton({ confirm = false }) { Text(stringResource(R.string.processing_resume)) } },
    )
    ScreenBody(Modifier.verticalScroll(rememberScrollState())) {
        when (state) {
            is Processing.Working -> if (state.runMode != RunMode.Lesson) {
                Heading(stringResource(state.runMode.label), stringResource(R.string.run_working))
                TextButton({ confirm = true }) { Text(stringResource(R.string.cancel)) }
            } else {
                val stage = state.stage
                val complete = state.steps.lastOrNull { it.stage == stage }
                val total = Stage.entries.size
                val fraction by animateFloatAsState(state.steps.size.toFloat() / total, label = "scan progress")
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Stage.entries.forEach { item ->
                        val completed = state.steps.any { it.stage == item }
                        val color = if (item == stage || completed) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant
                        Box(Modifier.weight(1f).size(7.dp).background(color, RoundedStep))
                    }
                }
                if (stage == null) {
                    Heading(stringResource(R.string.processing_prepare), stringResource(R.string.processing_prepare_body))
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                } else {
                    Text(stringResource(R.string.processing_count, stage.ordinal + 1, total),
                        style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                    androidx.compose.animation.AnimatedContent(stage, label = "stage details") { shown ->
                        Heading(stringResource(shown.titleRes), stringResource(shown.descriptionRes))
                    }
                    val frame = Modifier.fillMaxWidth().heightIn(min = 175.dp, max = 410.dp).aspectRatio(1.12f)
                    if (complete != null) {
                        androidx.compose.runtime.key(complete.stage) {
                            androidx.compose.animation.AnimatedVisibility(
                                visibleState = remember { androidx.compose.animation.core.MutableTransitionState(false).apply { targetState = true } },
                                enter = androidx.compose.animation.fadeIn() + androidx.compose.animation.scaleIn(initialScale = 0.975f),
                            ) { StageReveal(complete, frame) }
                        }
                        if (complete.before == complete.after && complete.decision !in listOf(Decision.Skipped, Decision.Disabled)) {
                            val activity = when (stage) {
                                Stage.Prepare -> "scale"
                                Stage.Corners -> "quad"
                                Stage.BoundaryValidation -> "support"
                                Stage.ScreenRecovery -> "screen"
                                Stage.TextureRecovery -> "texture"
                                Stage.ClippedRecovery -> "hough"
                                Stage.NeuralCorners -> "heat"
                                Stage.CornerRefinement -> "fit"
                                Stage.Perspective -> "warp"
                                Stage.AnalysisView -> "crop"
                                Stage.TextEvidence -> "lines"
                                Stage.LayoutEvidence -> "bars"
                                Stage.CharacterShape -> "glyph"
                                Stage.OrientationDecision -> "votes"
                                Stage.OcrDirection -> "ocr"
                                Stage.Orientation -> "rotate"
                            }
                            androidx.compose.runtime.key(stage) {
                                LessonDiagram(activity, true, stringResource(stage.titleRes), complete, 680)
                            }
                        }
                        StepDecision(complete)
                    } else {
                        val previous = state.steps.lastOrNull()?.after ?: state.input
                        if (previous != null) StageWorkingPreview(previous, stage, frame)
                        Text(stringResource(stage.workingRes),
                            Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    LinearProgressIndicator(progress = { fraction }, modifier = Modifier.fillMaxWidth())
                    state.steps.totalProcessingNanos()?.let {
                        Text(stringResource(R.string.timing_elapsed, duration(it)), style = MaterialTheme.typography.labelLarge)
                    }
                }
                TextButton({ confirm = true }) { Text(stringResource(R.string.cancel)) }
            }
            is Processing.Failed -> {
                Heading(stringResource(R.string.processing_failed))
                InfoPanel(stringResource(state.problem.textRes), error = true)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(retry) { Text(stringResource(R.string.retry)) }
                    OutlinedButton(onCancel) { Text(stringResource(R.string.close)) }
                }
            }
            Processing.Idle -> {
                InfoPanel(stringResource(R.string.processing_failed))
                OutlinedButton(onCancel) { Text(stringResource(R.string.close)) }
            }
            is Processing.Finished -> Unit
        }
    }
}

@Composable
internal fun ResultScreen(
    scan: Scan, onChat: () -> Unit, onStep: (Int) -> Unit, onShare: () -> Unit,
    onSave: () -> Unit, onDelete: () -> Unit, onRotate: (Int?) -> Unit, onCorners: () -> Unit, onStory: () -> Unit,
) {
    var original by rememberSaveable(scan.id) { mutableStateOf(false) }
    var menu by remember { mutableStateOf(false) }
    var delete by rememberSaveable { mutableStateOf(false) }
    var rotate by rememberSaveable { mutableStateOf(false) }
    var rotation by rememberSaveable { mutableStateOf<Int?>(null) }
    ScreenBody(Modifier.verticalScroll(rememberScrollState())) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Heading(stringResource(R.string.result_title), if (scan.legacy) stringResource(R.string.legacy_scan) else null)
            }
            Box {
                IconButton(onClick = { menu = true }) { Icon(Icons.Outlined.MoreVert, stringResource(R.string.result_actions)) }
                DropdownMenu(menu, { menu = false }) {
                    DropdownMenuItem(text = { Text(stringResource(R.string.edit_corners)) }, onClick = { menu = false; onCorners() })
                    DropdownMenuItem(text = { Text(stringResource(R.string.result_orientation)) }, onClick = { menu = false; rotate = true })
                    DropdownMenuItem(text = { Text(stringResource(R.string.delete)) }, onClick = { menu = false; delete = true })
                }
            }
        }
        if (scan.runMode != RunMode.Lesson) {
            Text(stringResource(scan.runMode.label), style = MaterialTheme.typography.labelLarge)
            Text(stringResource(R.string.run_time, duration(scan.totalNanos)),
                style = MaterialTheme.typography.titleLarge, color = MaterialTheme.colorScheme.primary)
            Text(stringResource(R.string.run_hint), style = MaterialTheme.typography.bodySmall)
        }
        ComparisonToggle(!original, { original = !it }, R.string.result_input, R.string.result_color)
        Crossfade(original, animationSpec = tween(if (scan.runMode == RunMode.Lesson) 210 else 0), label = "result comparison") { showOriginal ->
            Photo(
                if (showOriginal) scan.original else scan.color,
                stringResource(if (showOriginal) R.string.result_input else R.string.result_photo),
                Modifier.fillMaxWidth().heightIn(min = 165.dp, max = 420.dp).aspectRatio(1.24f), zoom = true,
            )
        }
        if (scan.runMode == RunMode.Lesson && !scan.legacy && scan.steps.isNotEmpty()) {
            FilledTonalButton(onStory, Modifier.fillMaxWidth().heightIn(min = 52.dp)) {
                Text(stringResource(R.string.story),Modifier.weight(1f))
                Icon(Icons.AutoMirrored.Outlined.ArrowForward,null)
            }
        }
        val pageUncertain = scan.steps.any {
            it.stage == Stage.Perspective && it.decision in listOf(Decision.NoPage, Decision.AmbiguousPage)
        }
        if (pageUncertain || scan.steps.any { it.stage == Stage.Orientation && it.decision == Decision.UncertainDirection }) {
            InfoPanel(stringResource(R.string.result_review))
        }
        if (pageUncertain) {
            OutlinedButton(onCorners, Modifier.fillMaxWidth()) { Text(stringResource(R.string.edit_corners)) }
        }
        if (scan.legacy) {
            Button({ onRotate(null) }, Modifier.fillMaxWidth().heightIn(min = 52.dp)) { Text(stringResource(R.string.reprocess_legacy)) }
            TextButton(onChat) { Text(stringResource(R.string.saved_answers)) }
        } else {
            Button(onChat, Modifier.fillMaxWidth().heightIn(min = 52.dp)) { Text(stringResource(R.string.chat)) }
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilledTonalButton(onSave) {
                Icon(painterResource(R.drawable.ic_download), null, Modifier.padding(end = 6.dp).size(19.dp))
                Text(stringResource(R.string.save_gallery))
            }
            FilledTonalButton(onShare) {
                Icon(Icons.Outlined.Share, null, Modifier.padding(end = 6.dp).size(19.dp))
                Text(stringResource(R.string.share))
            }
        }
        if (scan.runMode != RunMode.Lesson) {
            Text(stringResource(R.string.stages), style = MaterialTheme.typography.titleLarge)
            Text(stringResource(R.string.step_clock), style = MaterialTheme.typography.bodySmall)
            val longest = scan.steps.maxOfOrNull { it.durationNanos ?: 0L }?.coerceAtLeast(1L) ?: 1L
            scan.steps.forEachIndexed { index, step ->
                Surface(Modifier.fillMaxWidth(), shape = RoundedStep, color = MaterialTheme.colorScheme.surfaceContainerLow) {
                    Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("${index + 1}  ·  " + stringResource(step.stage.titleRes), Modifier.weight(1f),
                                style = MaterialTheme.typography.titleSmall)
                            Text(duration(step.durationNanos), color = MaterialTheme.colorScheme.primary,
                                style = MaterialTheme.typography.labelLarge)
                        }
                        LinearProgressIndicator(progress = { (step.durationNanos ?: 0L).toFloat() / longest },
                            modifier = Modifier.fillMaxWidth())
                        Text(stringResource(step.decisionRes), style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
            }
            return@ScreenBody
        }
        Text(stringResource(R.string.stages), Modifier.semantics { heading() }, style = MaterialTheme.typography.titleLarge)
        Text(stringResource(R.string.timing_total, duration(scan.totalNanos)),
            style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.primary)
        if (scan.totalNanos != null) Text(stringResource(R.string.timing_hint),
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            scan.steps.forEachIndexed { index, step ->
                Surface({ onStep(index) }, Modifier.fillMaxWidth(), shape = RoundedStep, color = MaterialTheme.colorScheme.surfaceContainerLow) {
                    Row(Modifier.padding(10.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        Photo(step.after, null, Modifier.size(49.dp), ContentScale.Crop)
                        Column(Modifier.weight(1f)) {
                            Text(stringResource(step.stage.titleRes), style = MaterialTheme.typography.titleMedium)
                            Text(stringResource(step.decisionRes), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        Text(duration(step.durationNanos), style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.primary)
                        Icon(Icons.AutoMirrored.Outlined.ArrowForward, null, Modifier.size(18.dp))
                    }
                }
            }
        }
    }
    if (delete) AlertDialog(
        onDismissRequest = { delete = false },
        title = { Text(stringResource(R.string.delete_title)) },
        text = { Text(stringResource(R.string.delete_body)) },
        confirmButton = { TextButton({ delete = false; onDelete() }) { Text(stringResource(R.string.delete)) } },
        dismissButton = { TextButton({ delete = false }) { Text(stringResource(R.string.cancel)) } },
    )
    if (rotate) AlertDialog(
        onDismissRequest = { rotate = false },
        title = { Text(stringResource(R.string.result_orientation_title)) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(stringResource(R.string.result_orientation_body))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(7.dp)) {
                    listOf<Int?>(null, 0, 90, 180, 270).forEach { degrees ->
                        FilterChip(rotation == degrees, { rotation = degrees }, label = {
                            Text(if (degrees == null) stringResource(R.string.rotation_auto) else stringResource(R.string.rotation_degrees, degrees))
                        })
                    }
                }
            }
        },
        icon = { Icon(painterResource(R.drawable.ic_rotate), null) },
        confirmButton = { TextButton({ rotate = false; onRotate(rotation) }) { Text(stringResource(R.string.use_rotation)) } },
        dismissButton = { TextButton({ rotate = false }) { Text(stringResource(R.string.cancel)) } },
    )
}

private val RoundedStep = androidx.compose.foundation.shape.RoundedCornerShape(15.dp)

@Composable
internal fun StepScreen(scan: Scan, index: Int, changeStep: (Int) -> Unit) {
    val step = scan.steps.getOrNull(index)
    if (step == null) {
        ScreenBody { InfoPanel(stringResource(R.string.deleted_or_missing)) }
        return
    }
    var after by rememberSaveable(scan.id, index) { mutableStateOf(true) }
    var replay by remember(scan.id, index) { mutableStateOf(0) }
    ScreenBody(Modifier.verticalScroll(rememberScrollState())) {
        Text(stringResource(R.string.processing_count, index + 1, scan.steps.size), color = MaterialTheme.colorScheme.primary)
        Heading(stringResource(step.stage.titleRes), stringResource(step.stage.descriptionRes))
        StepDecision(step)
        Text(stringResource(R.string.timing_total, duration(scan.totalNanos)),
            style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        ComparisonToggle(after, { after = it; replay = 0 })
        val frame = Modifier.fillMaxWidth().heightIn(min = 180.dp, max = 480.dp).aspectRatio(1f)
        if (replay > 0) StageReveal(step, frame, replay)
        else Photo(if (after) step.after else step.before,
            stringResource(if (after) R.string.after else R.string.before), frame, zoom = true)
        TextButton(onClick = { after = true; replay++ }) { Text(stringResource(R.string.replay_step)) }
        if (replay == 0) Text(stringResource(R.string.zoom_hint), style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton({ changeStep(index - 1) }, enabled = index > 0) { Text(stringResource(R.string.previous_step)) }
            FilledTonalButton({ changeStep(index + 1) }, enabled = index + 1 < scan.steps.size) { Text(stringResource(R.string.next_step)) }
        }
    }
}

@Composable
private fun ComparisonToggle(selected: Boolean, change: (Boolean) -> Unit, left: Int = R.string.before, right: Int = R.string.after) {
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        SegmentedButton(!selected, { change(false) }, SegmentedButtonDefaults.itemShape(0, 2), label = { Text(stringResource(left)) })
        SegmentedButton(selected, { change(true) }, SegmentedButtonDefaults.itemShape(1, 2), label = { Text(stringResource(right)) })
    }
}

@Composable
internal fun StepDecision(step: Step) {
    val decision = stringResource(step.decisionRes)
    val metric = step.metric
    val metricRes = step.stage.metricRes
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Text(duration(step.durationNanos), color = MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.titleMedium)
        Text(if (metric == null || metricRes == null) decision else "$decision  ·  ${stringResource(metricRes, metric)}",
            color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodyMedium)
        step.evidence?.let {
            Text(stringResource(it.textRes), color = MaterialTheme.colorScheme.primary,
                style = MaterialTheme.typography.labelMedium)
        }
    }
}

private val Step.decisionRes: Int
    get() = if (stage == Stage.Corners && decision == Decision.Manual) R.string.corner_manual else decision.textRes


@Composable
internal fun duration(nanos: Long?): String = if (nanos == null) stringResource(R.string.timing_missing)
    else stringResource(R.string.timing_ms, nanos / 1_000_000.0)
