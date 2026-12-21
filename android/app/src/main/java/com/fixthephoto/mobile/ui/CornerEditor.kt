package com.fixthephoto.mobile.ui

import android.graphics.BitmapFactory
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.KeyboardArrowDown
import androidx.compose.material.icons.outlined.KeyboardArrowLeft
import androidx.compose.material.icons.outlined.KeyboardArrowRight
import androidx.compose.material.icons.outlined.KeyboardArrowUp
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import com.fixthephoto.mobile.R
import com.fixthephoto.mobile.domain.PageCorner
import com.fixthephoto.mobile.domain.Scan
import com.fixthephoto.mobile.domain.Stage
import com.fixthephoto.mobile.domain.validPageCorners
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

@Composable
internal fun CornerEditor(scan: Scan, apply: (List<PageCorner>) -> Unit) {
    val initial = scan.steps.lastOrNull { it.stage == Stage.CornerRefinement }?.corners?.takeIf(::validPageCorners)
        ?: scan.steps.firstOrNull { it.stage == Stage.Corners }?.corners?.takeIf(::validPageCorners)
        ?: DEFAULT_CORNERS
    var coordinates by rememberSaveable(scan.id) { mutableStateOf(initial.values()) }
    var selected by rememberSaveable(scan.id) { mutableIntStateOf(0) }
    val corners = coordinates.asList().chunked(2).map { PageCorner(it[0], it[1]) }
    val usable = validPageCorners(corners)
    val ratio by produceState<Float?>(null, scan.original) {
        value = withContext(Dispatchers.IO) {
            val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(scan.original.absolutePath, options)
            if (options.outWidth > 0 && options.outHeight > 0) options.outWidth.toFloat() / options.outHeight else 0f
        }
    }

    fun nudge(index: Int, dx: Double, dy: Double) {
        coordinates = coordinates.copyOf().apply {
            this[index * 2] = (this[index * 2] + dx).coerceIn(0.0, 1.0)
            this[index * 2 + 1] = (this[index * 2 + 1] + dy).coerceIn(0.0, 1.0)
        }
    }

    ScreenBody(Modifier.verticalScroll(rememberScrollState())) {
        Heading(stringResource(R.string.corner_editor_title), stringResource(R.string.corner_editor_body))
        val imageRatio = ratio
        when {
            imageRatio == null -> Box(Modifier.fillMaxWidth().heightIn(min = 150.dp), contentAlignment = Alignment.Center) {
                CircularProgressIndicator()
            }
            imageRatio <= 0f -> InfoPanel(stringResource(R.string.image_load_error), error = true)
            else -> CornerSurface(scan, imageRatio, corners, selected, usable, { selected = it }, ::nudge)
        }

        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(7.dp)) {
            corners.indices.forEach { index ->
                val label = stringResource(R.string.corner_handle, index + 1)
                FilterChip(selected == index, { selected = index }, { Text(label) }, Modifier.weight(1f))
            }
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center) {
            val arrows = listOf(
                Triple(Icons.Outlined.KeyboardArrowLeft, R.string.corner_left, -0.012 to 0.0),
                Triple(Icons.Outlined.KeyboardArrowUp, R.string.corner_up, 0.0 to -0.012),
                Triple(Icons.Outlined.KeyboardArrowDown, R.string.corner_down, 0.0 to 0.012),
                Triple(Icons.Outlined.KeyboardArrowRight, R.string.corner_right, 0.012 to 0.0),
            )
            arrows.forEach { (icon, label, direction) ->
                FilledTonalIconButton({ nudge(selected, direction.first, direction.second) }) {
                    Icon(icon, stringResource(label))
                }
            }
        }
        if (!usable) InfoPanel(stringResource(R.string.corner_editor_invalid), error = true)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            Button({ apply(corners) }, enabled = usable && imageRatio != null && imageRatio > 0, modifier = Modifier.weight(1f)) {
                Text(stringResource(R.string.corner_editor_apply))
            }
            TextButton({ coordinates = initial.values(); selected = 0 }) { Text(stringResource(R.string.corner_editor_reset)) }
        }
    }
}

@Composable
private fun CornerSurface(
    scan: Scan, imageRatio: Float, points: List<PageCorner>, selection: Int, usable: Boolean,
    select: (Int) -> Unit, nudge: (Int, Double, Double) -> Unit,
) {
    val currentPoints by rememberUpdatedState(points)
    val move by rememberUpdatedState(nudge)
    val onSelect by rememberUpdatedState(select)
    val accent = if (usable) lightTrace else Color(0xFFFFB58F)
    Box(
        Modifier.fillMaxWidth().heightIn(max = 510.dp).aspectRatio(0.95f).clip(cardShape)
            .background(MaterialTheme.colorScheme.surfaceContainerHigh),
    ) {
        AsyncImage(scan.original, stringResource(R.string.result_input), Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
        Canvas(
            Modifier.fillMaxSize().pointerInput(scan.id, imageRatio) {
                var active = -1
                val hit = 38.dp.toPx()
                detectDragGestures(
                    onDragStart = { touch ->
                        val frame = fittedImage(size.width.toFloat(), size.height.toFloat(), imageRatio)
                        val positions = currentPoints.map { frame.place(it) }
                        active = positions.indices.minBy { (positions[it] - touch).getDistance() }
                            .takeIf { (positions[it] - touch).getDistance() <= hit } ?: -1
                        if (active >= 0) onSelect(active)
                    },
                    onDragEnd = { active = -1 },
                    onDragCancel = { active = -1 },
                ) { change, delta ->
                    if (active >= 0) {
                        val frame = fittedImage(size.width.toFloat(), size.height.toFloat(), imageRatio)
                        move(active, (delta.x / frame.width).toDouble(), (delta.y / frame.height).toDouble())
                        change.consume()
                    }
                }
            },
        ) {
            val frame = fittedImage(size.width, size.height, imageRatio)
            val vertices = points.map { frame.place(it) }
            val path = Path().apply {
                moveTo(vertices[0].x, vertices[0].y)
                vertices.drop(1).forEach { lineTo(it.x, it.y) }
                close()
            }
            drawPath(path, accent.copy(alpha = 0.13f))
            drawPath(path, Color(0xC01C1632), style = Stroke(5.dp.toPx()))
            drawPath(path, accent, style = Stroke(2.dp.toPx()))
            vertices.forEachIndexed { i, point ->
                val radius = if (i == selection) 12.dp.toPx() else 9.dp.toPx()
                drawCircle(Color(0xFF211B37), radius + 2.dp.toPx(), point)
                drawCircle(accent, radius, point)
                if (i == selection) drawCircle(Color(0xFF211B37), 3.dp.toPx(), point)
            }
        }
    }
}

private fun fittedImage(width: Float, height: Float, ratio: Float): Rect {
    val w = minOf(width, height * ratio)
    val h = w / ratio
    val left = (width - w) / 2
    val top = (height - h) / 2
    return Rect(left, top, left + w, top + h)
}

private fun Rect.place(point: PageCorner) = Offset(left + width * point.x.toFloat(), top + height * point.y.toFloat())
private fun List<PageCorner>.values(): DoubleArray = flatMap { listOf(it.x, it.y) }.toDoubleArray()

private val DEFAULT_CORNERS = listOf(PageCorner(0.13, 0.14), PageCorner(0.87, 0.14), PageCorner(0.87, 0.86), PageCorner(0.13, 0.86))
