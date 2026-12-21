package com.fixthephoto.mobile.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.rememberTransformableState
import androidx.compose.foundation.gestures.transformable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.CustomAccessibilityAction
import androidx.compose.ui.semantics.customActions
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import coil3.compose.AsyncImagePainter
import com.fixthephoto.mobile.R
import java.io.File

internal val cardShape = RoundedCornerShape(24.dp)

@Composable
internal fun ScreenBody(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.TopCenter) {
        Column(
            modifier.widthIn(max = 720.dp).fillMaxWidth().padding(horizontal = 20.dp, vertical = 16.dp),
            verticalArrangement = Arrangement.spacedBy(18.dp),
            content = content,
        )
    }
}

@Composable
internal fun Heading(title: String, description: String? = null) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(title, Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineMedium)
        if (description != null) Text(description, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
internal fun InfoPanel(message: String, modifier: Modifier = Modifier, error: Boolean = false) {
    Surface(
        modifier.fillMaxWidth(), RoundedCornerShape(16.dp),
        color = if (error) MaterialTheme.colorScheme.errorContainer else MaterialTheme.colorScheme.surfaceContainer,
        contentColor = if (error) MaterialTheme.colorScheme.onErrorContainer else MaterialTheme.colorScheme.onSurfaceVariant,
    ) {
        Row(Modifier.padding(14.dp), horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Outlined.Info, null, Modifier.size(22.dp))
            Text(message, style = MaterialTheme.typography.bodyMedium)
        }
    }
}

@Composable
internal fun Photo(
    file: File,
    description: String?,
    modifier: Modifier = Modifier,
    scale: ContentScale = ContentScale.Fit,
    zoom: Boolean = false,
) {
    var failed by remember(file) { mutableStateOf(false) }
    var magnification by remember(file) { mutableFloatStateOf(1f) }
    var translation by remember(file) { mutableStateOf(Offset.Zero) }
    var viewSize by remember { mutableStateOf(IntSize.Zero) }
    fun adjust(factor: Float, pan: Offset = Offset.Zero) {
        magnification = (magnification * factor).coerceIn(1f, 4f)
        val dx = (viewSize.width * (magnification - 1)) / 2
        val dy = (viewSize.height * (magnification - 1)) / 2
        translation = Offset((translation.x + pan.x).coerceIn(-dx, dx), (translation.y + pan.y).coerceIn(-dy, dy))
    }
    val transform = rememberTransformableState { factor, pan, _ -> adjust(factor, pan) }
    val zoomIn = stringResource(R.string.zoom_in)
    val zoomOut = stringResource(R.string.zoom_out)
    val gestures = if (zoom) Modifier
        .onSizeChanged { viewSize = it }
        .transformable(transform, canPan = { magnification > 1f }, lockRotationOnZoomPan = true)
        .semantics {
            customActions = buildList {
                if (magnification < 4f) add(CustomAccessibilityAction(zoomIn) { adjust(1.5f); true })
                if (magnification > 1f) add(CustomAccessibilityAction(zoomOut) { adjust(1 / 1.5f); true })
            }
        }
    else Modifier
    Box(
        modifier.clip(cardShape).background(MaterialTheme.colorScheme.surfaceContainerHigh).then(gestures),
        contentAlignment = Alignment.Center,
    ) {
        AsyncImage(
            model = file,
            contentDescription = description,
            modifier = Modifier.matchParentSize().graphicsLayer {
                scaleX = magnification
                scaleY = magnification
                translationX = translation.x
                translationY = translation.y
            },
            contentScale = scale,
            onState = { failed = it is AsyncImagePainter.State.Error },
        )
        if (failed) {
            Column(Modifier.padding(8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Icon(painterResource(R.drawable.ic_broken_image), null)
                if (description != null) Text(stringResource(R.string.image_load_error), style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

@Composable
internal fun FramingGuide(
    modifier: Modifier,
    color: Color,
    guideLines: Boolean = true,
) {
    Canvas(modifier) {
        val edge = 26.dp.toPx()
        val stroke = 2.dp.toPx()
        for (x in listOf(0f, size.width)) for (y in listOf(0f, size.height)) {
            val dx = if (x == 0f) edge else -edge
            val dy = if (y == 0f) edge else -edge
            drawLine(color, Offset(x, y), Offset(x + dx, y), stroke, StrokeCap.Round)
            drawLine(color, Offset(x, y), Offset(x, y + dy), stroke, StrokeCap.Round)
        }
        if (guideLines) {
            for (fraction in listOf(1f / 3, 2f / 3)) {
                drawLine(color.copy(alpha = 0.24f), Offset(size.width * fraction, 0f), Offset(size.width * fraction, size.height), 1.dp.toPx())
                drawLine(color.copy(alpha = 0.24f), Offset(0f, size.height * fraction), Offset(size.width, size.height * fraction), 1.dp.toPx())
            }
        }
    }
}
