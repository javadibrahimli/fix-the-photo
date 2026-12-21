package com.fixthephoto.mobile.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import coil3.compose.AsyncImagePainter
import com.fixthephoto.mobile.R
import com.fixthephoto.mobile.domain.Stage
import com.fixthephoto.mobile.domain.Step
import java.io.File
import kotlin.math.PI
import kotlin.math.sin

@Composable
internal fun StageWorkingPreview(input: File, stage: Stage?, modifier: Modifier) {
    val motion = rememberInfiniteTransition(label = "processing trace")
    val progress by motion.animateFloat(
        0f, 1f, infiniteRepeatable(tween(1300, easing = FastOutSlowInEasing), RepeatMode.Reverse), label = "trace position",
    )
    Box(modifier.clip(cardShape).background(Color(0xFF081629))) {
        AsyncImage(input, stringResource(R.string.before), Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
        Canvas(Modifier.fillMaxSize()) {
            val vertical = stage != Stage.Perspective
            val position = if (vertical) Offset(size.width * progress, 0f) else Offset(0f, size.height * progress)
            val beam = 38.dp.toPx()
            val start = if (vertical) position.copy(x = position.x - beam) else position.copy(y = position.y - beam)
            val end = if (vertical) position.copy(x = position.x + beam) else position.copy(y = position.y + beam)
            drawRect(Brush.linearGradient(listOf(Color.Transparent, lightTrace.copy(alpha = 0.27f), Color.Transparent), start, end))
            val finish = if (vertical) Offset(position.x, size.height) else Offset(size.width, position.y)
            drawLine(lightTrace.copy(alpha = 0.8f), position, finish, 1.35.dp.toPx())
        }
        PreviewLabel(R.string.before, Modifier.align(Alignment.BottomStart))
    }
}

@Composable
internal fun StageReveal(step: Step, modifier: Modifier, replay: Int = 0) {
    val motion = remember(step, replay) { Animatable(0f) }
    var ready by remember(step) { mutableStateOf(step.before == step.after) }
    var failed by remember(step) { mutableStateOf(false) }
    LaunchedEffect(ready, step, replay) {
        if (ready) motion.animateTo(1f, tween(if (step.before == step.after) 200 else 680, easing = FastOutSlowInEasing))
    }
    val degrees = step.metric?.toFloat()?.takeIf { step.stage == Stage.Orientation && step.before != step.after }
        ?.let { if (it == 270f) -90f else it }
    Box(modifier.clip(cardShape).background(Color(0xFF081629))) {
        AsyncImage(
            step.before, null,
            Modifier.fillMaxSize().graphicsLayer {
                if (degrees != null) {
                    val position = motion.value
                    rotationZ = degrees * position
                    val fit = 1f - 0.19f * sin(position * PI).toFloat()
                    scaleX = fit
                    scaleY = fit
                    alpha = 1f - ((position - 0.64f) / 0.36f).coerceIn(0f, 1f)
                }
            },
            contentScale = ContentScale.Fit,
        )
        if (step.after != step.before) {
            AsyncImage(
                step.after, null,
                Modifier.fillMaxSize().drawWithContent reveal@{
                    val position = motion.value
                    fun drawResult() {
                        drawRect(Color(0xFF081629))
                        drawContent()
                    }
                    if (ready) when {
                        degrees != null || step.stage == Stage.CharacterShape -> drawResult()
                        step.stage == Stage.Perspective -> {
                            val half = size.width / 2
                            clipRect(left = half * (1 - position), right = half * (1 + position)) { drawResult() }
                        }
                        step.stage.ordinal < Stage.Perspective.ordinal || step.stage == Stage.TextEvidence ->
                            clipRect(bottom = size.height * position) { drawResult() }
                        else -> clipRect(right = size.width * position) { drawResult() }
                    }
                }.graphicsLayer {
                    if (degrees != null) alpha = ((motion.value - 0.64f) / 0.36f).coerceIn(0f, 1f)
                    else if (step.stage == Stage.CharacterShape) alpha = motion.value
                },
                contentScale = ContentScale.Fit,
                onState = {
                    if (it is AsyncImagePainter.State.Success) ready = true
                    if (it is AsyncImagePainter.State.Error) failed = true
                },
            )
        }
        Canvas(Modifier.fillMaxSize()) {
            val fraction = motion.value
            if (degrees == null && fraction > 0f && fraction < 1f && step.stage != Stage.CharacterShape) {
                val opacity = sin(fraction * PI).toFloat() * 0.85f
                val color = lightTrace.copy(alpha = opacity)
                fun trace(a: Offset, b: Offset) {
                    drawLine(color.copy(alpha = opacity * 0.28f), a, b, 11.dp.toPx())
                    drawLine(color, a, b, 1.55.dp.toPx())
                }
                when {
                    step.stage == Stage.Perspective -> {
                        for (edge in listOf(1 - fraction, 1 + fraction)) {
                            val x = size.width * edge / 2
                            trace(Offset(x, 0f), Offset(x, size.height))
                        }
                    }
                    step.stage.ordinal < Stage.Perspective.ordinal || step.stage == Stage.TextEvidence -> {
                        val y = size.height * fraction
                        trace(Offset(0f, y), Offset(size.width, y))
                    }
                    else -> {
                        val x = size.width * fraction
                        trace(Offset(x, 0f), Offset(x, size.height))
                    }
                }
            }
        }
        PreviewLabel(
            if (failed) R.string.image_load_error else if (motion.value < 0.48f) R.string.before else R.string.after,
            Modifier.align(Alignment.BottomStart),
        )
    }
}

@Composable
private fun BoxScope.PreviewLabel(resource: Int, modifier: Modifier) {
    Surface(
        modifier.padding(12.dp), RoundedCornerShape(16.dp),
        color = Color(0xE6211C36), contentColor = Color.White,
    ) {
        Text(stringResource(resource), Modifier.padding(horizontal = 11.dp, vertical = 5.dp),
            style = MaterialTheme.typography.labelMedium)
    }
}
