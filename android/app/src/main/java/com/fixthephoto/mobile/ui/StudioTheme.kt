package com.fixthephoto.mobile.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import com.fixthephoto.mobile.domain.ThemeMode
import kotlin.random.Random

private val light = lightColorScheme(
    primary = Color(0xFF14548B), onPrimary = Color.White,
    primaryContainer = Color(0xFFD8EBFF), onPrimaryContainer = Color(0xFF092E54),
    secondary = Color(0xFF476076), onSecondary = Color.White,
    secondaryContainer = Color(0xFFDFECF8), onSecondaryContainer = Color(0xFF1C3448),
    tertiary = Color(0xFF165D66), onTertiary = Color.White,
    tertiaryContainer = Color(0xFFB8F1F4), onTertiaryContainer = Color(0xFF093B43),
    background = Color(0xFFF6F9FD), onBackground = Color(0xFF1C1A2C),
    surface = Color(0xFFF6F9FD), onSurface = Color(0xFF1C1A2C),
    surfaceContainerLow = Color(0xFFECF2F9), surfaceContainer = Color(0xFFE4EDF8),
    surfaceContainerHigh = Color(0xFFDCE8F5), onSurfaceVariant = Color(0xFF514C66),
    outline = Color(0xFF766F88), outlineVariant = Color(0xFFCDC6DF),
)

private val dark = darkColorScheme(
    primary = Color(0xFF97D8FF), onPrimary = Color(0xFF00334D),
    primaryContainer = Color(0xFF164563), onPrimaryContainer = Color(0xFFF2EBFF),
    secondary = Color(0xFFB4D1E9), onSecondary = Color(0xFF20384D),
    secondaryContainer = Color(0xFF2C4359), onSecondaryContainer = Color(0xFFDCEEFF),
    tertiary = Color(0xFF93E1E8), onTertiary = Color(0xFF003841),
    tertiaryContainer = Color(0xFF164850), onTertiaryContainer = Color(0xFFBDEFF2),
    background = Color(0xFF081320), onBackground = Color(0xFFF0EDF9),
    surface = Color(0xFF081320), onSurface = Color(0xFFF0EDF9),
    surfaceContainerLow = Color(0xFF102235), surfaceContainer = Color(0xFF152A40),
    surfaceContainerHigh = Color(0xFF203951), onSurfaceVariant = Color(0xFFCBC3DD),
    outline = Color(0xFF9C94AD), outlineVariant = Color(0xFF494259),
)

private val type = Typography().run {
    copy(
        displaySmall = displaySmall.copy(fontWeight = FontWeight.Bold, letterSpacing = (-1.55).sp),
        headlineMedium = headlineMedium.copy(fontWeight = FontWeight.Bold, letterSpacing = (-0.75).sp),
        titleLarge = titleLarge.copy(fontWeight = FontWeight.SemiBold, letterSpacing = (-0.35).sp),
        titleMedium = titleMedium.copy(fontWeight = FontWeight.SemiBold),
    )
}

internal val lightTrace = Color(0xFFA1EDF7)

internal fun Modifier.lensTexture() = drawWithCache {
    val gradient = Brush.linearGradient(
        0f to Color(0xFF080634), 0.58f to Color(0xFF142B58), 1f to Color(0xFF076677),
        start = Offset.Zero, end = Offset(size.width, size.height),
    )
    val glow = Brush.radialGradient(
        listOf(Color(0x663AACC2), Color.Transparent), Offset(size.width * 0.86f, size.height * 0.72f),
        radius = (size.width * 0.75f).coerceAtLeast(1f),
    )
    val random = Random(24)
    val speckles = List(1050) { Offset(random.nextFloat() * size.width, random.nextFloat() * size.height) }
    onDrawBehind {
        drawRect(gradient)
        drawRect(glow)
        speckles.forEachIndexed { i, pixel ->
            drawCircle(if (i % 3 == 0) Color.White.copy(alpha = 0.075f) else Color.Black.copy(alpha = 0.095f),
                radius = if (i % 9 == 0) 1.1f else 0.55f, center = pixel)
        }
    }
}

@Composable
internal fun darkTheme(mode: ThemeMode): Boolean = when (mode) {
    ThemeMode.System -> isSystemInDarkTheme()
    ThemeMode.Dark -> true
    ThemeMode.Light -> false
}

@Composable
internal fun StudioTheme(mode: ThemeMode, content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (darkTheme(mode)) dark else light, typography = type, content = content)
}
