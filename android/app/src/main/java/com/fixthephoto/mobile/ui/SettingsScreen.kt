@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package com.fixthephoto.mobile.ui

import com.fixthephoto.mobile.domain.RunMode

import androidx.appcompat.app.AppCompatDelegate
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.core.os.LocaleListCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.fixthephoto.mobile.data.remote.modelEndpoint
import com.fixthephoto.mobile.R
import com.fixthephoto.mobile.domain.Preferences
import com.fixthephoto.mobile.domain.GeometryMode
import com.fixthephoto.mobile.domain.PageMode
import com.fixthephoto.mobile.domain.OrientationMode
import com.fixthephoto.mobile.domain.ModelPreset
import com.fixthephoto.mobile.domain.ModelProvider
import com.fixthephoto.mobile.domain.ThemeMode
import kotlin.math.roundToInt

@Composable
internal fun SettingsScreen(settings: Preferences, model: StudioViewModel) {
    val language = LocalConfiguration.current.locales[0].language
    val localeSelection = AppCompatDelegate.getApplicationLocales()[0]?.language.orEmpty()
    ScreenBody(Modifier.verticalScroll(rememberScrollState())) {
        SettingCard(R.string.run_mode) {
            RunMode.entries.forEach { mode ->
                val chosen = settings.runMode == mode
                Surface(
                    selected = chosen, onClick = { model.runMode(mode) },
                    modifier = Modifier.fillMaxWidth(), shape = MaterialTheme.shapes.medium,
                    color = if (chosen) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surface,
                ) {
                    Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        RadioButton(chosen, onClick = null)
                        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(stringResource(mode.label), style = MaterialTheme.typography.titleMedium)
                            Text(stringResource(when (mode) {
                                RunMode.Lesson -> R.string.run_lesson_hint
                                RunMode.Fast -> R.string.run_fast_hint
                                RunMode.MathOnly -> R.string.run_math_hint
                            }), style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        }

        SettingCard(R.string.settings_processing) {
            Text(stringResource(settings.runMode.label), color = MaterialTheme.colorScheme.primary,
                style = MaterialTheme.typography.labelLarge)
            if (settings.runMode == RunMode.MathOnly) {
                Text(stringResource(R.string.page_mode_classical) + "  ·  " + stringResource(R.string.orientation_rules))
            }
            if (settings.runMode != RunMode.MathOnly) {
                Text(stringResource(R.string.settings_page_detection), style = MaterialTheme.typography.titleMedium)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    PageMode.entries.forEach { mode ->
                        val label = when (mode) {
                            PageMode.All -> R.string.page_mode_all
                            PageMode.Classical -> R.string.page_mode_classical
                            PageMode.Screen -> R.string.settings_page_screen
                            PageMode.Texture -> R.string.stage_texture_recovery
                            PageMode.Clipped -> R.string.settings_page_clipped
                            PageMode.Veto -> R.string.settings_page_veto
                        }
                        FilterChip(settings.pageMode == mode, { model.pageMode(mode) }, { Text(stringResource(label)) })
                    }
                }
            }
            Text(stringResource(R.string.settings_geometry), style = MaterialTheme.typography.titleMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                GeometryMode.entries.forEach { mode ->
                    val text = when (mode) {
                        GeometryMode.Perspective -> R.string.geometry_perspective
                        GeometryMode.Crop -> R.string.geometry_crop
                        GeometryMode.A4 -> R.string.geometry_a4
                    }
                    FilterChip(settings.geometry == mode, { model.geometry(mode) }, { Text(stringResource(text)) })
                }
            }
            if (settings.runMode != RunMode.MathOnly) {
                Text(stringResource(R.string.settings_orientation), style = MaterialTheme.typography.titleMedium)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OrientationMode.entries.forEach { mode ->
                        val text = when (mode) {
                            OrientationMode.Fusion -> R.string.orientation_fusion
                            OrientationMode.Handwriting -> R.string.orientation_handwriting
                            OrientationMode.Rules -> R.string.orientation_rules
                            OrientationMode.OcrFirst -> R.string.orientation_ocr
                        }
                        FilterChip(settings.orientation == mode, { model.orientation(mode) }, { Text(stringResource(text)) })
                    }
                }
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text(stringResource(R.string.settings_local_backup), Modifier.weight(1f))
                    val label = stringResource(R.string.settings_local_backup)
                    Switch(settings.localBackup, model::localBackup, Modifier.semantics { contentDescription = label })
                }
                if (settings.orientation == OrientationMode.Handwriting)
                    Text(stringResource(R.string.handwriting_hint), style = MaterialTheme.typography.bodyMedium)
                Text(stringResource(R.string.settings_local_backup_desc), style = MaterialTheme.typography.bodySmall)
            }
        }

        SettingCard(R.string.settings_appearance) {
            Text(stringResource(R.string.theme), style = MaterialTheme.typography.titleMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                ThemeMode.entries.forEach { option ->
                    FilterChip(settings.theme == option, { model.theme(option) }, { Text(stringResource(option.textRes)) })
                }
            }
            Text(stringResource(R.string.language), style = MaterialTheme.typography.titleMedium)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(
                    localeSelection.isEmpty(), { AppCompatDelegate.setApplicationLocales(LocaleListCompat.getEmptyLocaleList()) },
                    { Text(stringResource(R.string.theme_system)) },
                )
                listOf("en" to R.string.english, "tr" to R.string.turkish).forEach { (tag, label) ->
                    FilterChip(
                        localeSelection == tag && language == tag,
                        { AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(tag)) },
                        { Text(stringResource(label)) },
                    )
                }
            }
        }

        SettingCard(R.string.settings_image) {
            var side by remember(settings.maxSide) { mutableFloatStateOf(settings.maxSide.toFloat()) }
            val sizeLabel = stringResource(R.string.settings_size, side.roundToInt())
            Text(sizeLabel)
            Slider(
                side, { side = it }, Modifier.semantics { contentDescription = sizeLabel },
                onValueChangeFinished = { model.maxSide(side.roundToInt()) }, valueRange = 1200f..2600f, steps = 6,
            )
            var quality by remember(settings.quality) { mutableFloatStateOf(settings.quality.toFloat()) }
            val qualityLabel = stringResource(R.string.settings_quality, quality.roundToInt())
            Text(qualityLabel)
            Slider(
                quality, { quality = it }, Modifier.semantics { contentDescription = qualityLabel },
                onValueChangeFinished = { model.quality(quality.roundToInt()) }, valueRange = 70f..95f, steps = 4,
            )
            Text(stringResource(R.string.settings_size_hint), style = MaterialTheme.typography.bodySmall)
        }

        ModelConnection(settings, model)
    }
}

@Composable
private fun ModelConnection(settings: Preferences, viewModel: StudioViewModel) {
    var provider by rememberSaveable(settings.endpoint) {
        mutableStateOf(modelEndpoint(settings.endpoint)?.provider ?: ModelProvider.Custom)
    }
    var endpoint by rememberSaveable(settings.endpoint) { mutableStateOf(settings.endpoint) }
    var id by rememberSaveable(settings.model) { mutableStateOf(settings.model) }
    var key by remember { mutableStateOf("") }
    var removeKey by rememberSaveable { mutableStateOf(false) }
    var showTechnical by rememberSaveable(settings.endpoint, settings.model) {
        mutableStateOf(ModelPreset.entries.none { it.id == settings.model && it.provider == provider })
    }
    val urls = LocalUriHandler.current
    val status by viewModel.connectionCheck.collectAsStateWithLifecycle()
    val testing = status == ConnectionCheck.Checking
    val service = modelEndpoint(endpoint)
    val hasKey = service?.credentialScope in settings.credentialScopes
    val configured = service?.modelId(id) != null
    val active = modelEndpoint(settings.endpoint)?.identity == service?.identity && settings.model == id

    DisposableEffect(viewModel) { onDispose { viewModel.resetConnectionCheck() } }
    SettingCard(R.string.settings_model) {
        Text(stringResource(R.string.settings_provider_intro), color = MaterialTheme.colorScheme.onSurfaceVariant)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            ModelProvider.entries.forEach { option ->
                FilterChip(
                    selected = provider == option,
                    onClick = {
                        if (provider != option) {
                            val initial = ModelPreset.entries.firstOrNull { it.provider == option }
                            provider = option
                            endpoint = option.endpoint ?: settings.endpoint.takeIf {
                                modelEndpoint(it)?.provider == ModelProvider.Custom
                            } ?: "https://api.openai.com/v1"
                            id = initial?.id ?: settings.model.takeIf {
                                modelEndpoint(settings.endpoint)?.provider == ModelProvider.Custom
                            }.orEmpty()
                            key = ""
                            removeKey = false
                            showTechnical = initial == null
                            viewModel.resetConnectionCheck()
                        }
                    },
                    label = { Text(stringResource(option.labelRes)) },
                )
            }
        }
        if (provider != ModelProvider.Custom) {
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                ModelPreset.entries.filter { it.provider == provider }.forEach { preset ->
                    val selected = id == preset.id
                    Surface(
                        onClick = {
                            if (service?.credentialScope != modelEndpoint(preset.endpoint)?.credentialScope) {
                                key = ""
                                removeKey = false
                            }
                            id = preset.id
                            endpoint = preset.endpoint
                            showTechnical = false
                            viewModel.resetConnectionCheck()
                        },
                        modifier = Modifier.fillMaxWidth(), shape = ModelOptionShape,
                        color = if (selected) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surface,
                        contentColor = if (selected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurface,
                        border = BorderStroke(1.dp, if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant),
                    ) {
                        Row(Modifier.padding(end = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                            RadioButton(selected, onClick = null, modifier = Modifier.padding(12.dp))
                            Column(Modifier.weight(1f).padding(vertical = 10.dp)) {
                                Text(preset.title, style = MaterialTheme.typography.titleMedium)
                                Text(preset.id, style = MaterialTheme.typography.bodySmall)
                                Text(stringResource(if (preset.freeQuota) R.string.settings_free_badge else R.string.settings_api_plan_badge),
                                    style = MaterialTheme.typography.labelMedium)
                            }
                            if (active && selected) Text(stringResource(R.string.settings_active_model), style = MaterialTheme.typography.labelSmall)
                        }
                    }
                }
            }
            Text(stringResource(when (provider) {
                ModelProvider.Gemini -> R.string.settings_free_gemini
                ModelProvider.OpenRouter -> R.string.settings_free_openrouter
                ModelProvider.Groq -> R.string.settings_free_groq
                ModelProvider.Mistral -> R.string.settings_paid_mistral
                ModelProvider.Custom -> R.string.settings_custom_provider
            }),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                val keys = provider.keysUrl
                if (keys != null) TextButton(onClick = { urls.openUri(keys) }) { Text(stringResource(R.string.settings_get_key)) }
                TextButton(onClick = { showTechnical = !showTechnical }) {
                    Text(stringResource(if (showTechnical) R.string.settings_hide_details else R.string.settings_model_details))
                }
            }
        }
        if (showTechnical || provider == ModelProvider.Custom) {
            OutlinedTextField(endpoint, {
                val oldScope = modelEndpoint(endpoint)?.credentialScope
                endpoint = it.take(512)
                if (oldScope != modelEndpoint(endpoint)?.credentialScope) {
                    key = ""
                    removeKey = false
                }
                viewModel.resetConnectionCheck()
            }, Modifier.fillMaxWidth(), label = { Text(stringResource(R.string.settings_endpoint)) },
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri), singleLine = true)
            OutlinedTextField(id, { id = it.take(160); viewModel.resetConnectionCheck() }, Modifier.fillMaxWidth(),
                label = { Text(stringResource(R.string.settings_model_name)) },
                keyboardOptions = KeyboardOptions(autoCorrectEnabled = false), singleLine = true)
        }
        OutlinedTextField(
            key, { key = it.take(4096); viewModel.resetConnectionCheck() }, Modifier.fillMaxWidth(), enabled = !removeKey,
            label = { Text(stringResource(R.string.settings_api_key)) },
            supportingText = { Text(stringResource(if (hasKey) R.string.settings_key_set else R.string.settings_key_empty)) },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
            visualTransformation = PasswordVisualTransformation(), singleLine = true,
        )
        if (hasKey) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                val label = stringResource(R.string.settings_remove_key)
                Checkbox(removeKey, { removeKey = it; viewModel.resetConnectionCheck() }, Modifier.semantics { contentDescription = label })
                Text(label)
            }
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { viewModel.testConnection(endpoint, id, key) },
                enabled = configured && (!removeKey && (hasKey || key.isNotBlank())) && !testing) {
                Text(stringResource(R.string.settings_test_connection))
            }
            Button(
                onClick = { viewModel.saveModel(endpoint, id, key, removeKey) { key = ""; removeKey = false } },
                enabled = (configured || removeKey) && !testing,
            ) { Text(stringResource(R.string.settings_save_model)) }
        }
        when (val current = status) {
            ConnectionCheck.Idle -> Text(stringResource(R.string.settings_test_hint),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            ConnectionCheck.Checking -> {
                LinearProgressIndicator(Modifier.fillMaxWidth())
                Text(stringResource(R.string.settings_testing))
            }
            ConnectionCheck.Verified -> InfoPanel(stringResource(R.string.settings_connection_ok))
            is ConnectionCheck.Failed -> InfoPanel(stringResource(current.problem.textRes), error = true)
        }
    }
}

private val ModelOptionShape = androidx.compose.foundation.shape.RoundedCornerShape(14.dp)

private val ModelProvider.labelRes get() = when (this) {
    ModelProvider.Gemini -> R.string.settings_gemini
    ModelProvider.OpenRouter -> R.string.settings_openrouter
    ModelProvider.Groq -> R.string.settings_groq
    ModelProvider.Mistral -> R.string.settings_mistral
    ModelProvider.Custom -> R.string.settings_custom_provider
}

@Composable
private fun SettingCard(title: Int, content: @Composable ColumnScope.() -> Unit) {
    Surface(Modifier.fillMaxWidth(), cardShape, color = MaterialTheme.colorScheme.surfaceContainerLow) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text(stringResource(title), Modifier.semantics { heading() }, style = MaterialTheme.typography.titleLarge)
            content()
        }
    }
}

internal val RunMode.label: Int
    get() = when (this) {
        RunMode.Lesson -> R.string.run_lesson
        RunMode.Fast -> R.string.run_fast
        RunMode.MathOnly -> R.string.run_math
    }
