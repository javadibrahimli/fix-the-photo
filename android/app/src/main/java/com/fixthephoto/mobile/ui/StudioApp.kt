@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)

package com.fixthephoto.mobile.ui

import com.fixthephoto.mobile.domain.RunMode

import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.navigation.NavHostController
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.fixthephoto.mobile.R
import com.fixthephoto.mobile.domain.Preferences
import com.fixthephoto.mobile.domain.Problem
import com.fixthephoto.mobile.domain.Scan
import kotlinx.coroutines.CancellationException

private const val HOME = "home"
private const val ONBOARDING = "onboarding"
private const val CAMERA = "camera"
private const val PROCESS = "process"
private const val HISTORY = "history"
private const val SETTINGS = "settings"
private const val CONFIGURATION = "configuration"
private const val RESULT = "result/{id}"
private const val CORNER_EDITOR = "corners/{id}"
private const val STORY = "story/{id}"
private const val STEP = "step/{id}/{stage}"
private const val CHAT = "chat/{id}"

private data class Tab(val route: String, val label: Int, val icon: @Composable () -> Unit)

@Composable
internal fun StudioApp(model: StudioViewModel, settings: Preferences) {
    val nav = rememberNavController()
    val liveSettings by rememberUpdatedState(settings)
    val context = LocalContext.current
    val history by model.history.collectAsStateWithLifecycle()
    val processing by model.processing.collectAsStateWithLifecycle()
    val connected by model.connected.collectAsStateWithLifecycle()
    val snackbar = remember { SnackbarHostState() }
    val start = remember { if (settings.onboarded) HOME else ONBOARDING }
    val current by nav.currentBackStackEntryAsState()
    val route = current?.destination?.route
    val tabs = remember {
        listOf(
            Tab(HOME, R.string.home) { Icon(painterResource(R.drawable.ic_scan), null) },
            Tab(HISTORY, R.string.history) { Icon(painterResource(R.drawable.ic_history), null) },
            Tab(SETTINGS, R.string.settings) { Icon(Icons.Outlined.Settings, null) },
        )
    }
    val gallery = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { image ->
        if (image != null) {
            model.import(image)
            nav.navigate(PROCESS) { popUpTo(HOME); launchSingleTop = true }
        }
    }
    val pick = { gallery.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
    LaunchedEffect(model, context) {
        model.events.collect { event ->
            when (event) {
                Notice.Saved -> snackbar.showSnackbar(context.getString(R.string.saved))
                is Notice.Error -> snackbar.showSnackbar(context.getString(event.problem.textRes))
                is Notice.Share -> {
                    val send = Intent(Intent.ACTION_SEND).apply {
                        type = "image/jpeg"
                        putExtra(Intent.EXTRA_STREAM, event.uri)
                        clipData = ClipData.newUri(context.contentResolver, "photo", event.uri)
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    }
                    try {
                        context.startActivity(Intent.createChooser(send, context.getString(R.string.share_chooser)))
                    } catch (_: ActivityNotFoundException) {
                        snackbar.showSnackbar(context.getString(R.string.error_export))
                    }
                }
            }
        }
    }

    Scaffold(
        snackbarHost = { SnackbarHost(snackbar) },
        topBar = {
            val title = when (route) {
                HISTORY -> R.string.history
                SETTINGS, CONFIGURATION -> R.string.settings
                CAMERA -> R.string.camera
                PROCESS -> R.string.processing
                RESULT -> R.string.result
                STORY -> R.string.story
                STEP -> R.string.stages
                CORNER_EDITOR -> R.string.edit_corners
                CHAT -> R.string.chat_title
                else -> R.string.app_name
            }
            TopAppBar(
                title = { Text(stringResource(title), style = MaterialTheme.typography.titleLarge) },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.surface),
                navigationIcon = {
                    if (route !in listOf(null, HOME, HISTORY, SETTINGS, ONBOARDING, PROCESS)) {
                        IconButton(onClick = { nav.popBackStack() }) {
                            Icon(Icons.AutoMirrored.Outlined.ArrowBack, stringResource(R.string.back))
                        }
                    }
                },
            )
        },
        bottomBar = {
            if (tabs.any { it.route == route }) NavigationBar(containerColor = MaterialTheme.colorScheme.surfaceContainerLow) {
                tabs.forEach { tab ->
                    NavigationBarItem(
                        selected = tab.route == route, onClick = { nav.tab(tab.route) },
                        icon = tab.icon, label = { Text(stringResource(tab.label)) },
                    )
                }
            }
        },
    ) { padding ->
        NavHost(
            nav, start, Modifier.fillMaxSize().padding(padding).consumeWindowInsets(padding),
            enterTransition = { if (liveSettings.runMode != RunMode.Lesson &&
                (targetState.destination.route == PROCESS || initialState.destination.route == PROCESS)) androidx.compose.animation.EnterTransition.None else fadeIn(tween(320)) + slideInHorizontally(tween(380, easing = FastOutSlowInEasing)) { it / 9 } },
            exitTransition = { if (liveSettings.runMode != RunMode.Lesson &&
                (targetState.destination.route == PROCESS || initialState.destination.route == PROCESS)) androidx.compose.animation.ExitTransition.None else fadeOut(tween(170)) + slideOutHorizontally(tween(290)) { -it / 13 } },
            popEnterTransition = { fadeIn(tween(280)) + slideInHorizontally(tween(350, easing = FastOutSlowInEasing)) { -it / 10 } },
            popExitTransition = { fadeOut(tween(190)) + slideOutHorizontally(tween(310)) { it / 10 } },
        ) {
            composable(ONBOARDING) {
                LaunchedEffect(liveSettings.onboarded) {
                    if (liveSettings.onboarded) nav.navigate(HOME) { popUpTo(ONBOARDING) { inclusive = true } }
                }
                OnboardingScreen { model.finishOnboarding() }
            }
            composable(HOME) {
                HomeScreen(liveSettings.runMode, { nav.tab(SETTINGS) }, history?.firstOrNull(), { nav.navigate(CAMERA) }, pick,
                    { nav.navigate("result/$it") }, { nav.tab(HISTORY) }) { sample ->
                    model.sample(sample)
                    nav.navigate(PROCESS) { popUpTo(HOME); launchSingleTop = true }
                }
            }
            composable(STORY) { entry ->
                ScanContent(model, entry.arguments?.getString("id").orEmpty()) { scan ->
                    StoryScreen(scan) { nav.navigate("step/${scan.id}/$it") }
                }
            }
            composable(HISTORY) { HistoryScreen(history, { nav.navigate("result/$it") }, { nav.tab(HOME) }) }
            composable(SETTINGS) { SettingsScreen(liveSettings, model) }
            composable(CONFIGURATION) { SettingsScreen(liveSettings, model) }
            composable(CAMERA) {
                CaptureScreen(pick) { capture ->
                    model.import(Uri.fromFile(capture), capture)
                    nav.navigate(PROCESS) { popUpTo(CAMERA) { inclusive = true } }
                }
            }
            composable(PROCESS) {
                ProcessingScreen(processing, { nav.popBackStack(); model.dismissScan() }, model::retryScan) { id ->
                    nav.navigate("result/$id") { popUpTo(PROCESS) { inclusive = true } }
                    model.dismissScan()
                }
            }
            val idArgument = navArgument("id") { type = NavType.StringType }
            composable(RESULT, arguments = listOf(idArgument)) { entry ->
                ScanContent(model, entry.arguments?.getString("id").orEmpty()) { scan ->
                    ResultScreen(
                        scan, { nav.navigate("chat/${scan.id}") }, { index -> nav.navigate("step/${scan.id}/$index") },
                        { model.share(scan) }, { model.save(scan) },
                        { model.delete(scan) { if (nav.currentBackStackEntry == entry) nav.popBackStack() } },
                        { rotation -> model.reorient(scan, rotation); nav.navigate(PROCESS) },
                        { nav.navigate("corners/${scan.id}") }, { nav.navigate("story/${scan.id}") },
                    )
                }
            }
            composable(CORNER_EDITOR, arguments = listOf(idArgument)) { entry ->
                ScanContent(model, entry.arguments?.getString("id").orEmpty()) { scan ->
                    CornerEditor(scan) { corners ->
                        model.adjustCorners(scan, corners)
                        nav.navigate(PROCESS) { popUpTo(CORNER_EDITOR) { inclusive = true } }
                    }
                }
            }
            composable(STEP, arguments = listOf(idArgument, navArgument("stage") { type = NavType.IntType })) { entry ->
                val id = entry.arguments?.getString("id").orEmpty()
                ScanContent(model, id) { scan ->
                    StepScreen(scan, entry.arguments?.getInt("stage") ?: 0) { index ->
                        nav.navigate("step/$id/$index") { popUpTo(STEP) { inclusive = true } }
                    }
                }
            }
            composable(CHAT, arguments = listOf(idArgument)) { entry ->
                ScanContent(model, entry.arguments?.getString("id").orEmpty()) { scan ->
                    ChatScreen(scan, liveSettings, connected, model) { nav.navigate(CONFIGURATION) }
                }
            }
        }
    }
}

private fun NavHostController.tab(route: String) {
    navigate(route) {
        popUpTo(HOME) { saveState = true }
        launchSingleTop = true
        restoreState = true
    }
}

private data class ScanLoad(val loading: Boolean = true, val scan: Scan? = null, val failed: Boolean = false)

@Composable
private fun ScanContent(model: StudioViewModel, id: String, content: @Composable (Scan) -> Unit) {
    val data by produceState(ScanLoad(), id) {
        value = try {
            ScanLoad(false, model.scan(id))
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            ScanLoad(false, failed = true)
        }
    }
    when {
        data.loading -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) { CircularProgressIndicator() }
        data.scan != null -> content(checkNotNull(data.scan))
        else -> ScreenBody {
            InfoPanel(stringResource(if (data.failed) Problem.Storage.textRes else R.string.deleted_or_missing), error = data.failed)
        }
    }
}
