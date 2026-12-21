package com.fixthephoto.mobile.ui

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import android.view.Surface
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalIconToggleButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.fixthephoto.mobile.R
import com.fixthephoto.mobile.domain.Problem
import java.io.File
import java.io.IOException

@Composable
internal fun CaptureScreen(
    onGallery: () -> Unit,
    onCapture: (File) -> Unit,
) {
    val context = LocalContext.current
    fun hasPermission() = ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
    var granted by remember { mutableStateOf(hasPermission()) }
    var asked by rememberSaveable { mutableStateOf(false) }
    val request = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { result ->
        granted = result
    }
    LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { granted = hasPermission() }
    LaunchedEffect(Unit) {
        if (!granted && !asked) {
            asked = true
            request.launch(Manifest.permission.CAMERA)
        }
    }
    if (granted) {
        Viewfinder(onGallery, onCapture)
    } else {
        ScreenBody {
            Heading(stringResource(R.string.camera_permission), stringResource(R.string.camera_permission_body))
            Button(onClick = { request.launch(Manifest.permission.CAMERA) }) { Text(stringResource(R.string.camera_permission)) }
            TextButton(onClick = {
                context.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", context.packageName, null)))
            }) { Text(stringResource(R.string.camera_settings)) }
            OutlinedButton(onClick = onGallery) { Text(stringResource(R.string.pick)) }
        }
    }
}

@Composable
private fun Viewfinder(onGallery: () -> Unit, onCapture: (File) -> Unit) {
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current
    val executor = remember(context) { ContextCompat.getMainExecutor(context) }
    val view = remember(context) { PreviewView(context).apply { implementationMode = PreviewView.ImplementationMode.COMPATIBLE } }
    val callback by rememberUpdatedState(onCapture)
    val imageCapture = remember { ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY).build() }
    var camera by remember { mutableStateOf<Camera?>(null) }
    var error by remember { mutableStateOf<Problem?>(null) }
    var capturing by remember { mutableStateOf(false) }
    var torch by remember { mutableStateOf(false) }
    var attached by remember { mutableStateOf(false) }

    DisposableEffect(lifecycle, view) {
        var disposed = false
        attached = true
        val future = ProcessCameraProvider.getInstance(context)
        var provider: ProcessCameraProvider? = null
        val preview = Preview.Builder().build().apply { setSurfaceProvider(view.surfaceProvider) }
        future.addListener({
            if (!disposed) {
                try {
                    provider = future.get()
                    val lifecycleProvider = checkNotNull(provider)
                    val selector = if (lifecycleProvider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA))
                        CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
                    camera = lifecycleProvider.bindToLifecycle(lifecycle, selector, preview, imageCapture)
                } catch (_: Exception) {
                    error = Problem.Camera
                }
            }
        }, executor)
        onDispose {
            disposed = true
            attached = false
            camera?.cameraControl?.enableTorch(false)
            provider?.unbind(preview, imageCapture)
        }
    }

    fun capture() {
        if (camera == null || capturing) return
        error = null
        val file = try {
            val directory = File(context.cacheDir, "capture").apply { mkdirs() }
            val cutoff = System.currentTimeMillis() - 24 * 60 * 60 * 1000L
            directory.listFiles()?.filter { it.lastModified() < cutoff }?.forEach { it.delete() }
            File.createTempFile("capture-", ".jpg", directory)
        } catch (_: IOException) {
            error = Problem.Storage
            return
        }
        capturing = true
        imageCapture.targetRotation = view.display?.rotation ?: Surface.ROTATION_0
        imageCapture.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(), executor,
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    if (attached) {
                        capturing = false
                        callback(file)
                    } else file.delete()
                }
                override fun onError(exception: ImageCaptureException) {
                    file.delete()
                    if (attached) {
                        capturing = false
                        error = Problem.Camera
                    }
                }
            })
    }

    ScreenBody(Modifier.fillMaxSize()) {
        Box(Modifier.weight(1f).fillMaxWidth().heightIn(min = 120.dp).clip(cardShape).background(Color(0xFF15132B)),
            contentAlignment = Alignment.Center) {
            AndroidView(factory = { view }, modifier = Modifier.fillMaxSize())
            if (camera == null && error == null) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    CircularProgressIndicator(color = lightTrace)
                    Text(stringResource(R.string.camera_loading), color = Color.White)
                }
            }
            if (camera != null) FramingGuide(
                Modifier.fillMaxSize(0.76f), lightTrace, guideLines = true,
            )
            if (camera?.cameraInfo?.hasFlashUnit() == true) {
                FilledTonalIconToggleButton(
                    checked = torch,
                    onCheckedChange = { torch = it; camera?.cameraControl?.enableTorch(it) },
                    modifier = Modifier.align(Alignment.TopEnd).padding(10.dp),
                ) { Icon(painterResource(R.drawable.ic_torch), stringResource(R.string.camera_flash)) }
            }
        }
        if (error != null) InfoPanel(stringResource(checkNotNull(error).textRes), error = true)
        else Text(stringResource(R.string.camera_guide), color = MaterialTheme.colorScheme.onSurfaceVariant)
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedButton(onClick = onGallery, enabled = !capturing) {
                Icon(painterResource(R.drawable.ic_gallery), stringResource(R.string.pick))
            }
            Button(onClick = ::capture, modifier = Modifier.weight(1f), enabled = camera != null && !capturing) {
                Icon(painterResource(R.drawable.ic_camera), null, Modifier.padding(end = 8.dp).size(20.dp))
                Text(stringResource(if (capturing) R.string.camera_capture_busy else R.string.capture_now))
            }
        }
    }
}
