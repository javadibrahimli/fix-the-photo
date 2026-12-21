package com.fixthephoto.mobile

import android.os.Bundle
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.activity.compose.setContent
import androidx.compose.runtime.SideEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.fixthephoto.mobile.ui.StudioApp
import com.fixthephoto.mobile.ui.StudioTheme
import com.fixthephoto.mobile.ui.StudioViewModel
import com.fixthephoto.mobile.ui.darkTheme

class MainActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Keep explicit language choices, including a later return to system language.
        val defaults = getSharedPreferences("launch_defaults", MODE_PRIVATE)
        if (!defaults.getBoolean("locale_set", false)) {
            defaults.edit().putBoolean("locale_set", true).apply()
            if (androidx.appcompat.app.AppCompatDelegate.getApplicationLocales().isEmpty) {
                androidx.appcompat.app.AppCompatDelegate.setApplicationLocales(
                    androidx.core.os.LocaleListCompat.forLanguageTags("en")
                )
            }
        }
        enableEdgeToEdge()
        setContent {
            val model: StudioViewModel = viewModel()
            val settings = model.settings.collectAsStateWithLifecycle().value
            val dark = darkTheme(settings.theme)
            SideEffect {
                enableEdgeToEdge(
                    statusBarStyle = SystemBarStyle.auto(android.graphics.Color.TRANSPARENT, android.graphics.Color.TRANSPARENT) { dark },
                    navigationBarStyle = SystemBarStyle.auto(0xFFF2F0F9.toInt(), 0xFF1B182B.toInt()) { dark },
                )
            }
            StudioTheme(settings.theme) { StudioApp(model, settings) }
        }
    }
}
