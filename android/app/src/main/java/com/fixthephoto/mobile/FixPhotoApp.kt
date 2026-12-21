package com.fixthephoto.mobile

import android.app.Application
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import androidx.room.Room
import com.fixthephoto.mobile.data.local.PhotoExports
import com.fixthephoto.mobile.data.local.PreferencesStore
import com.fixthephoto.mobile.data.local.ScanDatabase
import com.fixthephoto.mobile.data.local.ScanStore
import com.fixthephoto.mobile.data.local.comparisonMigration
import com.fixthephoto.mobile.data.local.cornersMigration
import com.fixthephoto.mobile.data.local.timingMigration
import com.fixthephoto.mobile.data.remote.VisionClient
import com.fixthephoto.mobile.domain.PhotoConversation
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.async

class FixPhotoApp : Application() {
    internal lateinit var services: AppServices
        private set

    override fun onCreate() {
        super.onCreate()
        services = AppServices(this)
    }
}

internal class AppServices(app: Application) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val database = Room.databaseBuilder(app, ScanDatabase::class.java, "fixphoto.db").addMigrations(comparisonMigration, cornersMigration, timingMigration).build()
    private val connectivity = app.getSystemService(ConnectivityManager::class.java)
    val scans = ScanStore(app, database)
    val preferences = PreferencesStore(app)
    val exports = PhotoExports(app)
    val vision = VisionClient()
    val conversation = PhotoConversation(scans, vision)
    val recovery = scope.async { scans.recover() }

    fun online(): Boolean = connectivity.getNetworkCapabilities(connectivity.activeNetwork)
        ?.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) == true

    val connectivityChanges = callbackFlow {
        val listener = object : ConnectivityManager.NetworkCallback() {
            override fun onAvailable(network: Network) { trySend(online()) }
            override fun onLost(network: Network) { trySend(online()) }
            override fun onCapabilitiesChanged(network: Network, networkCapabilities: NetworkCapabilities) { trySend(online()) }
        }
        connectivity.registerDefaultNetworkCallback(listener)
        trySend(online())
        awaitClose { connectivity.unregisterNetworkCallback(listener) }
    }.distinctUntilChanged()
}
