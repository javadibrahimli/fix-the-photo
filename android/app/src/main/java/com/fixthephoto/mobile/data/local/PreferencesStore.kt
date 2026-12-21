package com.fixthephoto.mobile.data.local

import com.fixthephoto.mobile.domain.RunMode

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import com.fixthephoto.mobile.data.remote.ModelEndpoint
import com.fixthephoto.mobile.data.remote.completionsUrl
import com.fixthephoto.mobile.data.remote.modelEndpoint
import com.fixthephoto.mobile.domain.AppFailure
import com.fixthephoto.mobile.domain.ModelAccess
import com.fixthephoto.mobile.domain.GeometryMode
import com.fixthephoto.mobile.domain.PageMode
import com.fixthephoto.mobile.domain.OrientationMode
import com.fixthephoto.mobile.domain.Preferences
import com.fixthephoto.mobile.domain.Problem
import com.fixthephoto.mobile.domain.ThemeMode
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

internal class PreferencesStore(context: Context) {
    private val prefs = context.getSharedPreferences("preferences", Context.MODE_PRIVATE)
    private val lock = Mutex()
    private val state = MutableStateFlow(read())
    val settings = state.asStateFlow()

    suspend fun saveModel(endpoint: String, model: String, newKey: String?, clearKey: Boolean) = edit {
        val config = modelEndpoint(endpoint) ?: throw AppFailure(Problem.Configuration)
        val id = if (model.isBlank()) "" else config.modelId(model) ?: throw AppFailure(Problem.Configuration)
        validateKey(newKey)
        val old = legacyCredential()
        if (old != null) {
            val legacySlot = keySlot(old.scope)
            if (!prefs.contains(legacySlot) && (old.scope != config.credentialScope || !clearKey && newKey == null)) {
                val key = try { decrypt(old.ciphertext, old.aad) } catch (_: Exception) { null }
                if (key != null) putString(legacySlot, encrypt(key, old.scope))
            }
            remove("credential")
        }
        putString("endpoint", endpoint)
        putString("model", id)
        val slot = keySlot(config.credentialScope)
        when {
            clearKey -> remove(slot)
            newKey != null -> putString(slot, encrypt(newKey, config.credentialScope))
        }
    }

    suspend fun modelAccess(): ModelAccess = withContext(Dispatchers.IO) {
        lock.withLock {
            val current = state.value
            access(current.endpoint, current.model, null)
        }
    }

    suspend fun connectionAccess(endpoint: String, model: String, key: String?): ModelAccess = withContext(Dispatchers.IO) {
        lock.withLock { access(endpoint, model, key) }
    }

    private fun access(endpoint: String, model: String, key: String?): ModelAccess {
        val service = modelEndpoint(endpoint) ?: throw AppFailure(Problem.Configuration)
        val id = service.modelId(model) ?: throw AppFailure(Problem.Configuration)
        validateKey(key)
        val credential = key ?: readKey(service)
        return ModelAccess(endpoint, id, credential)
    }

    private fun readKey(service: ModelEndpoint): String {
        val scope = service.credentialScope
        val stored = prefs.getString(keySlot(scope), null)
        val legacy = legacyCredential()?.takeIf { it.scope == scope }
        if (stored == null && legacy == null) throw AppFailure(Problem.MissingKey)
        return try {
            if (stored != null) decrypt(stored, scope) else decrypt(checkNotNull(legacy).ciphertext, legacy.aad)
        } catch (e: Exception) {
            throw AppFailure(Problem.Authentication, e)
        }
    }

    private fun validateKey(key: String?) {
        if (key != null && (key.isEmpty() || key.length > 4096 || key.any { it.code !in 33..126 })) {
            throw AppFailure(Problem.Configuration)
        }
    }

    private data class LegacyCredential(val scope: String, val aad: String, val ciphertext: String)

    private fun legacyCredential(): LegacyCredential? {
        val ciphertext = prefs.getString("credential", null) ?: return null
        val endpoint = prefs.getString("endpoint", null) ?: LEGACY_ENDPOINT
        val scope = modelEndpoint(endpoint)?.credentialScope ?: return null
        val aad = completionsUrl(endpoint)?.toString() ?: return null
        return LegacyCredential(scope, aad, ciphertext)
    }

    private fun keySlot(scope: String) = "key:$scope"

    suspend fun theme(mode: ThemeMode) = edit { putString("theme", mode.name) }
    suspend fun size(value: Int) = edit { putInt("size", value.coerceIn(1200, 2600)) }
    suspend fun quality(value: Int) = edit { putInt("quality", value.coerceIn(70, 95)) }
    suspend fun runMode(value: RunMode) = edit { putString("runMode", value.name) }
    suspend fun pageMode(value: PageMode) = edit { putString("pageMode", value.name) }
    suspend fun geometry(value: GeometryMode) = edit { putString("geometry", value.name) }
    suspend fun orientation(value: OrientationMode) = edit { putString("orientation", value.name) }
    suspend fun backup(value: Boolean) = edit { putBoolean("localBackup", value) }
    suspend fun finishOnboarding() = edit { putBoolean("onboarded", true) }

    private suspend fun edit(update: android.content.SharedPreferences.Editor.() -> Unit): Unit = withContext(Dispatchers.IO) {
        lock.withLock {
            try {
                if (!prefs.edit().apply(update).commit()) throw AppFailure(Problem.Storage)
                state.value = read()
            } catch (e: AppFailure) {
                throw e
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                throw AppFailure(Problem.Storage, e)
            }
        }
    }

    private fun read(): Preferences {
        val defaults = Preferences()
        val saved = prefs.all.keys.filter { it.startsWith("key:") }.map { it.removePrefix("key:") }.toMutableSet()
        legacyCredential()?.let { saved.add(it.scope) }
        val previousEndpoint = prefs.getString("endpoint", null)
        val previousModel = prefs.getString("model", null)
        val useDefault = previousEndpoint == null ||
            (previousEndpoint == LEGACY_ENDPOINT && previousModel.isNullOrBlank() && saved.isEmpty())
        val endpoint = if (useDefault) defaults.endpoint else checkNotNull(previousEndpoint)
        val model = if (useDefault) defaults.model else previousModel.orEmpty()
        return Preferences(
            endpoint = endpoint, model = model, hasKey = modelEndpoint(endpoint)?.credentialScope in saved,
            credentialScopes = saved,
            theme = ThemeMode.entries.firstOrNull { it.name == prefs.getString("theme", null) } ?: ThemeMode.System,
            maxSide = prefs.getInt("size", 2200), quality = prefs.getInt("quality", 90),
            onboarded = prefs.getBoolean("onboarded", false),
            runMode = RunMode.entries.firstOrNull { it.name == prefs.getString("runMode", null) } ?: RunMode.Lesson,
            pageMode = PageMode.entries.firstOrNull { it.name == prefs.getString("pageMode", null) } ?: PageMode.All,
            geometry = GeometryMode.entries.firstOrNull { it.name == prefs.getString("geometry", null) }
                ?: GeometryMode.Perspective,
            orientation = OrientationMode.entries.firstOrNull { it.name == prefs.getString("orientation", null) }
                ?: OrientationMode.Fusion,
            localBackup = prefs.getBoolean("localBackup", true),
        )
    }

    private fun keystore() = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }

    private fun encrypt(value: String, binding: String): String {
        val key = keystore().getKey(KEY_ALIAS, null) as? SecretKey ?: KeyGenerator.getInstance(
            KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore",
        ).apply {
            init(KeyGenParameterSpec.Builder(KEY_ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build())
        }.generateKey()
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key)
        cipher.updateAAD(binding.toByteArray())
        return Base64.encodeToString(cipher.iv + cipher.doFinal(value.toByteArray()), Base64.NO_WRAP)
    }

    private fun decrypt(value: String, binding: String): String {
        val key = keystore().getKey(KEY_ALIAS, null) as SecretKey
        val bytes = Base64.decode(value, Base64.NO_WRAP)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, bytes, 0, 12))
        cipher.updateAAD(binding.toByteArray())
        return cipher.doFinal(bytes, 12, bytes.size - 12).decodeToString()
    }

    private companion object {
        const val KEY_ALIAS = "fixphoto.model-access.v1"
        const val LEGACY_ENDPOINT = "https://api.openai.com/v1"
    }
}
