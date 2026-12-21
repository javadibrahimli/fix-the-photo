package com.fixthephoto.mobile.data.remote

import com.fixthephoto.mobile.domain.ModelProvider
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull

internal data class ModelEndpoint(val address: HttpUrl, val provider: ModelProvider, val nativeGemini: Boolean) {
    val identity: String get() = address.toString()

    // Gemini's native and compatibility paths accept the same Google AI Studio key.
    val credentialScope: String get() = if (provider == ModelProvider.Gemini) {
        checkNotNull(ModelProvider.Gemini.endpoint)
    } else identity

    fun modelId(input: String): String? {
        val trimmed = input.trim()
        val value = if (nativeGemini) trimmed.removePrefix("models/") else trimmed
        val valid = if (nativeGemini) GEMINI_MODEL.matches(value) else value.isNotEmpty() &&
            value.length <= 160 && value.none { it.isWhitespace() || it.isISOControl() }
        return value.takeIf { valid }
    }

    fun requestUrl(model: String): HttpUrl = if (nativeGemini) {
        address.newBuilder().addPathSegment("models").addPathSegment("$model:streamGenerateContent")
            .addQueryParameter("alt", "sse").build()
    } else address

    private companion object {
        val GEMINI_MODEL = Regex("[A-Za-z0-9][A-Za-z0-9._-]{0,159}")
    }
}

internal fun modelEndpoint(endpoint: String): ModelEndpoint? {
    val url = endpoint.trim().toHttpUrlOrNull() ?: return null
    if (!url.isHttps || url.username.isNotEmpty() || url.password.isNotEmpty() || url.query != null || url.fragment != null) return null
    val path = url.encodedPath.trimEnd('/')
    val google = url.host == "generativelanguage.googleapis.com" && url.port == 443
    val openRouter = url.host == "openrouter.ai" && url.port == 443
    if (google && path in listOf("", "/v1", "/v1beta")) {
        val version = if (path == "/v1") path else "/v1beta"
        return ModelEndpoint(url.newBuilder().encodedPath(version).build(), ModelProvider.Gemini, true)
    }
    val full = if (path.endsWith("/chat/completions")) path else "$path/chat/completions"
    val provider = when {
        google && full in listOf("/v1beta/openai/chat/completions", "/v1/openai/chat/completions") -> ModelProvider.Gemini
        openRouter && full == "/api/v1/chat/completions" -> ModelProvider.OpenRouter
        url.host == "api.groq.com" && url.port == 443 && full == "/openai/v1/chat/completions" -> ModelProvider.Groq
        url.host == "api.mistral.ai" && url.port == 443 && full == "/v1/chat/completions" -> ModelProvider.Mistral
        else -> ModelProvider.Custom
    }
    return ModelEndpoint(url.newBuilder().encodedPath(full).build(), provider, false)
}

/** v2 authenticated the ciphertext using the full Chat Completions URL. */
internal fun completionsUrl(endpoint: String): HttpUrl? {
    val url = endpoint.trim().toHttpUrlOrNull() ?: return null
    if (!url.isHttps || url.username.isNotEmpty() || url.password.isNotEmpty() || url.query != null || url.fragment != null) return null
    val path = url.encodedPath.trimEnd('/')
    return url.newBuilder().encodedPath(if (path.endsWith("/chat/completions")) path else "$path/chat/completions").build()
}
