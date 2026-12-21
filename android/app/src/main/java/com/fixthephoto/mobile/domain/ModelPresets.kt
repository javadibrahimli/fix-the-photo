package com.fixthephoto.mobile.domain

enum class ModelProvider(val endpoint: String?, val keysUrl: String?) {
    Gemini("https://generativelanguage.googleapis.com/v1beta", "https://aistudio.google.com/apikey"),
    OpenRouter("https://openrouter.ai/api/v1", "https://openrouter.ai/settings/keys"),
    Groq("https://api.groq.com/openai/v1", "https://console.groq.com/keys"),
    Mistral("https://api.mistral.ai/v1", "https://console.mistral.ai/api-keys/"),
    Custom(null, null),
}

enum class ModelPreset(val provider: ModelProvider, val title: String, val id: String, val freeQuota: Boolean = true) {
    Gemini35(ModelProvider.Gemini, "Gemini 3.5 Flash-Lite", "gemini-3.5-flash-lite"),
    Gemini31(ModelProvider.Gemini, "Gemini 3.1 Flash-Lite", "gemini-3.1-flash-lite"),
    Gemma4(ModelProvider.OpenRouter, "Gemma 4 26B A4B", "google/gemma-4-26b-a4b-it:free"),
    Nemotron(ModelProvider.OpenRouter, "Nemotron 3 Nano Omni", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"),
    Qwen38(ModelProvider.Groq, "Qwen 3.8 27B", "qwen/qwen3.8-27b"),
    Ministral(ModelProvider.Mistral, "Ministral 3 8B", "ministral-8b-2512", freeQuota = false);

    val endpoint: String get() = checkNotNull(provider.endpoint)
}
