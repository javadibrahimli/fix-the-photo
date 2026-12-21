package com.fixthephoto.mobile.data.remote

import com.fixthephoto.mobile.domain.AppFailure
import com.fixthephoto.mobile.domain.Message
import com.fixthephoto.mobile.domain.ModelAccess
import com.fixthephoto.mobile.domain.ModelPreset
import com.fixthephoto.mobile.domain.ModelProvider
import com.fixthephoto.mobile.domain.Problem
import com.fixthephoto.mobile.domain.Role
import okio.Buffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test
import org.json.JSONObject

class VisionProtocolTest {
    @Test fun normalizesChatCompletionsEndpoints() {
        assertEquals("https://api.example.org/v1/chat/completions", completionsUrl("https://api.example.org/v1/").toString())
        assertEquals("https://api.example.org/v1/chat/completions", completionsUrl("https://api.example.org/v1/chat/completions/").toString())
        assertNull(completionsUrl("http://api.example.org/v1"))
        assertNull(completionsUrl("https://user:password@api.example.org/v1"))
        assertNull(completionsUrl("https://api.example.org/v1?key=value"))
    }

    @Test fun sendsTheImageOnceAndRetainsCompletedConversationContext() {
        val json = requestJson("vision", "data:image/jpeg;base64,abc", listOf(
            Message(role = Role.User, text = "What is the title?"),
            Message(role = Role.Assistant, text = "Revenue"),
            Message(role = Role.User, text = "Hangi yıllar var?"),
        ))
        assertEquals(true, json.getBoolean("stream"))
        val messages = json.getJSONArray("messages")
        assertEquals("Revenue", messages.getJSONObject(2).getString("content"))
        val latest = messages.getJSONObject(3).getJSONArray("content")
        assertEquals("Hangi yıllar var?", latest.getJSONObject(0).getString("text"))
        assertEquals("data:image/jpeg;base64,abc", latest.getJSONObject(1).getJSONObject("image_url").getString("url"))
    }

    @Test fun streamsUnicodeFromMultilineEventsAndIgnoresKeepalives() {
        val body = Buffer().writeUtf8(
            ": heartbeat\r\n\r\n" +
                "data: {\"choices\":[\r\ndata: {\"delta\":{\"content\":\"İlk \"}}]}\r\n\r\n" +
                "data: {\"choices\":[{\"delta\":{\"content\":\"yanıt\"}}]}\n\n" +
                "data: {\"choices\":[]}\n\n" +
                "data: [DONE]\n\n",
        )
        val chunks = mutableListOf<String>()
        consumeStream(body) { chunks.add(it) }
        assertEquals(listOf("İlk ", "yanıt"), chunks)
    }

    @Test fun completionCanBeSignalledByStopOrDone() {
        val body = Buffer().writeUtf8("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
        val chunks = mutableListOf<String>()
        consumeStream(body) { chunks.add(it) }
        assertEquals(emptyList<String>(), chunks)
    }

    @Test fun prematureEofKeepsEmittedTextAndReportsIncomplete() {
        val chunks = mutableListOf<String>()
        val body = Buffer().writeUtf8("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n")
        val failure = assertThrows(AppFailure::class.java) { consumeStream(body) { chunks.add(it) } }
        assertEquals(listOf("partial"), chunks)
        assertEquals(Problem.Incomplete, failure.problem)
    }

    @Test fun geminiUsesNativeImagePayloadAndHeader() {
        val preset = ModelPreset.Gemini35
        val endpoint = checkNotNull(modelEndpoint(preset.endpoint))
        val request = visionRequest(endpoint, ModelAccess(preset.endpoint, "models/${preset.id}", "test-key"), "abc",
            listOf(Message(role = Role.User, text = "What is the title?")))
        assertEquals("https://generativelanguage.googleapis.com/v1beta/models/${preset.id}:streamGenerateContent?alt=sse", request.url.toString())
        assertEquals("test-key", request.header("x-goog-api-key"))
        assertNull(request.header("Authorization"))
        val buffer = Buffer()
        checkNotNull(request.body).writeTo(buffer)
        val payload = JSONObject(buffer.readUtf8())
        val image = payload.getJSONArray("contents").getJSONObject(0).getJSONArray("parts").getJSONObject(1)
            .getJSONObject("inline_data")
        assertEquals("image/jpeg", image.getString("mime_type"))
        assertEquals("abc", image.getString("data"))
    }

    @Test fun openRouterModelsStayPinnedAndGoogleKeysShareOnlyOfficialPaths() {
        val preset = ModelPreset.Gemma4
        val endpoint = checkNotNull(modelEndpoint(preset.endpoint))
        val request = visionRequest(endpoint, ModelAccess(preset.endpoint, preset.id, "test-key"), "abc",
            listOf(Message(role = Role.User, text = "Read this")))
        assertEquals("https://openrouter.ai/api/v1/chat/completions", request.url.toString())
        assertEquals("Bearer test-key", request.header("Authorization"))
        val body = Buffer()
        checkNotNull(request.body).writeTo(body)
        assertEquals(preset.id, JSONObject(body.readUtf8()).getString("model"))
        val native = modelEndpoint(ModelPreset.Gemini35.endpoint)
        assertEquals(native?.credentialScope,
            modelEndpoint("https://generativelanguage.googleapis.com/v1beta/openai/")?.credentialScope)
        assertEquals(ModelProvider.Custom,
            modelEndpoint("https://example.org/generativelanguage.googleapis.com/v1beta")?.provider)
    }

    @Test fun geminiStreamsOnlyAnswerPartsAndEndsWithoutOpenAiSentinel() {
        val events = listOf(
            """{"candidates":[{"content":{"parts":[{"thought":true,"text":"working"},{"text":"İlk "}]}}]}""",
            """{"candidates":[{"content":{"parts":[{"text":"yanıt"}]},"finishReason":"STOP"}]}""",
        )
        val buffer = Buffer().writeUtf8(events.joinToString("") { "data: $it\n\n" })
        val chunks = mutableListOf<String>()
        consumeStream(buffer, gemini = true) { chunks.add(it) }
        assertEquals(listOf("İlk ", "yanıt"), chunks)
    }

    @Test fun reportsInvalidKeysMissingModelsAndAccountQuotasSeparately() {
        assertEquals(Problem.Authentication, providerProblem(400, ModelProvider.Gemini, """{"reason":"API_KEY_INVALID"}"""))
        assertEquals(Problem.ProviderAccess, providerProblem(403, ModelProvider.Gemini))
        assertEquals(Problem.ModelUnavailable, providerProblem(404, ModelProvider.OpenRouter))
        assertEquals(Problem.RateLimit, providerProblem(429, ModelProvider.Gemini))
        assertEquals(Problem.QuotaOrBilling, providerProblem(402, ModelProvider.OpenRouter))
    }
}
