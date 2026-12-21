package com.fixthephoto.mobile.data.remote

import android.graphics.BitmapFactory
import android.util.Base64
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.fixthephoto.mobile.domain.ModelAccess
import com.fixthephoto.mobile.domain.ModelPreset
import kotlinx.coroutines.runBlocking
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okio.Buffer
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class VisionConnectionTest {
    @Test fun testsGeminiWithAGeneratedImageAndReadsItsTextStream() = runBlocking {
        val config = ModelPreset.Gemini35
        val mock = OkHttpClient.Builder().addInterceptor { chain ->
            val request = chain.request()
            val buffer = Buffer()
            checkNotNull(request.body).writeTo(buffer)
            val part = JSONObject(buffer.readUtf8()).getJSONArray("contents")
                .getJSONObject(0).getJSONArray("parts").getJSONObject(1).getJSONObject("inline_data")
            val jpeg = Base64.decode(part.getString("data"), Base64.NO_WRAP)
            val square = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size)
            assertNotNull(square)
            assertEquals(96, square.width)
            assertEquals(96, square.height)
            square.recycle()
            assertEquals("test-key", request.header("x-goog-api-key"))
            val stream = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Blue\"}]},\"finishReason\":\"STOP\"}]}\n\n"
            Response.Builder().request(request).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                .body(stream.toResponseBody("text/event-stream".toMediaType())).build()
        }.build()
        VisionClient(mock).testVision(ModelAccess(config.endpoint, config.id, "test-key"))
    }
}
