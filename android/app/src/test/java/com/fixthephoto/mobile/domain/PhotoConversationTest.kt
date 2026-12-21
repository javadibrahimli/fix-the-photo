package com.fixthephoto.mobile.domain

import java.io.File
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PhotoConversationTest {
    @Test fun cancelledResponseKeepsPartialAnswer() = runBlocking {
        val saved = RecordingRepository()
        val received = CompletableDeferred<Unit>()
        val model = object : VisionModel {
            override fun stream(access: ModelAccess, image: File, conversation: List<Message>): Flow<String> = flow {
                emit("Partial answer")
                received.complete(Unit)
                awaitCancellation()
            }
        }
        val conversation = PhotoConversation(saved, model)
        val file = File("color.jpg")
        val scan = Scan("scan", 0, false, file, file, emptyList())
        val job = launch {
            conversation.answer(scan, ModelAccess("https://example.com/v1", "vision", "test"), ConversationTurn(1, ImageVariant.Processed, "Question")) { _, _ -> }
        }
        received.await()
        job.cancelAndJoin()
        assertTrue(job.isCancelled)
        assertEquals("Partial answer" to Delivery.Interrupted, saved.reply)
    }

    @Test fun theTwoRequestsUseDifferentImagesAndTheSameIndependentQuestion() = runBlocking {
        val saved = RecordingRepository()
        val requests = mutableListOf<Triple<File, String, List<Message>>>()
        val model = object : VisionModel {
            override fun stream(access: ModelAccess, image: File, conversation: List<Message>): Flow<String> = flow {
                requests.add(Triple(image, access.model, conversation))
                emit("Answer for ${image.name}")
            }
        }
        val conversation = PhotoConversation(saved, model)
        val original = File("original.jpg")
        val processed = File("rectified.jpg")
        val scan = Scan("scan", 0, false, original, processed, emptyList())
        val access = ModelAccess("https://example.com/v1", "vision", "test")
        conversation.answer(scan, access, ConversationTurn(1, ImageVariant.Original, "Same question")) { _, _ -> }
        conversation.answer(scan, access, ConversationTurn(2, ImageVariant.Processed, "Same question")) { _, _ -> }
        val question = listOf(Message(role = Role.User, text = "Same question"))
        assertEquals(listOf(Triple(original, "vision", question), Triple(processed, "vision", question)), requests)
        assertEquals("Answer for rectified.jpg" to Delivery.Complete, saved.reply)
    }

    private class RecordingRepository : ConversationRepository {
        var reply: Pair<String, Delivery>? = null

        override suspend fun updateReply(id: Long, content: String, delivery: Delivery) {
            reply = content to delivery
        }
    }
}
