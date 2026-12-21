package com.fixthephoto.mobile.domain

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

internal data class ConversationTurn(val replyId: Long, val variant: ImageVariant, val question: String)

internal interface ConversationRepository {
    suspend fun updateReply(id: Long, content: String, delivery: Delivery)
}

internal class PhotoConversation(
    private val repository: ConversationRepository,
    private val model: VisionModel,
) {
    suspend fun answer(
        scan: Scan, access: ModelAccess, turn: ConversationTurn, onDelta: (Long, String) -> Unit,
    ) {
        val reply = StringBuilder()
        var delivery = Delivery.Interrupted
        try {
            currentCoroutineContext().ensureActive()
            onDelta(turn.replyId, "")
            var lastDisplay = 0L
            var lastSave = System.nanoTime()
            val image = if (turn.variant == ImageVariant.Original) scan.original else scan.color
            model.stream(access, image, listOf(Message(role = Role.User, text = turn.question))).collect { chunk ->
                reply.append(chunk.take((MAX_REPLY - reply.length).coerceAtLeast(0)))
                val now = System.nanoTime()
                if (now - lastDisplay >= DISPLAY_INTERVAL) {
                    onDelta(turn.replyId, reply.toString())
                    lastDisplay = now
                }
                if (now - lastSave >= SAVE_INTERVAL) {
                    storage { repository.updateReply(turn.replyId, reply.toString(), Delivery.Pending) }
                    lastSave = now
                }
                if (reply.length >= MAX_REPLY) throw AppFailure(Problem.Incomplete)
            }
            if (reply.isBlank()) throw AppFailure(Problem.EmptyResponse)
            delivery = Delivery.Complete
        } finally {
            withContext(NonCancellable) {
                storage { repository.updateReply(turn.replyId, reply.toString(), delivery) }
            }
        }
    }

    private suspend fun <T> storage(request: suspend () -> T): T = try {
        request()
    } catch (e: CancellationException) {
        throw e
    } catch (e: AppFailure) {
        throw e
    } catch (e: Exception) {
        throw AppFailure(Problem.Storage, e)
    }

    private companion object {
        const val MAX_REPLY = 80_000
        const val DISPLAY_INTERVAL = 33_000_000L
        const val SAVE_INTERVAL = 750_000_000L
    }
}
