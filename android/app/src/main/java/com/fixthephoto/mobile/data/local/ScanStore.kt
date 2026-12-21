package com.fixthephoto.mobile.data.local

import com.fixthephoto.mobile.domain.RunMode

import android.content.Context
import android.net.Uri
import androidx.room.withTransaction
import com.fixthephoto.mobile.data.scan.OpenCvScanner
import com.fixthephoto.mobile.data.remote.modelEndpoint
import com.fixthephoto.mobile.domain.AppFailure
import com.fixthephoto.mobile.domain.ConversationRepository
import com.fixthephoto.mobile.domain.ConversationTurn
import com.fixthephoto.mobile.domain.Decision
import com.fixthephoto.mobile.domain.Delivery
import com.fixthephoto.mobile.domain.Comparison
import com.fixthephoto.mobile.domain.ComparisonAnswer
import com.fixthephoto.mobile.domain.DirectionEvidence
import com.fixthephoto.mobile.domain.ImageVariant
import com.fixthephoto.mobile.domain.ModelAccess
import com.fixthephoto.mobile.domain.PageCorner
import com.fixthephoto.mobile.domain.Preferences
import com.fixthephoto.mobile.domain.Problem
import com.fixthephoto.mobile.domain.Role
import com.fixthephoto.mobile.domain.Scan
import com.fixthephoto.mobile.domain.Stage
import com.fixthephoto.mobile.domain.Step
import java.io.File
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONException

internal class ScanStore(context: Context, private val database: ScanDatabase) : ConversationRepository {
    private val root = File(context.filesDir, "scans")
    private val scanner = OpenCvScanner(context)
    private val dao = database.dao()

    val history = dao.history().map { rows -> rows.map { it.domain(emptyList()) } }
    fun comparisons(scanId: String) = dao.messages(scanId).map { rows ->
        val questions = mutableListOf<MessageRow>()
        val answers = mutableMapOf<Long, MutableList<ComparisonAnswer>>()
        for (row in rows) {
            if (row.role == Role.User.name) {
                questions.add(row)
            } else {
                val parent = row.comparisonId.takeIf { it != 0L } ?: questions.lastOrNull()?.id ?: continue
                answers.getOrPut(parent) { mutableListOf() }.add(row.answer())
            }
        }
        questions.map { row -> Comparison(row.id, row.text, row.model, answers[row.id].orEmpty()) }
    }

    suspend fun get(scanId: String): Scan? = dao.scan(scanId)?.let { detail ->
        val directory = File(root, scanId)
        val stages = detail.steps.sortedBy { it.position }.mapNotNull { row ->
            val stage = Stage.entries.firstOrNull { it.name == row.stage } ?: return@mapNotNull null
            Step(stage, Decision.valueOf(row.decision), File(directory, row.before), File(directory, row.after),
                row.metric, row.evidence?.let(DirectionEvidence::valueOf), decodeCorners(row.corners), row.durationNanos)
        }
        detail.scan.domain(stages)
    }

    suspend fun process(
        uri: Uri,
        settings: Preferences,
        rotation: Int?,
        onInput: suspend (File) -> Unit,
        onStage: suspend (Stage) -> Unit,
        onStep: suspend (Step) -> Unit,
        manualCorners: List<PageCorner>? = null,
    ): Scan = withContext(Dispatchers.IO) {
        val folder = File(root, UUID.randomUUID().toString())
        if (!folder.mkdirs()) throw AppFailure(Problem.Storage)
        var saved = false
        try {
            val scan = scanner.scan(uri, folder, settings, rotation, onInput, onStage, onStep, manualCorners)
            withContext(NonCancellable) {
                database.withTransaction {
                    dao.insertScan(ScanRow(scan.id, scan.createdAt, if (scan.runMode == RunMode.Lesson) "Comparison" else scan.runMode.name, scan.original.name, scan.color.name, scan.totalNanos))
                    dao.insertSteps(scan.steps.mapIndexed { index, step ->
                        StepRow(scan.id, index, step.stage.name, step.decision.name, step.before.name, step.after.name, step.metric, step.evidence?.name, encodeCorners(step.corners), step.durationNanos)
                    })
                }
                saved = true
            }
            scan
        } finally {
            if (!saved) folder.deleteRecursively()
        }
    }

    suspend fun delete(scanId: String) = withContext(Dispatchers.IO + NonCancellable) {
        dao.deleteScan(scanId)
        File(root, scanId).deleteRecursively()
    }

    suspend fun recover() = withContext(Dispatchers.IO) {
        dao.interruptPending()
        val known = dao.ids().toHashSet()
        val cutoff = System.currentTimeMillis() - 24 * 60 * 60 * 1000L
        root.listFiles()?.filter { it.name !in known && it.lastModified() < cutoff }?.forEach { it.deleteRecursively() }
    }

    suspend fun startComparison(scanId: String, question: String, access: ModelAccess): List<ConversationTurn> =
        database.withTransaction {
            val questionId = dao.insertMessage(MessageRow(scanId = scanId, role = Role.User.name, text = question,
                delivery = Delivery.Complete.name, endpoint = modelEndpoint(access.endpoint)?.identity, model = access.model))
            ImageVariant.entries.map { variant ->
                val id = dao.insertMessage(MessageRow(scanId = scanId, role = Role.Assistant.name, text = "",
                    delivery = Delivery.Pending.name, comparisonId = questionId, variant = variant.name))
                ConversationTurn(id, variant, question)
            }
        }

    suspend fun retryAnswer(scanId: String, replyId: Long, access: ModelAccess): ConversationTurn =
        database.withTransaction {
            val reply = dao.message(scanId, replyId)
            if (reply?.role != Role.Assistant.name || reply.delivery != Delivery.Interrupted.name || reply.comparisonId == 0L) {
                throw AppFailure(Problem.Incomplete)
            }
            val question = dao.message(scanId, reply.comparisonId) ?: throw AppFailure(Problem.Incomplete)
            if (question.model != access.model || question.endpoint != modelEndpoint(access.endpoint)?.identity) {
                throw AppFailure(Problem.ModelChanged)
            }
            dao.updateMessage(replyId, "", Delivery.Pending.name)
            ConversationTurn(replyId, ImageVariant.valueOf(reply.variant), question.text)
        }

    suspend fun deleteComparison(scanId: String, questionId: Long) = database.withTransaction {
        if (dao.message(scanId, questionId)?.role == Role.User.name) {
            val nextId = dao.nextQuestion(scanId, questionId)
            dao.deleteComparison(scanId, questionId, nextId)
        }
    }

    suspend fun interruptReplies(ids: List<Long>) = dao.interruptReplies(ids)

    override suspend fun updateReply(id: Long, content: String, delivery: Delivery) = dao.updateMessage(id, content, delivery.name)

    private fun ScanRow.domain(steps: List<Step>): Scan {
        val directory = File(root, id)
        val run = RunMode.entries.firstOrNull { it.name == mode }
        return Scan(id, createdAt, mode != "Comparison" && run == null, File(directory, original),
            File(directory, color), steps, totalNanos, run ?: RunMode.Lesson)
    }

    private fun MessageRow.answer() =
        ComparisonAnswer(id, ImageVariant.valueOf(variant), text, Delivery.valueOf(delivery))
}

private fun encodeCorners(corners: List<PageCorner>): String? {
    if (corners.size != 4) return null
    return JSONArray().apply { corners.forEach { put(JSONArray().put(it.x).put(it.y)) } }.toString()
}

private fun decodeCorners(encoded: String?): List<PageCorner> {
    if (encoded == null) return emptyList()
    return try {
        val json = JSONArray(encoded)
        if (json.length() != 4) return emptyList()
        List(4) { index ->
            val point = json.getJSONArray(index)
            PageCorner(point.getDouble(0), point.getDouble(1))
        }.takeIf { corners -> corners.all { it.x in 0.0..1.0 && it.y in 0.0..1.0 } }.orEmpty()
    } catch (_: JSONException) {
        emptyList()
    }
}
