package com.fixthephoto.mobile.ui

import com.fixthephoto.mobile.domain.RunMode

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.fixthephoto.mobile.FixPhotoApp
import com.fixthephoto.mobile.domain.AppFailure
import com.fixthephoto.mobile.domain.Preferences
import com.fixthephoto.mobile.domain.Problem
import com.fixthephoto.mobile.domain.Scan
import com.fixthephoto.mobile.domain.Stage
import com.fixthephoto.mobile.domain.GeometryMode
import com.fixthephoto.mobile.domain.PageMode
import com.fixthephoto.mobile.domain.Comparison
import com.fixthephoto.mobile.domain.OrientationMode
import com.fixthephoto.mobile.domain.ModelAccess
import com.fixthephoto.mobile.domain.PageCorner
import com.fixthephoto.mobile.domain.Decision
import com.fixthephoto.mobile.domain.ConversationTurn
import com.fixthephoto.mobile.domain.Step
import com.fixthephoto.mobile.domain.ThemeMode
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.withContext
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

internal sealed interface Processing {
    data object Idle : Processing
    data class Working(val runMode: RunMode = RunMode.Lesson, val input: File? = null, val stage: Stage? = null, val steps: List<Step> = emptyList()) : Processing
    data class Finished(val scan: Scan) : Processing
    data class Failed(val problem: Problem) : Processing
}

internal sealed interface Notice {
    data class Error(val problem: Problem) : Notice
    data class Share(val uri: Uri) : Notice
    data object Saved : Notice
}

internal sealed interface ConnectionCheck {
    data object Idle : ConnectionCheck
    data object Checking : ConnectionCheck
    data object Verified : ConnectionCheck
    data class Failed(val problem: Problem) : ConnectionCheck
}

internal data class ChatState(
    val scanId: String,
    val drafts: Map<Long, String> = emptyMap(),
    val pending: Set<Long> = emptySet(),
    val failures: Map<Long, Problem> = emptyMap(),
    val active: Boolean = true,
    val problem: Problem? = null,
)

internal class StudioViewModel(app: Application) : AndroidViewModel(app) {
    private val services = (app as FixPhotoApp).services
    private val processingState = MutableStateFlow<Processing>(Processing.Idle)
    private val chatState = MutableStateFlow<ChatState?>(null)
    private val connectionState = MutableStateFlow<ConnectionCheck>(ConnectionCheck.Idle)
    private val notices = Channel<Notice>(Channel.BUFFERED)

    val settings = services.preferences.settings
    val history = services.scans.history.catch {
        notices.send(Notice.Error(Problem.Storage))
        emit(emptyList())
    }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), null)
    val connected = services.connectivityChanges.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), services.online())
    val processing = processingState.asStateFlow()
    val chat = chatState.asStateFlow()
    val connectionCheck = connectionState.asStateFlow()
    val events = notices.receiveAsFlow()

    private var processingJob: Job? = null
    private var chatJob: Job? = null
    private var connectionJob: Job? = null
    private var lastInput: Input? = null
    private var deletingId: String? = null

    private data class Input(
        val uri: Uri, val cameraFile: File?, val options: Preferences, val rotation: Int?,
        val corners: List<PageCorner>? = null,
    )

    suspend fun scan(id: String): Scan? = services.scans.get(id)
    fun comparisons(id: String) = services.scans.comparisons(id).catch {
        notices.send(Notice.Error(Problem.Storage))
        emit(emptyList())
    }

    fun sample(id: Int) {
        val app = getApplication<Application>()
        val uri = Uri.parse("android.resource://${app.packageName}/$id")
        val options = settings.value
        start(Input(uri, null, options, null))
    }

    fun import(uri: Uri, capture: File? = null) {
        start(Input(uri, capture, settings.value, null))
    }

    fun reorient(scan: Scan, degrees: Int?) {
        val manual = scan.steps.firstOrNull { it.stage == Stage.Corners && it.decision == Decision.Manual }?.corners
        start(Input(Uri.fromFile(scan.original), null, settings.value, degrees, manual))
    }

    fun adjustCorners(scan: Scan, corners: List<PageCorner>) {
        val degrees = scan.steps.firstOrNull { it.stage == Stage.Orientation && it.decision == Decision.Manual }
            ?.metric?.toInt()
        start(Input(Uri.fromFile(scan.original), null, settings.value, degrees, corners))
    }

    private fun start(input: Input) {
        if (processingJob?.isActive == true) return
        if (lastInput?.cameraFile != input.cameraFile) lastInput?.cameraFile?.delete()
        lastInput = input
        processingState.value = Processing.Working(input.options.runMode)
        processingJob = viewModelScope.launch {
            try {
                val result = services.scans.process(
                    input.uri, input.options, input.rotation,
                    onInput = { file ->
                        processingState.update { current -> (current as Processing.Working).copy(input = file) }
                    },
                    onStage = { stage ->
                        processingState.update { current -> (current as Processing.Working).copy(stage = stage) }
                    },
                    onStep = { step ->
                        processingState.update { current ->
                            (current as Processing.Working).copy(steps = current.steps + step)
                        }
                        delay(if (step.before != step.after || step.stage == Stage.Orientation) 950L else
                            if (step.decision in listOf(Decision.Disabled, Decision.Skipped)) 340L else 930L)
                    },
                    manualCorners = input.corners,
                )
                input.cameraFile?.delete()
                lastInput = null
                processingState.value = Processing.Finished(result)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                coroutineContext.ensureActive()
                processingState.value = Processing.Failed(e.problem(Problem.Processing))
            }
        }
    }

    fun retryScan() { lastInput?.let(::start) }

    fun dismissScan() {
        processingJob?.cancel()
        processingJob = null
        lastInput?.cameraFile?.delete()
        lastInput = null
        processingState.value = Processing.Idle
    }

    fun ask(scan: Scan, question: String): Boolean {
        val text = question.trim().take(4000)
        if (text.isBlank()) return false
        return launchAnswers(scan) { access -> services.scans.startComparison(scan.id, text, access) }
    }

    fun retryAnswer(scan: Scan, replyId: Long): Boolean =
        launchAnswers(scan) { access -> listOf(services.scans.retryAnswer(scan.id, replyId, access)) }

    private fun launchAnswers(scan: Scan, prepare: suspend (ModelAccess) -> List<ConversationTurn>): Boolean {
        if (scan.legacy || chatJob?.isActive == true || deletingId == scan.id) return false
        if (!services.online()) {
            chatState.value = ChatState(scan.id, active = false, problem = Problem.Offline)
            return false
        }
        if (!settings.value.hasKey || settings.value.model.isBlank()) {
            chatState.value = ChatState(scan.id, active = false, problem = if (!settings.value.hasKey) Problem.MissingKey else Problem.Configuration)
            return false
        }
        chatState.value = ChatState(scan.id)
        chatJob = viewModelScope.launch {
            var turns: List<ConversationTurn> = emptyList()
            try {
                services.recovery.await()
                val access = services.preferences.modelAccess()
                turns = withContext(NonCancellable) { prepare(access) }
                val ids = turns.map { it.replyId }.toSet()
                chatState.update { it?.copy(pending = ids) }
                supervisorScope {
                    turns.forEach { turn ->
                        launch {
                            try {
                                services.conversation.answer(scan, access, turn) { id, text ->
                                    chatState.update { it?.copy(drafts = it.drafts + (id to text)) }
                                }
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: Exception) {
                                chatState.update { it?.copy(failures = it.failures + (turn.replyId to networkProblem(e))) }
                            } finally {
                                chatState.update { it?.copy(pending = it.pending - turn.replyId) }
                            }
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                chatState.update { it?.copy(problem = networkProblem(e)) }
            } finally {
                if (turns.isNotEmpty()) withContext(NonCancellable) {
                    try {
                        services.scans.interruptReplies(turns.map { it.replyId })
                    } catch (_: Exception) {
                        chatState.update { it?.copy(problem = Problem.Storage) }
                    }
                }
                chatState.update { it?.copy(active = false, pending = emptySet()) }
            }
        }
        return true
    }

    private fun networkProblem(error: Exception): Problem {
        val problem = error.problem(Problem.Connection)
        return if (problem == Problem.Connection && !services.online()) Problem.Offline else problem
    }

    fun deleteComparison(scan: Scan, comparison: Comparison) = action(Problem.Storage) {
        // The stream only updates rows created by startComparison. It cannot recreate a deleted question.
        val deleted = comparison.answers.map { it.id }.toSet()
        if (chatState.value?.scanId == scan.id && chatState.value?.pending.orEmpty().any(deleted::contains)) {
            chatJob?.cancel()
            chatJob?.join()
        }
        services.scans.deleteComparison(scan.id, comparison.id)
        chatState.update { state ->
            state?.let { if (it.scanId == scan.id) it.copy(drafts = it.drafts - deleted, failures = it.failures - deleted) else it }
        }
    }

    fun stopReply() { chatJob?.cancel() }

    fun save(scan: Scan) = action(Problem.Export) {
        services.exports.save(scan.color)
        notices.send(Notice.Saved)
    }

    fun share(scan: Scan) = action(Problem.Export) {
        notices.send(Notice.Share(services.exports.share(scan.color)))
    }

    fun delete(scan: Scan, done: () -> Unit) {
        if (deletingId != null) return
        deletingId = scan.id
        action(Problem.Storage) {
            try {
                if (chatState.value?.scanId == scan.id) {
                    chatJob?.cancel()
                    chatJob?.join()
                    chatState.value = null
                }
                services.scans.delete(scan.id)
                done()
            } finally {
                deletingId = null
            }
        }
    }

    fun finishOnboarding() = action { services.preferences.finishOnboarding() }
    fun theme(mode: ThemeMode) = action { services.preferences.theme(mode) }
    fun maxSide(size: Int) = action { services.preferences.size(size) }
    fun runMode(value: RunMode) = action { services.preferences.runMode(value) }
    fun pageMode(value: PageMode) = action { services.preferences.pageMode(value) }
    fun geometry(value: GeometryMode) = action { services.preferences.geometry(value) }
    fun orientation(value: OrientationMode) = action { services.preferences.orientation(value) }
    fun localBackup(value: Boolean) = action { services.preferences.backup(value) }
    fun quality(value: Int) = action { services.preferences.quality(value) }
    fun resetConnectionCheck() {
        connectionJob?.cancel()
        connectionState.value = ConnectionCheck.Idle
    }

    fun testConnection(endpoint: String, model: String, key: String?) {
        if (connectionJob?.isActive == true) return
        if (!services.online()) {
            connectionState.value = ConnectionCheck.Failed(Problem.Offline)
            return
        }
        connectionState.value = ConnectionCheck.Checking
        connectionJob = viewModelScope.launch {
            connectionState.value = try {
                val access = services.preferences.connectionAccess(endpoint.trim(), model, key?.trim()?.takeIf { it.isNotBlank() })
                services.vision.testVision(access)
                ConnectionCheck.Verified
            } catch (_: TimeoutCancellationException) {
                ConnectionCheck.Failed(Problem.Connection)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                ConnectionCheck.Failed(networkProblem(e))
            }
        }
    }

    fun saveModel(endpoint: String, model: String, key: String?, clear: Boolean, done: () -> Unit) = action {
        services.preferences.saveModel(endpoint.trim(), model.trim(), key?.trim()?.takeIf { it.isNotBlank() }, clear)
        done()
        notices.send(Notice.Saved)
    }

    private fun action(fallback: Problem = Problem.Storage, work: suspend () -> Unit) = viewModelScope.launch {
        try {
            work()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            notices.send(Notice.Error(e.problem(fallback)))
        }
    }

    private fun Exception.problem(fallback: Problem) = (this as? AppFailure)?.problem ?: fallback

}
