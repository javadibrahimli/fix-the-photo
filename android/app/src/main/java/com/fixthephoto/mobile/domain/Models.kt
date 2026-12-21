package com.fixthephoto.mobile.domain

import java.io.File
import kotlinx.coroutines.flow.Flow

enum class Stage {
    Prepare, Corners, BoundaryValidation, ScreenRecovery, TextureRecovery, ClippedRecovery, NeuralCorners,
    CornerRefinement, Perspective, AnalysisView, TextEvidence, LayoutEvidence, CharacterShape, OrientationDecision,
    OcrDirection, Orientation,
}

enum class Decision { Applied, Preview, NoPage, AmbiguousPage, Upright, UncertainDirection, Manual, LinePreview,
    Skipped, NoEvidence, RejectedBoundary, Evidence, Fallback, DefaultView, Disabled, Unavailable, Rules, Crop, A4,
}

enum class DirectionEvidence { Script, Readability, Classical, Tiles, Whole }
enum class RunMode { Lesson, Fast, MathOnly }

enum class PageMode { All, Classical, Screen, Texture, Clipped, Veto }
enum class GeometryMode { Perspective, Crop, A4 }
enum class OrientationMode { Fusion, Handwriting, Rules, OcrFirst }

data class Step(
    val stage: Stage,
    val decision: Decision,
    val before: File,
    val after: File,
    val metric: Double? = null,
    val evidence: DirectionEvidence? = null,
    val corners: List<PageCorner> = emptyList(),
    val durationNanos: Long? = null,
)

data class Scan(
    val id: String,
    val createdAt: Long,
    val legacy: Boolean,
    val original: File,
    val color: File,
    val steps: List<Step>,
    val totalNanos: Long? = steps.totalProcessingNanos(),
    val runMode: RunMode = RunMode.Lesson,
)

fun List<Step>.totalProcessingNanos(): Long? =
    if (isEmpty() || any { it.durationNanos == null }) null else sumOf { checkNotNull(it.durationNanos) }

enum class Role { User, Assistant }
enum class Delivery { Complete, Pending, Interrupted }
enum class ImageVariant { Original, Processed }

data class ComparisonAnswer(val id: Long, val variant: ImageVariant, val text: String, val delivery: Delivery)

data class Comparison(
    val id: Long, val question: String, val model: String?, val answers: List<ComparisonAnswer>,
)


data class Message(
    val id: Long = 0,
    val role: Role,
    val text: String,
    val delivery: Delivery = Delivery.Complete,
)

enum class ThemeMode { System, Light, Dark }

data class Preferences(
    val endpoint: String = ModelPreset.Gemini35.endpoint,
    val model: String = ModelPreset.Gemini35.id,
    val hasKey: Boolean = false,
    val credentialScopes: Set<String> = emptySet(),
    val theme: ThemeMode = ThemeMode.System,
    val maxSide: Int = 2200,
    val quality: Int = 90,
    val onboarded: Boolean = false,
    val pageMode: PageMode = PageMode.All,
    val geometry: GeometryMode = GeometryMode.Perspective,
    val orientation: OrientationMode = OrientationMode.Fusion,
    val localBackup: Boolean = true,
    val runMode: RunMode = RunMode.Lesson,
)

class ModelAccess(val endpoint: String, val model: String, val key: String)

enum class Problem {
    Photo, Storage, Processing, Offline, Configuration, Authentication, RateLimit,
    Rejected, Service, Connection, Incomplete, EmptyResponse, Camera, Permission, Export, ModelChanged,
    MissingKey, ModelUnavailable, QuotaOrBilling, ProviderAccess, ImageProbeMismatch
}

class AppFailure(val problem: Problem, cause: Throwable? = null) : Exception(problem.name, cause)

interface VisionModel {
    fun stream(access: ModelAccess, image: File, conversation: List<Message>): Flow<String>
}
