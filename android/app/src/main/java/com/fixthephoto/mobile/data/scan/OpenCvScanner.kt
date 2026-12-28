package com.fixthephoto.mobile.data.scan

import com.fixthephoto.mobile.domain.RunMode

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageDecoder
import android.graphics.Paint
import android.net.Uri
import android.os.SystemClock
import com.fixthephoto.mobile.domain.AppFailure
import com.fixthephoto.mobile.domain.Decision
import com.fixthephoto.mobile.domain.DirectionEvidence
import com.fixthephoto.mobile.domain.GeometryMode
import com.fixthephoto.mobile.domain.OrientationMode
import com.fixthephoto.mobile.domain.PageCorner
import com.fixthephoto.mobile.domain.validPageCorners
import com.fixthephoto.mobile.domain.Preferences
import com.fixthephoto.mobile.domain.Problem
import com.fixthephoto.mobile.domain.Scan
import com.fixthephoto.mobile.domain.Stage
import com.fixthephoto.mobile.domain.Step
import java.io.File
import java.io.IOException
import kotlin.math.max
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvException
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Rect
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc

internal class OpenCvScanner(context: Context) {
    private val resolver = context.contentResolver
    private val orientation = ReadingDirection(context)
    private val document = DocumentVote(context)
    private val fusion = OrientationFusion(context)
    private val detector = PageDetector(NeuralPage(context))
    private val loaded by lazy { OpenCVLoader.initLocal() }

    suspend fun scan(
        uri: Uri,
        directory: File,
        options: Preferences,
        rotation: Int?,
        onInput: suspend (File) -> Unit,
        onStage: suspend (Stage) -> Unit,
        onStep: suspend (Step) -> Unit,
        manualCorners: List<PageCorner>? = null,
    ): Scan = withContext(Dispatchers.Default) {
        val lesson = options.runMode == RunMode.Lesson
        val settings = if (options.runMode == RunMode.MathOnly) options.copy(
            pageMode = com.fixthephoto.mobile.domain.PageMode.Classical,
            orientation = OrientationMode.Rules, localBackup = false,
        ) else options
        val job = coroutineContext
        try {
            Mats().use { scope ->
                val steps = mutableListOf<Step>()
                val lab = org.json.JSONObject().put("revision","2326c90")
                suspend fun record(started: Long, step: Step, ended: Long = SystemClock.elapsedRealtimeNanos()) {
                    val timed = step.copy(durationNanos = ended - started)
                    job.ensureActive()
                    steps.add(timed)
                    if (lesson) onStep(timed)
                }

                if (lesson) onStage(Stage.Prepare)
                val preparedAt = SystemClock.elapsedRealtimeNanos()
                if (!loaded) throw AppFailure(Problem.Processing)
                val source = decode(uri, settings.maxSide, scope, lab)
                lab.put("size", "${source.cols()} × ${source.rows()} px")
                val original = File(directory, "original.jpg")
                if (lesson) encode(original, source, settings.quality)
                val prepared = SystemClock.elapsedRealtimeNanos()
                if (lesson) onInput(original)
                record(preparedAt, Step(Stage.Prepare, Decision.Applied, original, original), prepared)

                var pagePreview = original
                var lastProposal = emptyList<Point>()
                suspend fun pageStage(stage: Stage, detect: () -> PageStep): PageStep {
                    if (lesson) onStage(stage)
                    val started = SystemClock.elapsedRealtimeNanos()
                    val before = pagePreview
                    val result = detect()
                    val page = result.page
                    result.score?.let { lab.put("score",it) }
                    val rejected = result.decision == Decision.RejectedBoundary
                    if (lesson && (page.proposal != lastProposal || rejected)) {
                        pagePreview = if (page.proposal.isEmpty()) original else
                            outline(source, page, File(directory, "${stage.ordinal}-corners.jpg"), settings.quality)
                        lastProposal = page.proposal
                    }
                    val corners = page.proposal.map {
                        PageCorner((it.x / max(1, source.cols() - 1)).coerceIn(0.0, 1.0),
                            (it.y / max(1, source.rows() - 1)).coerceIn(0.0, 1.0))
                    }
                    record(started, Step(stage, result.decision, before, pagePreview, corners = corners))
                    return result
                }

                val page = if (manualCorners == null) {
                    detector.detect(source, job, settings.localBackup, settings.pageMode, ::pageStage, renderPreviews = lesson) { name, mat ->
                    if (!lesson) return@detect
                    Mats().use { tmp -> encode(File(directory,"lab-$name.jpg"),tmp.resized(mat,720),85) }
                    if (name=="edges") lab.put("density",100.0 * Core.countNonZero(mat)/mat.total())
                }
                } else {
                    if (!validPageCorners(manualCorners)) throw AppFailure(Problem.Processing)
                    val selected = manualCorners.map { Point(it.x * (source.cols() - 1), it.y * (source.rows() - 1)) }
                    val manual = Page(corners = selected, proposal = selected)
                    pageStage(Stage.Corners) { PageStep(manual, Decision.Manual) }
                    for (stage in Stage.entries.subList(Stage.BoundaryValidation.ordinal, Stage.Perspective.ordinal)) {
                        pageStage(stage) { PageStep(manual, Decision.Skipped) }
                    }
                    manual
                }

                if (lesson) onStage(Stage.Perspective)
                val warpedAt = SystemClock.elapsedRealtimeNanos()
                val rectified = if (page.verified) scope.rectify(source, page, settings) else source
                val perspective = if (!lesson || rectified === source) original else File(directory, "perspective.jpg").also {
                    encode(it, rectified, settings.quality)
                }
                lab.put("output", "${rectified.cols()} × ${rectified.rows()} px")
                val geometryDecision = when {
                    !page.verified -> if (page.ambiguous) Decision.AmbiguousPage else Decision.NoPage
                    settings.geometry == GeometryMode.Crop -> Decision.Crop
                    settings.geometry == GeometryMode.A4 -> Decision.A4
                    else -> Decision.Applied
                }
                record(warpedAt, Step(Stage.Perspective, geometryDecision, original, perspective))

                var direction: ReadingTurn? = null
                suspend fun orientationStage(stage: Stage, work: suspend () -> Step) {
                    if (lesson) onStage(stage)
                    val started = SystemClock.elapsedRealtimeNanos()
                    record(started, work())
                }
                var view = rectified
                var viewFile = perspective
                val paper = page.verified && steps.none { it.stage == Stage.ScreenRecovery && it.decision == Decision.Applied }
                val useFusion = rotation == null && settings.orientation == OrientationMode.Fusion
                var lineCues: Pair<TextGeometry.Direction, TextGeometry.Direction>? = null
                var layout: TextGeometry.Axis? = null
                var bars: Pair<TextGeometry.Bars, TextGeometry.Bars>? = null
                var glyphs: OrientationFusion.Glyphs? = null
                var side = 1300
                var text: TextGeometry.Text? = null
                var initialText: TextGeometry.Text? = null
                var turned: Mat? = null
                orientationStage(Stage.AnalysisView) {
                    if (useFusion && !page.verified) view = scope.orientationView(rectified, job)
                    if (lesson && view !== rectified) viewFile = File(directory, "orientation-view.jpg").also {
                        encode(it, view, settings.quality)
                    }
                    Step(Stage.AnalysisView, when {
                        !useFusion -> Decision.Skipped
                        view === rectified -> Decision.DefaultView
                        else -> Decision.Fallback
                    }, perspective, viewFile)
                }
                orientationStage(Stage.TextEvidence) {
                    if (!useFusion) Step(Stage.TextEvidence, Decision.Skipped, viewFile, viewFile)
                    else {
                        val initial = TextGeometry.run { scope.textEvidence(view,1300,paper) }
                        initialText = initial
                        side = fusion.analysisSide(view, initial)
                        val evidence = if (side == 1300) initial else TextGeometry.run { scope.textEvidence(view, side,paper) }
                        text = evidence
                        turned = scope.turn(view, 90)
                        // Each task owns its temporary native buffers. Inputs are read-only.
                        lineCues = coroutineScope {
                            val sideways = async { TextGeometry.direction(checkNotNull(turned), side, paper) }
                            TextGeometry.direction(view, side, paper, evidence) to sideways.await()
                        }
                        val preview = if (!lesson) viewFile else marks(view, viewFile, evidence.characters, evidence.mask.cols(), evidence.mask.rows(),
                            File(directory, "text-lines.jpg"), settings.quality, Mark.Baseline)
                        Step(Stage.TextEvidence, evidenceDecision(evidence.characters.size), viewFile, preview,
                            metric = evidence.characters.size.toDouble())
                    }
                }
                orientationStage(Stage.LayoutEvidence) {
                    if (!useFusion) Step(Stage.LayoutEvidence, Decision.Skipped, viewFile, viewFile)
                    else {
                        val evidence = checkNotNull(text)
                        val axis = TextGeometry.axis(checkNotNull(initialText))
                        layout = axis
                        val pair = coroutineScope {
                            val sideways = async { TextGeometry.bars(checkNotNull(turned)) }
                            TextGeometry.bars(view) to sideways.await()
                        }
                        bars = pair
                        val asIs = pair.first
                        val layoutPreview = if (!lesson) viewFile else Mats().use { previews ->
                            val work = previews.resized(view, 1000, enlarge = true, upscale = Imgproc.INTER_LINEAR)
                            if (asIs.components.size >= 3) marks(view, viewFile, asIs.components, work.cols(), work.rows(),
                                File(directory, "layout.jpg"), settings.quality, Mark.Box)
                            else marks(view, viewFile, evidence.characters, evidence.mask.cols(), evidence.mask.rows(),
                                File(directory, "layout.jpg"), settings.quality, if (axis.accepted) Mark.Vertical else Mark.Baseline)
                        }
                        Step(Stage.LayoutEvidence, evidenceDecision(evidence.characters.size + asIs.components.size),
                            viewFile, layoutPreview, metric = axis.ratio.takeIf { evidence.characters.size >= 30 })
                    }
                }
                orientationStage(Stage.CharacterShape) {
                    if (!useFusion) Step(Stage.CharacterShape, Decision.Skipped, viewFile, viewFile)
                    else {
                        val evidence = checkNotNull(text)
                        val votes = fusion.glyphs(evidence, job)
                        glyphs = votes
                        val eligible = if (!lesson) emptyList() else evidence.characters.filter {
                            max(it.w, it.h) >= 5 && max(it.w, it.h).toDouble() / minOf(it.w, it.h) <= 2.5
                        }
                        val preview = if (!lesson) viewFile else marks(view, viewFile, eligible, evidence.mask.cols(), evidence.mask.rows(),
                            File(directory, "character-shape.jpg"), settings.quality, Mark.Box)
                        Step(Stage.CharacterShape, evidenceDecision(votes.count), viewFile, preview, metric = votes.count.toDouble())
                    }
                }
                val handwriting = rotation == null && settings.orientation == OrientationMode.Handwriting
                var unsure = true
                var voted = false
                orientationStage(Stage.OrientationDecision) {
                    var probability: Double? = null
                    if (useFusion) {
                        val (upright, sideways) = checkNotNull(lineCues)
                        val result = fusion.decide(upright, sideways, checkNotNull(layout), checkNotNull(bars),
                            checkNotNull(glyphs), view, side, job, paper)
                        probability = kotlin.math.round(result.probability * 1000)/10
                        direction = result.degrees?.let { ReadingTurn(it, DirectionEvidence.Classical) }
                        lab.put("glyphScore", probability)
                        lab.put("recheck",result.rechecked)
                        result.scores.forEach { (angle,p) -> lab.put("p$angle",p) }
                        unsure = direction == null || probability < 90
                    } else if (rotation == null && settings.orientation == OrientationMode.Rules) {
                        direction = TextGeometry.orientation(rectified, job)?.let { ReadingTurn(it, DirectionEvidence.Classical) }
                    }
                    // Handwriting can fool a very confident printed-glyph classifier.
                    // Check the page even for sparse notes and high-confidence half turns.
                    if (handwriting) lab.put("handwriting", true)
                    if (handwriting || (useFusion && settings.localBackup)) {
                        job.ensureActive()
                        val begin = SystemClock.elapsedRealtimeNanos()
                        val vote = try { document.detect(rectified) }
                            catch (_: ai.onnxruntime.OrtException) { null }
                            catch (_: IOException) { null }
                            catch (_: LinkageError) { null }
                        lab.put("voteTime", SystemClock.elapsedRealtimeNanos() - begin)
                        lab.put("vote", vote?.degrees ?: -1)
                        if (vote != null) {
                            voted = true
                            lab.put("documentScore", vote.score)
                            probability = vote.score * 100
                            if (direction?.degrees != vote.degrees || unsure) {
                                direction = ReadingTurn(vote.degrees, vote.source)
                            }
                        } else if (direction?.degrees == 180) {
                            // Never invert solely on weak or unconfirmed glyph evidence.
                            direction = null
                            probability = null
                            unsure = true
                        }
                    }
                    Step(Stage.OrientationDecision, when {
                        rotation != null -> Decision.Skipped
                        settings.orientation == OrientationMode.OcrFirst -> Decision.Skipped
                        handwriting -> if (voted) Decision.Evidence else Decision.UncertainDirection
                        !useFusion -> if (direction != null) Decision.Rules else Decision.UncertainDirection
                        direction == null -> Decision.UncertainDirection
                        else -> Decision.Evidence
                    }, viewFile, viewFile, probability, direction?.evidence)
                }
                orientationStage(Stage.OcrDirection) {
                    val ocrFirst = settings.orientation == OrientationMode.OcrFirst
                    val tryOcr = rotation == null && (ocrFirst || useFusion && settings.localBackup && unsure && !voted)
                    val ocr = if (tryOcr) orientation.detect(rectified, job) else null
                    // A script-only guess cannot reverse a disputed page.
                    val trusted = ocr?.takeIf {
                        ocrFirst || it.evidence == DirectionEvidence.Readability ||
                            (it.degrees != 180 && (direction == null || direction?.degrees == it.degrees))
                    }
                    if (trusted != null) direction = trusted
                    if (tryOcr && ocrFirst && ocr == null) {
                        direction = TextGeometry.orientation(rectified, job)?.let { ReadingTurn(it, DirectionEvidence.Classical) }
                    }
                    Step(Stage.OcrDirection, when {
                        tryOcr && trusted != null -> Decision.Evidence
                        tryOcr && direction != null -> Decision.Rules
                        tryOcr -> Decision.NoEvidence
                        useFusion && !settings.localBackup -> Decision.Disabled
                        else -> Decision.Skipped
                    }, perspective, perspective, direction?.degrees?.toDouble()?.takeIf { tryOcr }, direction?.evidence?.takeIf { tryOcr })
                }
                val degrees = rotation ?: direction?.degrees
                var result = perspective
                orientationStage(Stage.Orientation) {
                    val decision = when {
                        rotation != null -> Decision.Manual
                        degrees == null -> Decision.UncertainDirection
                        degrees == 0 -> Decision.Upright
                        else -> Decision.Applied
                    }
                    if (!lesson) {
                        val output = if (degrees == null || degrees == 0) rectified else scope.turn(rectified, degrees)
                        result = File(directory, "color.jpg").also { encode(it, output, settings.quality) }
                    } else if (degrees != null && degrees != 0) {
                        result = File(directory, "color.jpg").also { encode(it, scope.turn(rectified, degrees), settings.quality) }
                    }
                    Step(Stage.Orientation, decision, perspective, result, degrees?.toDouble(), direction?.evidence)
                }
                if (!lesson) {
                    val elapsed = SystemClock.elapsedRealtimeNanos() - preparedAt
                    // Archive the comparison input outside the measurement.
                    encode(original, source, settings.quality)
                    return@withContext Scan(directory.name, System.currentTimeMillis(), false,
                        original, result, steps, elapsed, options.runMode)
                }
                File(directory,"lab.json").writeText(lab.toString())
                Scan(directory.name, System.currentTimeMillis(), false, original, result, steps)
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: AppFailure) {
            throw e
        } catch (e: IOException) {
            throw AppFailure(Problem.Storage, e)
        } catch (e: UnsatisfiedLinkError) {
            throw AppFailure(Problem.Processing, e)
        } catch (e: CvException) {
            throw AppFailure(Problem.Processing, e)
        }
    }

    private fun evidenceDecision(count: Int) = if (count == 0) Decision.NoEvidence else Decision.Evidence

    private fun Mats.rectify(source: Mat, page: Page, settings: Preferences): Mat {
        if (settings.geometry == GeometryMode.Crop) {
            val points = page.corners
            val left = kotlin.math.floor(points.minOf { it.x }).toInt().coerceIn(0, source.cols() - 1)
            val top = kotlin.math.floor(points.minOf { it.y }).toInt().coerceIn(0, source.rows() - 1)
            val right = (kotlin.math.ceil(points.maxOf { it.x }).toInt() + 1).coerceIn(left + 1, source.cols())
            val bottom = (kotlin.math.ceil(points.maxOf { it.y }).toInt() + 1).coerceIn(top + 1, source.rows())
            return own(source.submat(Rect(left, top, right - left, bottom - top)))
        }
        val warp = perspective(page.corners, settings.maxSide, settings.geometry == GeometryMode.A4)
        return mat().also {
            Imgproc.warpPerspective(source, it, warp.transform, warp.size, Imgproc.INTER_CUBIC,
                if (page.clipped) Core.BORDER_CONSTANT else Core.BORDER_REPLICATE, Scalar.all(255.0))
        }
    }

    // A resized Mat is already private to this preview. Only copy a borrowed input.
    private fun Mats.previewCanvas(source: Mat): Mat {
        val resized = resized(source, 1350)
        return if (resized === source) own(source.clone()) else resized
    }

    private fun outline(source: Mat, page: Page, file: File, quality: Int): File = Mats().use { preview ->
        val image = preview.previewCanvas(source)
        val sx = image.cols().toDouble() / source.cols()
        val sy = image.rows().toDouble() / source.rows()
        val corners = page.proposal.map { Point((it.x + 0.5) * sx - 0.5, (it.y + 0.5) * sy - 0.5) }
        val accent = if (page.verified) Scalar(235.0, 232.0, 108.0) else Scalar(40.0, 185.0, 255.0)
        val stroke = max(2, image.sizeLong() / 330)
        val path = listOf(preview.points(corners))
        val shadow = Scalar(44.0, 28.0, 25.0)
        Imgproc.polylines(image, path, true, shadow, stroke + 4, Imgproc.LINE_AA)
        Imgproc.polylines(image, path, true, accent, stroke, Imgproc.LINE_AA)
        for (corner in corners) {
            Imgproc.circle(image, corner, stroke + 4, shadow, -1, Imgproc.LINE_AA)
            Imgproc.circle(image, corner, stroke + 1, accent, -1, Imgproc.LINE_AA)
        }
        encode(file, image, quality)
        file
    }

    private enum class Mark { Baseline, Vertical, Box }

    private fun marks(
        input: Mat, before: File, components: List<TextGeometry.Component>, width: Int, height: Int,
        file: File, quality: Int, mark: Mark,
    ): File = Mats().use { preview ->
        if (components.isEmpty()) return before
        val image = preview.previewCanvas(input)
        val x = image.cols().toDouble() / width
        val y = image.rows().toDouble() / height
        val accent = if (mark == Mark.Box) Scalar(218.0, 198.0, 134.0) else Scalar(226.0, 231.0, 100.0)
        val stride = max(1, components.size / 1500)
        for (i in components.indices step stride) {
            val c = components[i]
            val top = Point(c.x * x, c.y * y)
            val bottom = Point(c.right * x, c.bottom * y)
            when (mark) {
                Mark.Box -> Imgproc.rectangle(image, top, bottom, accent, 1, Imgproc.LINE_AA)
                Mark.Baseline -> Imgproc.line(image, Point(top.x, bottom.y), bottom, accent, 1, Imgproc.LINE_AA)
                Mark.Vertical -> Imgproc.line(image, Point(top.x, bottom.y), top, accent, 1, Imgproc.LINE_AA)
            }
        }
        encode(file, image, quality)
        file
    }

    private suspend fun decode(uri: Uri, maxSide: Int, scope: Mats, lab: org.json.JSONObject): Mat {
        val bitmap = withContext(Dispatchers.IO) {
            try {
                ImageDecoder.decodeBitmap(ImageDecoder.createSource(resolver, uri)) { decoder, info, _ ->
                    val width = info.size.width
                    val height = info.size.height
                    lab.put("input", "$width × $height px")
                    val scale = minOf(1.0, maxSide.toDouble() / max(width, height))
                    decoder.setTargetSize(max(1, (width * scale).roundToInt()), max(1, (height * scale).roundToInt()))
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.setTargetColorSpace(android.graphics.ColorSpace.get(android.graphics.ColorSpace.Named.SRGB))
                }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                throw AppFailure(Problem.Photo, e)
            }
        }
        val opaque = Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888)
        try {
            Canvas(opaque).apply {
                drawColor(Color.WHITE)
                drawBitmap(bitmap, 0f, 0f, Paint(Paint.FILTER_BITMAP_FLAG))
            }
            return Mats().use { temporary ->
                val rgba = temporary.mat()
                Utils.bitmapToMat(opaque, rgba)
                scope.mat().also { Imgproc.cvtColor(rgba, it, Imgproc.COLOR_RGBA2BGR) }
            }
        } finally {
            opaque.recycle()
            bitmap.recycle()
        }
    }

    private fun encode(file: File, image: Mat, quality: Int) {
        val params = MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, quality)
        try {
            if (!Imgcodecs.imwrite(file.absolutePath, image, params)) throw IOException("Image write failed")
        } finally {
            params.release()
        }
    }
}
