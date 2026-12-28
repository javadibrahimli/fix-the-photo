package com.fixthephoto.mobile.data.scan

import com.fixthephoto.mobile.domain.Decision
import com.fixthephoto.mobile.domain.Stage
import com.fixthephoto.mobile.domain.PageMode
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlinx.coroutines.ensureActive
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.coroutines.CoroutineContext

internal data class Page(
    val corners: List<Point> = emptyList(),
    val proposal: List<Point> = emptyList(),
    val ambiguous: Boolean = false,
    val recovered: Boolean = false,
    val clipped: Boolean = false,
) {
    val verified get() = corners.isNotEmpty()
}

internal data class PageStep(val page: Page, val decision: Decision, val score: Double? = null)

internal class PageDetector(private val neural: NeuralPage?) {
    private data class Candidate(val quad: List<Point>, val score: Double, val paper: Boolean)

    suspend fun detect(
        image: Mat,
        context: CoroutineContext,
        backup: Boolean,
        mode: PageMode,
        stage: suspend (Stage, () -> PageStep) -> PageStep,
        renderPreviews: Boolean = true,
        preview: (String, Mat) -> Unit,
    ): Page = Mats().use { arena ->
        with(arena) {
            lateinit var recover: PageChecks
            lateinit var gray: Mat
            lateinit var blurred: Mat
            lateinit var edges: Mat
            lateinit var paperSources: List<Mat>
            lateinit var sampled: Samples
            var candidate: Candidate? = null
            fun original(points: List<Point>): List<Point> = points.map {
                Point((it.x + 0.5) * image.cols() / gray.cols() - 0.5, (it.y + 0.5) * image.rows() / gray.rows() - 0.5)
            }
            lateinit var work: Mat
            lateinit var paper: BooleanArray
            var otsu = 0.0
            val candidates = mutableListOf<Candidate>()
            val seen = mutableSetOf<List<Int>>()
            fun collect(sources: List<Mat>, edgeCount: Int) {
                val width = gray.cols()
                val height = gray.rows()
                val side = gray.sizeShort()
                for ((index,binary) in sources.withIndex()) {
                    context.ensureActive()
                    val paper = index >= edgeCount
                    Mats().use { pass ->
                        val contours = pass.contours(binary).map { it to Imgproc.contourArea(it) }
                            .sortedByDescending { it.second }.take(25)
                        for ((contour, area) in contours) {
                            context.ensureActive()
                            if (area < width.toDouble() * height * 0.15) continue
                            val outline = contour.toList()
                            val hull = pass.hull(contour)
                            val separation by lazy { separation(outline, sampled) }
                            for (curve in listOf(outline, hull)) {
                                Mats().use { scope ->
                                    val points = scope.floatPoints(curve)
                                    val perimeter = Imgproc.arcLength(points, true)
                                    for (epsilon in listOf(0.008, 0.015, 0.025, 0.04)) {
                                        val polygon = scope.floatPoints(emptyList())
                                        Imgproc.approxPolyDP(points, polygon, epsilon * perimeter, true)
                                        if (polygon.total() != 4L) continue
                                        val vertices = polygon.toList()
                                        if (!convex(vertices)) continue
                                        val quad = order(vertices)
                                        val key = quad.flatMap { listOf((it.x / 4).roundToInt(), (it.y / 4).roundToInt()) }
                                        if (key in seen) continue
                                        val polygonArea = abs(quad.indices.sumOf { i ->
                                            val a = quad[i]
                                            val b = quad.cycle(i + 1)
                                            a.x * b.y - a.y * b.x
                                        }) / 2
                                        val fraction = polygonArea / (width.toDouble() * height)
                                        if (fraction !in 0.15..0.985 || !validGeometry(quad, side)) continue
                                        val error = boundaryError(if (paper) hull else outline, quad) / side
                                        if (error > if (paper) 0.085 else 0.025) continue
                                        if (paper && (separation < 12 || area / polygonArea !in 0.80..1.18)) continue
                                        val score = sampled.score(quad, fraction, if (paper) exp(-error / 0.25) to separation else null)
                                            ?: continue
                                        seen.add(key)
                                        candidates.add(Candidate(quad, score, paper))
                                    }
                                }
                            }
                        }
                    }
                }
            }
            fun select(): PageStep {
                val side = gray.sizeShort()
                val ranked = candidates.sortedByDescending { it.score }
                val winner = ranked.firstOrNull()
                candidate = winner
                val alternative = winner?.let { first ->
                    ranked.drop(1).firstOrNull { other ->
                        first.quad.zip(other.quad).sumOf { (a, b) -> (a - b).length() } / (4 * side) > 0.065
                    }
                }
                val ambiguous = winner != null && alternative != null && winner.score - alternative.score < 0.035
                val proposal = original(winner?.quad.orEmpty())
                val page = if (winner != null && winner.score >= 0.64 && !ambiguous) {
                    Page(corners = proposal, proposal = proposal)
                } else Page(proposal = proposal, ambiguous = ambiguous)
                return PageStep(page, when {
                    page.verified -> Decision.Preview
                    page.ambiguous -> Decision.AmbiguousPage
                    else -> Decision.NoPage
                }, winner?.score)
            }

            val initial = stage(Stage.Corners) {
                work = resized(image, 1000)
                gray = gray(work)
                val width = work.cols()
                val height = work.rows()
                val side = work.sizeShort()
                blurred = mat().also { Imgproc.GaussianBlur(gray, it, Size(5.0, 5.0), 1.0) }
                edges = mat().also { Imgproc.Canny(blurred, it, 25.0, 75.0) }
                preview("first",edges)
                val closeEdges = kernel(5, 5)
                val edgeSources = mutableListOf(mat().also { Imgproc.morphologyEx(edges, it, Imgproc.MORPH_CLOSE, closeEdges) })
                for ((low, high) in listOf(50.0 to 150.0, 90.0 to 220.0)) {
                    val edge = mat()
                    Imgproc.Canny(blurred, edge, low, high)
                    Core.bitwise_or(edges, edge, edges)
                    Imgproc.morphologyEx(edge, edge, Imgproc.MORPH_CLOSE, closeEdges)
                    edgeSources.add(edge)
                }
                val distance = mat()
                val scratch = mat()
                Core.bitwise_not(edges, scratch)
                Imgproc.distanceTransform(scratch, distance, Imgproc.DIST_L2, 3)
                val pixels = gray.bytes()
                Core.extractChannel(hsv(work), scratch, 1)
                val neutral = mat().also { Imgproc.threshold(scratch, it, 64.0, 255.0, Imgproc.THRESH_BINARY_INV) }
                val closePaper = kernel(9, 9)
                otsu = Imgproc.threshold(gray, scratch, 0.0, 255.0, Imgproc.THRESH_BINARY or Imgproc.THRESH_OTSU)
                paperSources = listOf(0.70, 0.80, 0.90, 1.0, 1.1).map { factor ->
                    val threshold = max(65.0, otsu * factor)
                    mat().also {
                        Imgproc.threshold(gray, it, threshold, 255.0, Imgproc.THRESH_BINARY)
                        Core.bitwise_and(it, neutral, it)
                        Imgproc.morphologyEx(it, it, Imgproc.MORPH_CLOSE, closePaper)
                    }
                }
                sampled = Samples(width, height, side, pixels, distance.floats())
                val neutralBytes = neutral.bytes()
                val paperThreshold = max(65.0, otsu * 0.9)
                paper = BooleanArray(pixels.size) {
                    pixels[it].unsigned() > paperThreshold && neutralBytes[it].toInt() != 0
                }
                recover = PageChecks(gray,paper)
                preview("gray",gray)
                preview("blur",blurred)
                preview("edges",edges)
                preview("close",edgeSources.first())
                preview("paper",paperSources[2])
                if (renderPreviews) {
                    val normalized = mat()
                    Core.normalize(distance,normalized,0.0,255.0,Core.NORM_MINMAX,org.opencv.core.CvType.CV_8U)
                    preview("distance",normalized)
                }
                collect(edgeSources + paperSources, edgeSources.size)
                select()
            }
            val baseline = candidate
            var page = stage(Stage.BoundaryValidation) {
                val possible = initial.page
                if (!possible.verified || baseline == null) {
                    if (possible.ambiguous) PageStep(possible, Decision.Skipped)
                    else {
                        val lines = paperLines(gray, context)
                        if (lines.isEmpty() || !validGeometry(lines, gray.sizeShort()))
                            PageStep(possible, Decision.NoEvidence)
                        else {
                            val q = original(lines)
                            PageStep(Page(q, q, recovered = true), Decision.Applied)
                        }
                    }
                }
                else {
                    val q = baseline.quad
                    val touchesFrame = q.any { it.x < 3 || it.y < 3 || it.x > gray.cols() - 4 || it.y > gray.rows() - 4 }
                    val textConflict = touchesFrame && Mats().use { scope ->
                        recover.rejectsText(q, TextGeometry.run { scope.textEvidence(gray, 1000).mask })
                    }
                    val surfaceVeto = mode == PageMode.All || mode == PageMode.Veto
                    val rejected = textConflict || surfaceVeto && recover.rejectsSurface(q, sampled.distances)
                    if (rejected) PageStep(possible.copy(corners = emptyList()), Decision.RejectedBoundary)
                    else PageStep(possible, Decision.Evidence)
                }
            }.page

            suspend fun tryRecovery(stageId: Stage, enabled: PageMode, propose: () -> List<Point>): Page {
                return stage(stageId) {
                    if (mode != PageMode.All && mode != enabled) PageStep(page, Decision.Disabled)
                    else if (page.verified) PageStep(page, Decision.Skipped)
                    else {
                        val proposal = original(propose())
                        if (proposal.isEmpty()) PageStep(page, Decision.NoEvidence)
                        else PageStep(Page(proposal, proposal, recovered = true,
                            clipped = stageId == Stage.ClippedRecovery), Decision.Applied)
                    }
                }.page
            }
            var screen = emptyList<Point>()
            page = tryRecovery(Stage.ScreenRecovery, PageMode.Screen) {
                screenWindow(gray,edges,context).also { screen = it }
            }
            page = tryRecovery(Stage.TextureRecovery, PageMode.Texture) {
                val (sources,smooth) = laws(gray,otsu,preview)
                val count = candidates.size
                collect(sources,0)
                val found = select().page
                val winner = candidate
                if (!found.verified || winner == null || winner !in candidates.drop(count)) emptyList()
                else {
                    val q = winner.quad
                    val touches = q.any { it.x<3 || it.y<3 || it.x>gray.cols()-4 || it.y>gray.rows()-4 }
                    if (touches && PageChecks(gray,smooth).rejectsText(q,TextGeometry.run { arena.textEvidence(gray,1000).mask }))
                        emptyList() else q
                }
            }
            page = tryRecovery(Stage.ClippedRecovery, PageMode.Clipped) { recover.clipped(blurred, edges, paperSources, context) }
            page = stage(Stage.NeuralCorners) {
                when {
                    !backup -> PageStep(page, Decision.Disabled)
                    page.verified -> PageStep(page, Decision.Skipped)
                    else -> {
                        val result = neural?.detect(image, context)
                        when {
                            result == null -> PageStep(page, Decision.Unavailable)
                            result.isEmpty() -> PageStep(page, Decision.NoEvidence)
                            else -> PageStep(Page(result, result, recovered = true), Decision.Applied)
                        }
                    }
                }
            }.page

            stage(Stage.CornerRefinement) {
                val quad = if (screen.isNotEmpty()) screen else baseline?.quad
                if (!page.verified || quad == null || (page.recovered && screen.isEmpty())) {
                    PageStep(page, Decision.Skipped)
                } else {
                    val refined = if (screen.isNotEmpty() || baseline?.paper == false) refine(quad, edges.bytes(), sampled) else quad
                    val trimmed = if (screen.isEmpty()) trimSpill(refined,work,paper,sampled.distances,context) else refined
                    val updated = original(trimmed)
                    PageStep(page.copy(corners = updated, proposal = updated),
                        if (trimmed === quad) Decision.NoEvidence else Decision.Applied)
                }
            }.page
        }
    }

    private fun validGeometry(quad: List<Point>, side: Int) = quad.indices.all { i ->
        val a = quad.cycle(i - 1) - quad[i]
        val b = quad.cycle(i + 1) - quad[i]
        val lengths = a.length() * b.length()
        if (b.length() < 0.16 * side || lengths == 0.0) return@all false
        val angle = Math.toDegrees(acos((a.dot(b) / lengths).coerceIn(-1.0, 1.0)))
        angle in 28.0..152.0 && b.x * a.y - b.y * a.x >= 0
    }

    private fun boundaryError(points: List<Point>, quad: List<Point>): Double {
        val sides = quad.indices.map { quad[it] to (quad.cycle(it + 1) - quad[it]) }
        val residuals = points.map { position ->
            sides.minOf { (start, direction) ->
                val t = ((position - start).dot(direction) / direction.dot(direction)).coerceIn(0.0, 1.0)
                (position - (start + direction * t)).length()
            }
        }.sorted()
        return residuals[(residuals.lastIndex * 0.90).roundToInt()]
    }

    private fun separation(outline: List<Point>, samples: Samples): Double = Mats().use { scope ->
        with(scope) {
            val silhouette = own(Mat.zeros(samples.height, samples.width, org.opencv.core.CvType.CV_8U))
            Imgproc.fillPoly(silhouette, listOf(points(outline)), Scalar.all(255.0))
            val inside = mat()
            val outside = mat()
            val neighbor = kernel(11, 11)
            Imgproc.erode(silhouette, inside, neighbor)
            Imgproc.dilate(silhouette, outside, neighbor)
            val inner = inside.bytes()
            val outer = outside.bytes()
            val shape = silhouette.bytes()
            // Exact 8-bit medians without boxing and sorting both border strips.
            val within = IntArray(256)
            val beyond = IntArray(256)
            for (i in shape.indices) {
                if (shape[i] != 0.toByte()) {
                    if (inner[i] == 0.toByte()) within[samples.gray[i].unsigned()]++
                } else if (outer[i] != 0.toByte()) beyond[samples.gray[i].unsigned()]++
            }
            val n = within.sum()
            val m = beyond.sum()
            if (n < 50 || m < 50) 0.0 else histogramMedian(within, n) - histogramMedian(beyond, m)
        }
    }

    private fun histogramMedian(counts: IntArray, size: Int): Double {
        var seen = 0
        var lower = -1
        for (value in counts.indices) {
            seen += counts[value]
            if (lower < 0 && seen > (size - 1) / 2) lower = value
            if (seen > size / 2) return (lower + value) * 0.5
        }
        error("Empty border histogram")
    }

    private fun refine(quad: List<Point>, edges: ByteArray, samples: Samples): List<Point> = Mats().use { scope ->
        val edgePoints = ArrayList<Point>()
        for (i in edges.indices) {
            if (edges[i] != 0.toByte()) edgePoints.add(Point((i % samples.width).toDouble(), (i / samples.width).toDouble()))
        }
        val lines = quad.indices.map { i ->
            val start = quad[i]
            val vector = quad.cycle(i + 1) - start
            val length = vector.length()
            val band = edgePoints.filter { point ->
                val delta = point - start
                val t = delta.dot(vector) / (length * length)
                t in 0.06..0.94 && abs(delta.x * vector.y - delta.y * vector.x) / length < max(2.0, 0.006 * samples.side)
            }
            if (band.size < 25) return quad
            val fitted = scope.mat()
            Imgproc.fitLine(scope.floatPoints(band), fitted, Imgproc.DIST_WELSCH, 0.0, 0.01, 0.01)
            val (vx, vy, x, y) = fitted.floats()
            doubleArrayOf(-vy.toDouble(), vx.toDouble(), (vy * x - vx * y).toDouble())
        }
        val revised = quad.indices.map { i ->
            val (a, b, c) = lines.cycle(i - 1)
            val (d, e, f) = lines[i]
            val determinant = a * e - b * d
            if (abs(determinant) < 1e-6) return quad
            Point((b * f - c * e) / determinant, (c * d - a * f) / determinant)
        }
        if (!validGeometry(revised, samples.side) || revised.indices.any { i ->
                !samples.contains(revised[i]) || (revised[i] - quad[i]).length() > 0.018 * samples.side
            }) return quad
        if (samples.residual(revised) < samples.residual(quad) - 0.03) revised else quad
    }

    private class Samples(
        val width: Int, val height: Int, val side: Int, val gray: ByteArray,
        val distances: FloatArray,
    ) {
        fun contains(point: Point) = point.x in 0.0..(width - 1.0) && point.y in 0.0..(height - 1.0)
        private fun index(point: Point) = point.y.roundToInt().coerceIn(0, height - 1) * width +
            point.x.roundToInt().coerceIn(0, width - 1)

        private fun sample(quad: List<Point>, sideIndex: Int): List<Point> {
            val start = quad[sideIndex]
            val delta = quad.cycle(sideIndex + 1) - start
            return List(100) { start + delta * (0.05 + 0.90 * it / 99) }
        }

        fun residual(quad: List<Point>) = quad.indices.sumOf { i ->
            sample(quad, i).sumOf { distances[index(it)].toDouble().coerceAtMost(8.0) }
        } / 400

        fun score(quad: List<Point>, fraction: Double, paper: Pair<Double, Double>?): Double? {
            val middle = center(quad)
            val supports = mutableListOf<Double>()
            val contrasts = mutableListOf<Double>()
            for (i in quad.indices) {
                val points = sample(quad, i)
                val inward = middle - (quad[i] + quad.cycle(i + 1)) * 0.5
                val normal = inward * (1 / max(1e-6, inward.length()))
                supports.add(points.count { distances[index(it)] < max(2.0, 0.005 * side) } / 100.0)
                if (paper == null) {
                    val shift = normal * max(4.0, 0.015 * side)
                    val differences = points.mapNotNull { point ->
                        val outside = point - shift
                        if (contains(outside)) (gray[index(point + shift)].unsigned() - gray[index(outside)].unsigned()).toDouble()
                        else null
                    }
                    if (differences.size > 30) contrasts.add(median(differences))
                }
            }
            val contrast = paper?.second ?: median(contrasts)
            if (paper == null && (supports.min() < 0.40 || contrast < 5)) return null
            val border = quad.count { it.x < 3 || it.x > width - 4 || it.y < 3 || it.y > height - 4 } / 4.0
            return 0.48 * (paper?.first ?: supports.average()) + 0.27 * (contrast / 65).coerceIn(0.0, 1.0) +
                0.25 * sqrt(fraction) - 0.15 * border
        }
    }
}
