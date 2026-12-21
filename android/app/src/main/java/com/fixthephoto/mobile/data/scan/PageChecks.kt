package com.fixthephoto.mobile.data.scan

import kotlin.coroutines.CoroutineContext
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.roundToInt
import kotlinx.coroutines.ensureActive
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc

/** Frame overflow and boundary vetoes used by the page detector. */
internal class PageChecks(private val gray: Mat, private val paper: BooleanArray) {
    private val width = gray.cols()
    private val height = gray.rows()
    private val side = gray.sizeShort()
    private val frameArea = gray.total().toDouble()
    private data class Proposal(val score: Double, val corners: List<Point>)

    fun clipped(blur: Mat, edges: Mat, masks: List<Mat>, job: CoroutineContext): List<Point> = Mats().use { scope ->
        val lowEdges = scope.mat()
        Imgproc.Canny(blur, lowEdges, 10.0, 26.0)
        Core.bitwise_or(lowEdges, edges, lowEdges)
        Core.bitwise_not(lowEdges, lowEdges)
        val distance = scope.mat()
        Imgproc.distanceTransform(lowEdges, distance, Imgproc.DIST_L2, 3)
        val distances = distance.floats()
        val frame = listOf(Line(1.0, 0.0, 0.0), Line(0.0, 1.0, 0.0),
            Line(1.0, 0.0, 1.0 - width), Line(0.0, 1.0, 1.0 - height))
        val polygon = scope.floatPoints(listOf(Point(0.0, 0.0), Point(width - 1.0, 0.0),
            Point(width - 1.0, height - 1.0), Point(0.0, height - 1.0)))
        val proposals = mutableListOf<Proposal>()
        for (mask in masks) {
            job.ensureActive()
            Mats().use { pass ->
                for (contour in pass.largest(mask, 2)) {
                    if (Imgproc.contourArea(contour) / frameArea !in 0.24..0.94) continue
                    val coords = contour.toList()
                    if (inset(coords, 2)) continue
                    val mid = center(coords)
                    val visible = pass.visibleLines(contour, distances)
                    val hull = pass.floatPoints(pass.hull(contour))
                    val area = Imgproc.contourArea(hull)
                    val hypotheses = mutableListOf<List<Point>>()
                    for (triple in combinations(visible, 3)) {
                        for (near in triple.map { it.inward(mid) }) {
                            val siblings = triple.map { it.inward(mid) }.filter { it != near }
                            if (siblings.size != 2 || siblings[0].dot(siblings[1]) > -0.80 ||
                                siblings.any { abs(it.dot(near)) > 0.35 }) continue
                            val projection = coords.map { (it.x * near.a + it.y * near.b).toFloat() }.sorted().toFloatArray()
                            val far = Line(-near.a, -near.b, quantile(projection, 0.99))
                            frameQuad(triple + far, mid, 0.16 * side)?.takeIf { q ->
                                q.any { it.x < 0 || it.y < 0 || it.x > width - 1 || it.y > height - 1 }
                            }?.let(hypotheses::add)
                        }
                    }
                    for (count in 1..2) {
                        for (physical in combinations(visible, 4 - count)) {
                            for (border in combinations(frame, count)) {
                                frameQuad(physical + border, mid, 0.0)?.let(hypotheses::add)
                            }
                        }
                    }
                    for (q in hypotheses) {
                        job.ensureActive()
                        Mats().use { test ->
                            val clipped = test.mat()
                            val visibleArea = Imgproc.intersectConvexConvex(test.floatPoints(q), polygon, clipped).toDouble()
                            if (visibleArea / area !in 0.82..1.15) return@use
                            val overlap = Imgproc.intersectConvexConvex(clipped, hull, test.mat())
                            val iou = overlap / (visibleArea + area - overlap)
                            if (iou < 0.90) return@use
                            val tangents = q.indices.map { i ->
                                (q.cycle(i + 1) - q[i]).let { it * (1 / it.length()) }
                            }
                            val skew = tangents.indices.maxOf { abs(tangents[it].dot(tangents.cycle(it + 1))) }
                            val outside = q.maxOf { maxOf(0.0, -it.x, -it.y, it.x - width + 1, it.y - height + 1) }
                            proposals.add(Proposal(iou - 0.12 * skew - 0.30 * outside / side, q))
                        }
                    }
                }
            }
        }
        choose(proposals)
    }

    fun rejectsSurface(q: List<Point>, distance: FloatArray): Boolean {
        val contacts = q.map { p -> listOf(p.x < 4, p.x >= width - 4, p.y < 4, p.y >= height - 4) }
        if (contacts.sumOf { row -> row.count { it } } != 2) return false
        val isolated = (0..1).any { axis ->
            val a = contacts.indexOfFirst { it[axis * 2] }
            val b = contacts.indexOfFirst { it[axis * 2 + 1] }
            a >= 0 && b >= 0 && abs(a - b) == 2
        }
        if (!isolated) return false
        val weak = BooleanArray(4)
        val doubtful = BooleanArray(4)
        for (i in q.indices) {
            val bands = bands(q, i)
            val support = bands.map { distance[index(it.edge)] < max(2.0, 0.008 * side) }
            weak[i] = support.chunked(20).count { part -> part.count { it } < 4 } >= 2 &&
                support.count { it } < 44
            doubtful[i] = bands.count { paper[index(it.inner)] } < 44
        }
        return (0..1).any { weak[it] && weak[it + 2] && doubtful[it] && doubtful[it + 2] } ||
            weak.any { it } && tiles(q) { paper[it] }.count { it >= 0.45 } / 36.0 < 0.60
    }

    fun rejectsText(q: List<Point>, text: Mat): Boolean {
        val ink = text.bytes()
        val textDensity = mutableListOf<Double>()
        val transitions = mutableListOf<Double>()
        for (i in q.indices) {
            val samples = bands(q, i, max(4.0, 0.025 * side), towardCenter = true)
            textDensity.add(samples.count { ink[index(it.inner)] != 0.toByte() } / 80.0)
            val valid = samples.filter { it.outer.x.roundToInt() in 0 until width && it.outer.y.roundToInt() in 0 until height }
            if (valid.size > 30) transitions.add(
                (valid.count { paper[index(it.inner)] } - valid.count { paper[index(it.outer)] }) / valid.size.toDouble(),
            )
        }
        return textDensity.max() > 0.03 && (transitions.isEmpty() || median(transitions) < 0.075)
    }

    private fun choose(proposals: List<Proposal>): List<Point> {
        val best = proposals.maxByOrNull { it.score } ?: return emptyList()
        if (proposals.any { it.score >= 0.985 * best.score &&
                it.corners.zip(best.corners).sumOf { (a, b) -> (a - b).length() } / 4 > 0.08 * side
            }) return emptyList()
        return best.corners
    }

    private fun Mats.largest(mask: Mat, limit: Int) =
        contours(mask, Imgproc.RETR_EXTERNAL).sortedByDescending(Imgproc::contourArea).take(limit)

    private fun inset(q: List<Point>, margin: Int) = q.all {
        it.x >= margin && it.y >= margin && it.x < width - margin && it.y < height - margin
    }

    private fun index(p: Point) = p.y.roundToInt().coerceIn(0, height - 1) * width +
        p.x.roundToInt().coerceIn(0, width - 1)

    private data class Band(val edge: Point, val inner: Point, val outer: Point)

    private fun bands(q: List<Point>, i: Int, offset: Double = max(3.0, 0.017 * side), towardCenter: Boolean = false): List<Band> {
        val start = q[i]
        val end = q.cycle(i + 1)
        val edge = end - start
        val normal = if (towardCenter) center(q) - (start + end) * 0.5 else Point(-edge.y, edge.x)
        val shift = normal * (offset / max(normal.length(), 1e-6))
        return List(80) {
            val point = start + edge * (0.08 + 0.84 * it / 79)
            Band(point, point + shift, point - shift)
        }
    }

    private fun tiles(q: List<Point>, test: (Int) -> Boolean): DoubleArray {
        val sum = DoubleArray(36)
        for (row in 0 until 72) {
            val v = 0.12 + 0.76 * row / 71
            val left = q[0] * (1 - v) + q[3] * v
            val right = q[1] * (1 - v) + q[2] * v
            for (col in 0 until 72) {
                val u = 0.12 + 0.76 * col / 71
                if (test(index(left * (1 - u) + right * u))) sum[row / 12 * 6 + col / 12]++
            }
        }
        return DoubleArray(36) { sum[it] / 144 }
    }

    private fun Mats.visibleLines(contour: MatOfPoint, distances: FloatArray): List<Line> {
        val boundary = mask(height, width) { false }
        Imgproc.drawContours(boundary, listOf(contour), -1, Scalar.all(255.0), 1)
        val pixels = boundary.bytes()
        val joined = mask(height, width) {
            pixels[it] != 0.toByte() && it / width in 4 until height - 4 && it % width in 4 until width - 4 &&
                distances[it] <= max(3.0, 0.009 * side)
        }
        val segments = mat()
        Imgproc.HoughLinesP(joined, segments, 1.0, PI / 180, max(12, (0.04 * side).toInt()), 0.17 * side, 0.05 * side)
        val visible = mutableListOf<Line>()
        for (segment in segments.ints().toList().chunked(4).sortedByDescending {
            kotlin.math.hypot((it[2] - it[0]).toDouble(), (it[3] - it[1]).toDouble())
        }) {
            val a = Point(segment[0].toDouble(), segment[1].toDouble())
            val b = Point(segment[2].toDouble(), segment[3].toDouble())
            val delta = b - a
            val length = delta.length()
            if (length == 0.0) continue
            val line = Line(-delta.y / length, delta.x / length, (delta.y * a.x - delta.x * a.y) / length)
            if (visible.any { abs(it.at((a + b) * 0.5)) < 0.025 * side && abs(it.dot(line)) > 0.98 }) continue
            visible.add(line)
            if (visible.size == 7) break
        }
        return visible
    }

    private data class Line(val a: Double, val b: Double, val c: Double) {
        fun dot(other: Line) = a * other.a + b * other.b
        fun at(p: Point) = a * p.x + b * p.y + c
        fun inward(p: Point) = if (at(p) >= 0) this else Line(-a, -b, -c)
    }

    private fun frameQuad(lines: List<Line>, middle: Point, margin: Double): List<Point>? {
        val ordered = lines.map { it.inward(middle) }.sortedBy { atan2(it.b, it.a) }
        val points = ordered.indices.map { i ->
            val x = ordered[i]
            val y = ordered.cycle(i + 1)
            val determinant = x.a * y.b - x.b * y.a
            if (abs(determinant) < 1e-6) return null
            val p = Point((x.b * y.c - x.c * y.b) / determinant, (x.c * y.a - x.a * y.c) / determinant)
            if (p.x !in -3.0 - margin..width + 2.0 + margin || p.y !in -3.0 - margin..height + 2.0 + margin) return null
            if (margin == 0.0) Point(p.x.coerceIn(0.0, width - 1.0), p.y.coerceIn(0.0, height - 1.0)) else p
        }
        val q = order(points)
        return q.takeIf { convex(q) && q.indices.minOf { (q[it] - q.cycle(it + 1)).length() } > 0.14 * side }
    }
}

internal fun convex(q: List<Point>): Boolean {
    val turns = q.indices.map {
        val a = q.cycle(it + 1) - q[it]
        val b = q.cycle(it + 2) - q.cycle(it + 1)
        a.x * b.y - a.y * b.x
    }
    return turns.all { it > 0 } || turns.all { it < 0 }
}

private fun quantile(sorted: FloatArray, fraction: Double): Double {
    val position = sorted.lastIndex * fraction
    val left = position.toInt()
    return sorted[left] + (sorted[minOf(left + 1, sorted.lastIndex)] - sorted[left]) * (position - left)
}

private fun <T> combinations(items: List<T>, count: Int): List<List<T>> {
    if (count == 0) return listOf(emptyList())
    return (0..items.size - count).flatMap { index ->
        combinations(items.subList(index + 1, items.size), count - 1).map { listOf(items[index]) + it }
    }
}
