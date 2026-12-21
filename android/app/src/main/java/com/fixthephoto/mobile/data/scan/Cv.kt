package com.fixthephoto.mobile.data.scan

import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

internal class Mats : AutoCloseable {
    private val owned = mutableListOf<Mat>()
    fun <T : Mat> own(value: T): T = value.also { owned.add(it) }
    fun mat(): Mat = own(Mat())
    fun points(points: List<Point>): MatOfPoint = own(MatOfPoint(*points.toTypedArray()))
    fun floatPoints(points: List<Point>): MatOfPoint2f = own(MatOfPoint2f(*points.toTypedArray()))
    fun kernel(width: Int, height: Int): Mat =
        own(Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(width.toDouble(), height.toDouble())))

    override fun close() { owned.asReversed().forEach { it.release() } }
}

internal fun Mat.sizeLong() = max(cols(), rows())
internal fun Mat.sizeShort() = min(cols(), rows())
internal fun Mat.bytes() = ByteArray((total() * channels()).toInt()).also { get(0, 0, it) }
internal fun Mat.floats() = FloatArray((total() * channels()).toInt()).also { get(0, 0, it) }
internal fun Mat.ints() = IntArray((total() * channels()).toInt()).also { get(0, 0, it) }
internal fun Byte.unsigned() = toInt() and 255
internal fun Mats.resized(input: Mat, side: Int, enlarge: Boolean = false, upscale: Int = Imgproc.INTER_CUBIC): Mat {
    if (!enlarge && input.sizeLong() <= side || input.sizeLong() == side) return input
    val scale = side.toDouble() / input.sizeLong()
    val size = Size(max(1, (input.cols() * scale).roundToInt()).toDouble(), max(1, (input.rows() * scale).roundToInt()).toDouble())
    return mat().also { Imgproc.resize(input, it, size, 0.0, 0.0, if (scale > 1) upscale else Imgproc.INTER_AREA) }
}

internal fun Mats.gray(input: Mat): Mat =
    if (input.channels() == 1) input else mat().also { Imgproc.cvtColor(input, it, Imgproc.COLOR_BGR2GRAY) }

internal fun Mats.hsv(input: Mat): Mat = mat().also { Imgproc.cvtColor(input, it, Imgproc.COLOR_BGR2HSV) }
internal fun Mats.doubles(rows: Int, cols: Int, vararg values: Double): Mat =
    own(Mat(rows, cols, CvType.CV_64F)).also { it.put(0, 0, *values) }

internal fun Mats.mask(rows: Int, cols: Int, predicate: (Int) -> Boolean): Mat =
    own(Mat(rows, cols, CvType.CV_8U)).also { result ->
        result.put(0, 0, ByteArray(rows * cols) { if (predicate(it)) 255.toByte() else 0 })
    }

internal fun Mats.contours(input: Mat, mode: Int = Imgproc.RETR_LIST): List<MatOfPoint> {
    val output = mutableListOf<MatOfPoint>()
    Imgproc.findContours(input, output, mat(), mode, Imgproc.CHAIN_APPROX_NONE)
    return output.onEach { own(it) }
}

internal fun Mats.hull(contour: MatOfPoint): List<Point> {
    val indices = own(MatOfInt())
    Imgproc.convexHull(contour, indices)
    val points = contour.toArray()
    return indices.toArray().map { points[it] }
}

internal fun order(points: List<Point>): List<Point> {
    val center = center(points)
    val sorted = points.sortedBy { atan2(it.y - center.y, it.x - center.x) }
    val first = sorted.indices.minBy { sorted[it].x + sorted[it].y }
    return List(4) { sorted[(first + it) % 4] }
}

internal fun center(points: List<Point>) = Point(points.map { it.x }.average(), points.map { it.y }.average())
internal operator fun Point.plus(other: Point) = Point(x + other.x, y + other.y)
internal operator fun Point.minus(other: Point) = Point(x - other.x, y - other.y)
internal operator fun Point.times(scale: Double) = Point(x * scale, y * scale)
internal fun Point.dot(other: Point) = x * other.x + y * other.y
internal fun Point.length() = hypot(x, y)
internal fun <T> List<T>.cycle(index: Int): T = this[Math.floorMod(index, size)]
internal fun median(values: List<Double>): Double {
    if (values.isEmpty()) return 0.0
    val sorted = values.sorted()
    return (sorted[(sorted.size - 1) / 2] + sorted[sorted.size / 2]) * 0.5
}

internal fun Mats.turn(input: Mat, degrees: Int): Mat = if (degrees == 0) input else mat().also {
    val code = when (degrees) {
        90 -> Core.ROTATE_90_CLOCKWISE
        180 -> Core.ROTATE_180
        270 -> Core.ROTATE_90_COUNTERCLOCKWISE
        else -> error("A quarter turn is required")
    }
    Core.rotate(input, it, code)
}

internal fun Mats.sauvola(gray: Mat, requestedWindow: Int = 41, k: Double = 0.2): Mat {
    val window = max(3, min(requestedWindow, gray.sizeShort() / 2 * 2 - 1)) or 1
    val size = Size(window.toDouble(), window.toDouble())
    val pixels = mat().also { gray.convertTo(it, CvType.CV_32F) }
    val mean = mat()
    val square = mat()
    Imgproc.boxFilter(pixels, mean, -1, size, Point(-1.0, -1.0), true, Core.BORDER_REFLECT)
    Core.multiply(pixels, pixels, square)
    Imgproc.boxFilter(square, square, -1, size, Point(-1.0, -1.0), true, Core.BORDER_REFLECT)
    val input = pixels.floats()
    val means = mean.floats()
    val squares = square.floats()
    return mask(gray.rows(), gray.cols()) { i ->
        val average = means[i]
        val deviation = kotlin.math.sqrt(max(0f, squares[i] - average * average))
        input[i] > average * (1 + k * (deviation / 128.0 - 1))
    }
}
