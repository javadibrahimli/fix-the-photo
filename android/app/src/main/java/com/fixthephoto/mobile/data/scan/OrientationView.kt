package com.fixthephoto.mobile.data.scan

import kotlin.coroutines.CoroutineContext
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlinx.coroutines.ensureActive
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/** Restricts orientation evidence to the document while leaving the output photo untouched. */
internal fun Mats.orientationView(input: Mat, job: CoroutineContext): Mat {
    val paper = paperRegion(input)
    var view = if (paper != null) cropPaper(input, paper) else textBlock(input)
    val candidate = listOf(0, 90).map { degrees -> projectionSkew(turn(view, degrees), job) }
        .filter { it.first != 0.0 }.maxByOrNull { it.second }
    if (candidate != null) view = rotate(view, candidate.first).first
    val light = gray(resized(view, 800)).bytes()
    val counts = IntArray(256)
    light.forEach { counts[it.unsigned()]++ }
    if (counts.take(100).sum() > light.size / 2) {
        view = mat().also { Core.bitwise_not(view, it) }
    }
    val rawCount = Mats().use { TextGeometry.run { it.textEvidence(input).characters.size } }
    val viewCount = Mats().use { TextGeometry.run { it.textEvidence(view).characters.size } }
    return if (viewCount >= 30 && viewCount >= rawCount * 0.5) view else input
}

private data class PaperRegion(val mask: Mat, val angle: Double)

private fun Mats.paperRegion(input: Mat): PaperRegion? {
    val g = gray(resized(input, 1000, enlarge = true, upscale = Imgproc.INTER_LINEAR))
    val k = max(9, (0.025 * g.sizeLong()).toInt() or 1)
    val background = mat()
    Imgproc.morphologyEx(g, background, Imgproc.MORPH_CLOSE, kernel(k, k))
    Imgproc.GaussianBlur(background, background, Size(0.0, 0.0), 3.0)
    Imgproc.threshold(background, background, 0.0, 255.0, Imgproc.THRESH_BINARY or Imgproc.THRESH_OTSU)
    Imgproc.morphologyEx(background, background, Imgproc.MORPH_OPEN, kernel(k, k))
    val labels = mat()
    val stats = mat()
    val n = Imgproc.connectedComponentsWithStats(background, labels, stats, mat(), 8)
    if (n < 2) return null
    val st = stats.ints()
    val owner = (1 until n).maxBy { st[it * 5 + 4] }
    val area = st[owner * 5 + 4]
    if (area / g.total().toDouble() !in 0.08..0.93) return null
    val ids = labels.ints()
    val mask = mask(g.rows(), g.cols()) { ids[it] == owner }
    val contour = contours(mask, Imgproc.RETR_EXTERNAL).maxByOrNull { Imgproc.contourArea(it) } ?: return null
    val rect = Imgproc.minAreaRect(floatPoints(contour.toList()))
    if (area / max(1.0, rect.size.area()) <= 0.6) return null
    val angle = (rect.angle + 135) % 90 - 45
    return PaperRegion(mask, if (abs(angle) >= 1) angle else 0.0)
}

private fun Mats.cropPaper(input: Mat, paper: PaperRegion): Mat {
    val full = mat()
    Imgproc.resize(paper.mask, full, input.size(), 0.0, 0.0, Imgproc.INTER_NEAREST)
    val view = if (paper.angle == 0.0) input else {
        val (rotated, transform) = rotate(input, paper.angle)
        Imgproc.warpAffine(full, full, transform, rotated.size(), Imgproc.INTER_NEAREST)
        rotated
    }
    val bounds = Imgproc.boundingRect(full)
    return if (bounds.area() == 0.0) input else own(view.submat(bounds))
}

private fun Mats.textBlock(input: Mat): Mat {
    val text = TextGeometry.run { textEvidence(input) }
    val chars = text.characters
    if (chars.size < 20) return input
    val marks = mask(text.mask.rows(), text.mask.cols()) { false }
    for (c in chars) {
        Imgproc.rectangle(marks, Point(c.x.toDouble(), c.y.toDouble()),
            Point(c.right - 1.0, c.bottom - 1.0), Scalar.all(255.0), Imgproc.FILLED)
    }
    val k = max(3, (5 * median(chars.map { it.h.toDouble() })).toInt())
    Imgproc.dilate(marks, marks, kernel(k, k))
    val labels = mat()
    val stats = mat()
    val n = Imgproc.connectedComponentsWithStats(marks, labels, stats, mat(), 8)
    if (n < 2) return input
    val ids = labels.ints()
    val counts = IntArray(n)
    val st = stats.ints()
    chars.forEach { counts[ids[it.cy.toInt() * marks.cols() + it.cx.toInt()]]++ }
    val keep = (1 until n).filter { counts[it] >= 0.15 * chars.size }.ifEmpty {
        listOf((1 until n).maxBy { counts[it] })
    }
    val x0 = keep.minOf { st[it * 5] }
    val y0 = keep.minOf { st[it * 5 + 1] }
    val x1 = keep.maxOf { st[it * 5] + st[it * 5 + 2] }
    val y1 = keep.maxOf { st[it * 5 + 1] + st[it * 5 + 3] }
    val padX = 0.04 * (x1 - x0)
    val padY = 0.04 * (y1 - y0)
    val sx = input.cols().toDouble() / marks.cols()
    val sy = input.rows().toDouble() / marks.rows()
    val left = max(0, ((x0 - padX) * sx).toInt())
    val top = max(0, ((y0 - padY) * sy).toInt())
    val right = min(input.cols(), ((x1 + padX) * sx).toInt())
    val bottom = min(input.rows(), ((y1 + padY) * sy).toInt())
    val rect = Rect(left, top, right - left, bottom - top)
    return if (rect.area() < 0.05 * input.total()) input else own(input.submat(rect))
}

private fun rotateMatrix(input: Mat, angle: Double) =
    Imgproc.getRotationMatrix2D(Point((input.cols() - 1) / 2.0, (input.rows() - 1) / 2.0), angle, 1.0)

private fun Mats.rotate(input: Mat, angle: Double): Pair<Mat, Mat> {
    val transform = own(rotateMatrix(input, angle))
    val cos = abs(transform.get(0, 0)[0])
    val sin = abs(transform.get(0, 1)[0])
    val w = ceil(input.cols() * cos + input.rows() * sin)
    val h = ceil(input.rows() * cos + input.cols() * sin)
    transform.put(0, 2, transform.get(0, 2)[0] + (w - input.cols()) / 2)
    transform.put(1, 2, transform.get(1, 2)[0] + (h - input.rows()) / 2)
    val rotated = mat()
    Imgproc.warpAffine(input, rotated, transform, Size(w, h), Imgproc.INTER_CUBIC, Core.BORDER_CONSTANT, Scalar.all(255.0))
    return rotated to transform
}

private fun projectionSkew(input: Mat, job: CoroutineContext): Pair<Double, Double> = Mats().use { scope ->
    val text = TextGeometry.run { scope.textEvidence(input) }
    if (text.characters.size < 35) return 0.0 to 0.0
    val mask = scope.resized(text.mask, 700)
    val mapped = scope.mat()
    // All trial rotations share the same 8-bit mask dimensions.
    val width = mask.cols()
    val height = mask.rows()
    val pixels = ByteArray(width * height)
    var zeroEnergy = 0.0
    fun energy(angle: Double): Double {
        job.ensureActive()
        val transform = rotateMatrix(mask, angle)
        try {
            Imgproc.warpAffine(mask, mapped, transform, mask.size(), Imgproc.INTER_NEAREST)
        } finally {
            transform.release()
        }
        mapped.get(0, 0, pixels)
        var index = 0
        var previous = 0
        var total = 0
        var energy = 0.0
        for (y in 0 until height) {
            var count = 0
            val end = index + width
            while (index < end) if (pixels[index++] != 0.toByte()) count++
            if (y > 0) {
                val delta = (count - previous).toDouble()
                energy += delta * delta
            }
            previous = count
            total += count
        }
        val score = energy / (total + 1)
        if (angle == 0.0) zeroEnergy = score
        return score
    }
    val coarse = (-16..16).map { it / 2.0 }.maxBy(::energy)
    val (angle, peak) = (0..9).map { coarse - 0.45 + it / 10.0 }.map { it to energy(it) }.maxBy { it.second }
    val gain = peak / max(1e-6, zeroEnergy)
    if (abs(angle) >= 0.25 && abs(angle) < 7.75 && gain > 1.15) angle to gain else 0.0 to gain
}
