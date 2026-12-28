package com.fixthephoto.mobile.data.scan

import android.content.Context
import kotlin.coroutines.CoroutineContext
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sign
import kotlinx.coroutines.ensureActive
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfFloat
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.HOGDescriptor

internal class OrientationFusion(context: Context) {
    private val characterModel by lazy { context.weights("charshape", 2350) }
    private val fusionModel by lazy { context.weights("fusion", 18) }
    private val hog by lazy { HOGDescriptor(Size(16.0, 16.0), Size(8.0, 8.0), Size(4.0, 4.0), Size(4.0, 4.0), 9) }

    data class Glyphs(val votes: DoubleArray = DoubleArray(4), val count: Int = 0, val aspect: Double = 0.0)
    data class Fusion(val degrees: Int?, val probability: Double, val rechecked: Boolean, val scores: Map<Int,Double>)

    fun analysisSide(view: Mat, text: TextGeometry.Text): Int {
        val glyphs = text.characters
        if (glyphs.size < 10) return 1300
        val height = median(glyphs.map { it.h.toDouble() })
        return if (height < 7 && view.sizeLong() > 1300) minOf(2600, view.sizeLong(), (9100 / max(height, 2.0)).toInt())
        else 1300
    }

    fun glyphs(text: TextGeometry.Text, job: CoroutineContext): Glyphs = Mats().use { scope ->
        if (text.characters.isEmpty()) return Glyphs()
        val labels = scope.mat()
        val stats = scope.mat()
        val centers = scope.mat()
        val count = Imgproc.connectedComponentsWithStats(text.mask, labels, stats, centers, 8)
        val items = stats.ints()
        val fontHeight = median((1 until count).map { items[it * 5 + 3].toDouble() })
        val aspects = (1 until count).mapNotNull { id ->
            val w = items[id * 5 + 2]
            val h = items[id * 5 + 3]
            if (max(w, h) >= 5 && items[id * 5 + 4] >= 10) ln(h.toDouble() / w) else null
        }
        val slots = (1 until count).toList().let { ids ->
            if (ids.size <= 1500) ids else ids.shuffled(kotlin.random.Random(0)).take(1500)
        }
        val bits = labels.ints()
        val labelWidth = labels.cols()
        val result = DoubleArray(4)
        val patch16 = scope.mat()
        val patch8 = scope.mat()
        val features = scope.own(MatOfFloat())
        val weights = characterModel
        var used = 0
        for (id in slots) {
            job.ensureActive()
            val x = items[id * 5]
            val y = items[id * 5 + 1]
            val w = items[id * 5 + 2]
            val h = items[id * 5 + 3]
            val size = max(w, h)
            if (size < 5 || size.toDouble() / min(w, h) > 2.5) continue
            Mats().use { glyph ->
                val square = glyph.own(Mat.zeros(size, size, CvType.CV_8U))
                val roi = glyph.own(square.submat(Rect((size - w) / 2, (size - h) / 2, w, h)))
                roi.put(0, 0, ByteArray(w * h) { pixel ->
                    if (bits[(y + pixel / w) * labelWidth + x + pixel % w] == id) 255.toByte() else 0
                })
                Imgproc.resize(square, patch16, Size(16.0, 16.0), 0.0, 0.0, Imgproc.INTER_AREA)
                Imgproc.resize(square, patch8, Size(8.0, 8.0), 0.0, 0.0, Imgproc.INTER_AREA)
                hog.compute(patch16, features)
                val gradients = features.toArray()
                val coarse = patch8.bytes()
                val shape = DoubleArray(391) { i ->
                    val value = when (i) {
                        in 0..323 -> gradients[i].toDouble()
                        in 324..387 -> coarse[i - 324].unsigned() / 255.0
                        388 -> ln(w.toDouble() / h)
                        389 -> ln(h / fontHeight)
                        else -> ln(w / fontHeight)
                    }
                    (value - weights[i]) / weights[391 + i]
                }
                val score = DoubleArray(4) { rotation ->
                    val start = 782 + 391 * rotation
                    shape.indices.sumOf { shape[it] * weights[start + it] } + weights[2346 + rotation]
                }
                val peak = score.max()
                val sum = score.sumOf { exp(it - peak) }
                score.indices.forEach { i -> result[i] += ln((exp(score[i] - peak) / sum).coerceIn(0.03, 1.0)) }
                used++
            }
        }
        Glyphs(result, used, if (aspects.size >= 20) median(aspects) else 0.0)
    }

    fun decide(
        upright: TextGeometry.Direction, sideways: TextGeometry.Direction,
        axis: TextGeometry.Axis, bars: Pair<TextGeometry.Bars, TextGeometry.Bars>,
        glyphs: Glyphs, view: Mat, sideLimit: Int, job: CoroutineContext, paper: Boolean,
        probe: Boolean = false,
    ): Fusion {
        val model = fusionModel
        val s = glyphs.votes
        val vote = if (glyphs.count >= 20) (logAdd(s[0], s[2]) - logAdd(s[1], s[3])) / glyphs.count else 0.0
        val line = lineSupport(upright).zip(lineSupport(sideways)).map { (a, b) -> a - b }
        val axisFeatures = line + listOf(ln(axis.ratio), ln((axis.cols + 1e-3) / (axis.rows + 1e-3)),
            if (axis.accepted) 1.0 else 0.0, vote * 5, glyphs.aspect)
        val vertical = sigmoid(axisFeatures.indices.sumOf { axisFeatures[it] * model[it] } + model[10])

        fun direction(c: TextGeometry.Direction, bars: TextGeometry.Bars, vertical: Boolean): Double {
            val (up, down) = if (vertical) 3 to 1 else 0 to 2
            val shape = if (glyphs.count >= 20) 5 * (s[up] - s[down]) / glyphs.count else 0.0
            val marks = c.punct.up - c.punct.down
            val features = listOf(c.glyph.score * min(c.glyph.used, 150) / 150,
                marks / (c.punct.up + c.punct.down + 2.0), marks.toDouble().sign * ln1p(abs(marks).toDouble()),
                if (bars.accepted) rounded(bars.score) else 0.0, shape, shape.coerceIn(-1.0, 1.0))
            return sigmoid(features.indices.sumOf { features[it] * model[11 + it] } + model[17])
        }

        val up = direction(upright, bars.first, false)
        val side = direction(sideways, bars.second, true)
        val probabilities = linkedMapOf(0 to (1 - vertical) * up, 180 to (1 - vertical) * (1 - up),
            90 to vertical * side, 270 to vertical * (1 - side))
        var rechecked = false
        if (!probe && probabilities.values.max() < .75 && glyphs.count >= 20) Mats().use { m ->
            val long = view.sizeLong()
            var limit = minOf(2000,kotlin.math.round(1.6 * min(long,sideLimit)).toInt())
            if (limit <= 1.1 * min(long,sideLimit)) limit = kotlin.math.round(.8 * sideLimit).toInt()
            val rotated = m.resized(m.turn(view,90),max(limit,long),enlarge=true)
            val other = m.turn(rotated,90)
            val text = TextGeometry.run { m.textEvidence(rotated,limit,paper) }
            val alt = this.glyphs(text,job)
            if (alt.count >= 20) {
                val axis2 = TextGeometry.run { axis(m.textEvidence(rotated,1300,paper)) }
                val read = decide(TextGeometry.direction(rotated, limit, paper, text), TextGeometry.direction(other, limit,paper),
                    axis2, TextGeometry.bars(rotated) to TextGeometry.bars(other), alt, rotated, limit, job, paper, true)
                probabilities.replaceAll { turn, p -> (p + read.scores.getValue((turn+270)%360))/2 }
                rechecked = true
            }
        }
        val best = probabilities.maxBy { it.value }
        return Fusion(best.key.takeIf { best.value >= .5 && glyphs.count >= 10 }, best.value, rechecked, probabilities)
    }

    private fun lineSupport(direction: TextGeometry.Direction): List<Double> {
        val used = ln1p(direction.glyph.used.toDouble())
        return listOf(used, used * abs(direction.glyph.score), ln1p((direction.punct.up + direction.punct.down).toDouble()),
            ln1p(abs(direction.punct.up - direction.punct.down).toDouble()), ln1p(direction.components.toDouble()))
    }

    private fun logAdd(a: Double, b: Double) = max(a, b) + ln1p(exp(-abs(a - b)))
    private fun sigmoid(x: Double) = 1 / (1 + exp(-x))
    private fun rounded(x: Double) = kotlin.math.round(x * 1000) / 1000

    private fun Context.weights(name: String, size: Int): DoubleArray {
        val bytes = assets.open("orientation/$name.f64").use { it.readBytes() }
        check(bytes.size == size * Double.SIZE_BYTES)
        return DoubleArray(size).also {
            java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asDoubleBuffer().get(it)
        }
    }
}
