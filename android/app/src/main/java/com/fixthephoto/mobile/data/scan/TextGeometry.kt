package com.fixthephoto.mobile.data.scan

import kotlin.coroutines.CoroutineContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt
import kotlinx.coroutines.ensureActive
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.imgproc.Imgproc

internal object TextGeometry {
    data class Component(
        val x: Int, val y: Int, val w: Int, val h: Int, val area: Int, val cx: Double, val cy: Double,
    ) {
        val right get() = x + w
        val bottom get() = y + h
        fun overlap(other: Component) = min(bottom, other.bottom) - max(y, other.y) > 0.5 * min(h, other.h)
    }

    data class Text(val mask: Mat, val characters: List<Component>)
    data class Baseline(val used: Int = 0, val score: Double = 0.0)
    data class Votes(val up: Int = 0, val down: Int = 0)
    data class Direction(val glyph: Baseline, val punct: Votes, val components: Int) {
        val axisEvidence get() = glyph.used * abs(glyph.score) + 5.0 * abs(punct.up - punct.down)
    }

    /** A null result preserves the input because the reading direction is unresolved. */
    fun orientation(input: Mat, context: CoroutineContext): Int? = Mats().use { scope ->
        val turned = scope.turn(input, 90)
        val evidence = scope.textEvidence(input)
        val asIs = direction(input, evidence = evidence)
        context.ensureActive()
        val rotated = direction(turned)
        context.ensureActive()
        val hint = axis(evidence).accepted
        val total = asIs.axisEvidence + rotated.axisEvidence
        if (!hint && total > 0 && abs(asIs.axisEvidence - rotated.axisEvidence) / total < 0.30) return null
        val vertical = hint || rotated.axisEvidence > asIs.axisEvidence
        val (glyph, punct) = if (vertical) rotated else asIs
        val votes = punct.up + punct.down
        val upright = when {
            glyph.used >= 30 && abs(glyph.score) >= 0.20 -> glyph.score > 0
            votes >= 4 && abs(punct.up - punct.down) >= 0.8 * votes -> punct.up > punct.down
            else -> bars(if (vertical) turned else input).let { if (it.accepted) it.score > 0 else return null }
        }
        (if (vertical) 90 else 0) + (if (upright) 0 else 180)
    }

    fun characterScale(input: Mat): Pair<Int, Double> = Mats().use { scope ->
        val components = scope.textEvidence(input).characters
        components.size to if (components.isEmpty()) 14.0 else median(components.map { max(it.w, it.h).toDouble() })
    }

    fun direction(input: Mat, side: Int = 1300, paper: Boolean = false, evidence: Text? = null): Direction = Mats().use {
        val characters = (evidence ?: it.textEvidence(input, side, paper)).characters
        val glyph = glyphDirection(characters)
        val punct = Mats().use { scope -> punctuation(scope, input, side) }
        Direction(glyph, punct, characters.size)
    }

    private fun Mats.components(mask: Mat, select: (Component) -> Boolean = { true }): Pair<List<Component>, Mat> {
        val labels = mat()
        val stats = mat()
        val centers = mat()
        val count = Imgproc.connectedComponentsWithStats(mask, labels, stats, centers, 8)
        val values = stats.ints()
        val positions = DoubleArray(count * 2).also { centers.get(0, 0, it) }
        val keep = BooleanArray(count)
        val items = ArrayList<Component>()
        for (label in 1 until count) {
            val start = label * 5
            val component = Component(values[start], values[start + 1], values[start + 2], values[start + 3],
                values[start + 4], positions[label * 2], positions[label * 2 + 1])
            if (select(component)) {
                items.add(component)
                keep[label] = true
            }
        }
        val labelPixels = labels.ints()
        return items to mask(mask.rows(), mask.cols()) { keep[labelPixels[it]] }
    }

    private fun Mats.ink(gray: Mat): Mat {
        val ink = sauvola(gray, 41, 0.15)
        Core.bitwise_not(ink, ink)
        val long = max(35, gray.sizeShort() / 12)
        val rules = mat()
        val vertical = mat()
        Imgproc.morphologyEx(ink, rules, Imgproc.MORPH_OPEN, kernel(long, 1))
        Imgproc.morphologyEx(ink, vertical, Imgproc.MORPH_OPEN, kernel(1, long))
        Core.bitwise_or(rules, vertical, rules)
        Core.bitwise_not(rules, rules)
        Core.bitwise_and(ink, rules, ink)
        return ink
    }

    fun Mats.textEvidence(input: Mat, maxSide: Int = 1300, paper: Boolean = false): Text {
        val gray = gray(resized(input, maxSide))
        val side = gray.sizeShort()
        val background = if (paper) {
            val k = max(15,side/40) or 1
            val closed = mat()
            Imgproc.morphologyEx(gray,closed,Imgproc.MORPH_CLOSE,kernel(k,k))
            val values = closed.bytes()
            val bins = IntArray(256)
            for (v in values) bins[v.unsigned()]++
            var count = 0
            val level = .65*bins.indices.first { count+=bins[it]; count>=.95*values.size }
            BooleanArray(values.size) { values[it].unsigned()>=level }
        } else null
        val (characters, mask) = components(ink(gray)) {
            (background == null || background[it.cy.toInt()*gray.cols()+it.cx.toInt()]) &&
            it.w >= 2 && it.h >= 2 && it.w <= 0.075 * side && it.h <= 0.075 * side &&
                it.area >= 6 && it.area <= max(100.0, 0.0012 * side * side) && it.w.toDouble() / it.h in 0.15..6.0
        }
        return Text(mask, characters)
    }

    private fun <T> List<T>.evenSample(limit: Int) = if (size <= limit) this else List(limit) { this[it * lastIndex / (limit - 1)] }

    private fun glyphDirection(characters: List<Component>): Baseline {
        if (characters.size < 30) return Baseline()
        val sample = characters.evenSample(1500)
        val unit = median(sample.map { it.h.toDouble() })
        val glyphs = sample.filter { it.h >= 0.6 * unit }
        var used = 0
        var topScatter = 0.0
        var bottomScatter = 0.0
        for (glyph in glyphs) {
            val neighbors = glyphs.filter { abs(it.cx - glyph.cx) < 4 * unit && glyph.overlap(it) }
            if (neighbors.size < 4) continue
            used++
            topScatter += abs(glyph.y - median(neighbors.map { it.y.toDouble() })).coerceAtMost(unit)
            bottomScatter += abs(glyph.bottom - median(neighbors.map { it.bottom.toDouble() })).coerceAtMost(unit)
        }
        return Baseline(used, if (used < 30) 0.0 else (topScatter - bottomScatter) / max(1e-6, topScatter + bottomScatter))
    }

    private fun punctuation(scope: Mats, input: Mat, maxSide: Int): Votes = with(scope) {
        val gray = gray(resized(input, maxSide, enlarge = true))
        val side = gray.sizeShort()
        val all = components(ink(gray)).first
        val charlike = all.filter {
            it.h >= 4 && it.w >= 2 && it.h <= 0.075 * side && it.w <= 0.075 * side &&
                it.w.toDouble() / it.h in 0.15..6.0 && it.area >= 6
        }
        if (charlike.size < 10) return Votes()
        val unit = median(charlike.map { it.h.toDouble() })
        val glyphs = charlike.filter { it.h >= 0.6 * unit }.evenSample(3000)
        val marks = all.filter {
            it.h >= 0.12 * unit && it.h < 0.5 * unit && it.w < 0.7 * unit &&
                it.w <= 2 * it.h && it.h <= 2.5 * it.w && it.area >= 3
        }.evenSample(3000)
        val partners = (glyphs + marks).filter { it.w < 1.5 * unit }
        var up = 0
        var down = 0
        for (mark in marks) {
            if (partners.any { other ->
                    other !== mark && other.x < mark.right && other.right > mark.x &&
                        max(other.y - mark.bottom, mark.y - other.bottom) < 0.8 * unit
                }) continue
            val middle = (mark.y + mark.bottom) / 2.0
            var left: Component? = null
            var right: Component? = null
            var leftGap = unit
            var rightGap = unit
            for (glyph in glyphs) {
                if (middle <= glyph.y - 0.35 * glyph.h || middle >= glyph.bottom + 0.35 * glyph.h) continue
                val toLeft = mark.x - glyph.right
                val toRight = glyph.x - mark.right
                if (toLeft > -0.15 * unit && toLeft < leftGap) {
                    left = glyph
                    leftGap = toLeft.toDouble()
                }
                if (toRight > -0.15 * unit && toRight < rightGap) {
                    right = glyph
                    rightGap = toRight.toDouble()
                }
            }
            if (left == null || right == null || !left.overlap(right)) continue
            val top = (left.y + right.y) / 2.0
            val bottom = (left.bottom + right.bottom) / 2.0
            val position = (middle - top) / max(1.0, bottom - top)
            if (position > 0.65) up++
            if (position < 0.35) down++
        }
        Votes(up, down)
    }

    data class Axis(val ratio: Double = 1.0, val rows: Double = 0.0, val cols: Double = 0.0, val accepted: Boolean = false)

    fun axis(text: Text): Axis {
        val items = text.characters.evenSample(1200)
        if (items.size < 30) return Axis()
        val scale = max(3.0, median(items.map { min(it.w, it.h).toDouble() }))
        val radius = min(70.0, 6 * scale)
        val lower = scale * 0.65
        var horizontal = 0.0
        var vertical = 0.0
        var neighbors = 0
        for (item in items) {
            var h = Double.POSITIVE_INFINITY
            var v = Double.POSITIVE_INFINITY
            for (other in items) {
                val dx = abs(item.cx - other.cx)
                val dy = abs(item.cy - other.cy)
                if (dx > lower && dx < radius && dy < lower) h = min(h, dx)
                if (dy > lower && dy < radius && dx < lower) v = min(v, dy)
            }
            horizontal += scale / (h + scale)
            vertical += scale / (v + scale)
            if (v.isFinite()) neighbors++
        }
        val width = text.mask.cols()
        val rows = DoubleArray(text.mask.rows())
        val cols = DoubleArray(width)
        text.mask.bytes().forEachIndexed { index, byte ->
            if (byte != 0.toByte()) {
                rows[index / width]++
                cols[index % width]++
            }
        }
        val ratio = (vertical + 0.01) / (horizontal + 0.01)
        val rowEnergy = profileEnergy(rows, scale)
        val columnEnergy = profileEnergy(cols, scale)
        return Axis(ratio, rowEnergy, columnEnergy,
            ratio > 1.55 && columnEnergy > rowEnergy * 1.12 && neighbors > items.size * 0.55)
    }

    private fun profileEnergy(profile: DoubleArray, scale: Double): Double = Mats().use {
        val start = profile.indexOfFirst { it > 0 }
        val end = profile.indexOfLast { it > 0 }
        if (start == -1) return 0.0
        val values = profile.copyOfRange(start, end + 1)
        val column = it.doubles(values.size, 1, *values)
        Imgproc.GaussianBlur(column, column, org.opencv.core.Size(1.0, 0.0), scale * 0.6)
        column.get(0, 0, values)
        return values.sumOf { it * it } / values.size / (values.average().pow(2) + 1e-6)
    }

    data class Bars(val score: Double, val accepted: Boolean, val components: List<Component>)

    fun bars(input: Mat): Bars = Mats().use { scope ->
        with(scope) {
            val work = resized(input, 1000, enlarge = true, upscale = Imgproc.INTER_LINEAR)
            val hsv = hsv(work).bytes()
            val colored = mask(work.rows(), work.cols()) { hsv[it * 3 + 1].unsigned() > 60 && hsv[it * 3 + 2].unsigned() > 40 }
            Imgproc.morphologyEx(colored, colored, Imgproc.MORPH_OPEN, kernel(5, 5))
            val bars = components(colored) {
                it.area > 0.0004 * work.total() && it.area.toDouble() / (it.w * it.h) > 0.7 &&
                    it.w < 0.9 * work.cols() && it.h < 0.9 * work.rows()
            }.first
            if (bars.size < 3) return Bars(0.0, false, bars)
            fun variation(values: List<Double>): Double {
                val mean = values.average()
                return sqrt(values.sumOf { (it - mean).pow(2) } / values.size) / mean
            }
            fun mad(values: List<Double>): Double {
                val middle = median(values)
                return median(values.map { abs(it - middle) })
            }
            val widths = bars.map { it.w.toDouble() }
            val heights = bars.map { it.h.toDouble() }
            val vertical = variation(widths) <= variation(heights)
            val anchored = mad(bars.map { (if (vertical) it.bottom else it.x).toDouble() })
            val free = mad(bars.map { (if (vertical) it.y else it.right).toDouble() })
            val score = (free - anchored) / max(free + anchored, 1e-6)
            val spread = max(free, anchored) / max(1.0, median(if (vertical) heights else widths))
            Bars(score, abs(score) >= 0.5 && spread >= 0.1, bars)
        }
    }
}
