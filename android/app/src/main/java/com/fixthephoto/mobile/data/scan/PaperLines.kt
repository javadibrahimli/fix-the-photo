package com.fixthephoto.mobile.data.scan

import kotlin.coroutines.CoroutineContext
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlinx.coroutines.ensureActive
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

private class Segment(val a: Point, val b: Point) {
    val length = (b-a).length()
    val axis = (b-a) * (1.0/length)
    val mid = (a+b)*0.5
    fun distance(p: Point) = abs((p.x-mid.x)*axis.y - (p.y-mid.y)*axis.x)
}

// Extract at bounded resolution. Local subtraction cancels slow lighting gradients.
// Only use the boosted signal to propose lines, never to validate them.
internal fun paperLines(gray: Mat, context: CoroutineContext): List<Point> = Mats().use { arena ->
    val small = arena.resized(gray, 560)
    val w = small.cols()
    val h = small.rows()
    val d = small.sizeShort()
    if (d < 80) return emptyList()
    val smooth = arena.mat()
    val band = arena.mat()
    val raw = arena.mat()
    Imgproc.GaussianBlur(small, smooth, Size(3.0,3.0), 0.8)
    Imgproc.blur(smooth, band, Size(17.0,17.0))
    Core.addWeighted(smooth, 7.0, band, -7.0, 128.0, band)
    val detector = Imgproc.createLineSegmentDetector(Imgproc.LSD_REFINE_NONE)
    try { detector.detect(band, raw) } finally { detector.clear() }
    if (raw.total() < 4) return emptyList()
    val data = raw.floats()
    fun point(i: Int) = Point(data[i].toDouble(),data[i+1].toDouble())
    val segments = mutableListOf<Segment>()
    // Join interrupted edges across wrinkles. Use the extreme endpoints for a
    // longer baseline, so small angular errors do not grow at a hidden corner.
    val fragments = (data.indices step 4).map { Segment(point(it),point(it+2)) }
        .filter { it.length > d*0.056 }.sortedByDescending { it.length }.take(96)
    val extended = fragments.map { line ->
        var lo = line.a
        var hi = line.b
        for (f in fragments) {
            if (abs(line.axis.dot(f.axis)) < 0.994 || line.distance(f.a)>3 || line.distance(f.b)>3) continue
            for (p in listOf(f.a,f.b)) {
                if ((p-lo).dot(line.axis)<0) lo = p
                if ((p-hi).dot(line.axis)>0) hi = p
            }
        }
        Segment(lo,hi)
    }
    val pixels = smooth.bytes()
    // Require a persistent step of consistent polarity, tolerating folds and occlusion.
    fun support(a: Point, b: Point, winding: Int = 0): Double {
        val v = b-a
        val n = Point(-v.y,v.x)*(1.0/v.length())
        var lighter = 0
        var darker = 0
        for (i in 0 until 32) {
            val p = a+v*((i+2.5)/36)
            // Do not manufacture edge evidence by replicating the frame.
            val dx = 13*abs(n.x)
            val dy = 13*abs(n.y)
            if (p.x < dx || p.x > w-1-dx || p.y < dy || p.y > h-1-dy) continue
            fun sample(offset: Int): Int {
                val x = (p.x+n.x*offset).roundToInt().coerceIn(0,w-1)
                val y = (p.y+n.y*offset).roundToInt().coerceIn(0,h-1)
                return pixels[y*w+x].unsigned()
            }
            val near = sample(3)-sample(-3)
            val far = sample(7)-sample(-7)
            val outer = sample(13)-sample(-13)
            // A nearly white sheet can be slightly darker than its desk.
            // Avoid treating a deep dark rectangle on a light desk as paper.
            if (winding * far < -40) continue
            if (near >= 3 && far >= 2 && outer >= 1) lighter++
            if (near <= -3 && far <= -2 && outer <= -1) darker++
        }
        return (if (lighter >= darker) lighter else -darker)/32.0
    }
    val promising = (fragments + extended).distinctBy { it.a to it.b }
        .filter { it.length >= d*0.10 }
        .map { it to abs(support(it.a,it.b)) }
        .filter { it.second >= 0.40 }
        .sortedByDescending { it.first.length * it.second }
    for ((line, _) in promising) {
        if (segments.none { it.distance(line.a)<4 && it.distance(line.b)<4 }) segments.add(line)
        if (segments.size == 20) break
    }
    val pairs = segments.flatMapIndexed { i, a ->
        segments.drop(i+1).filter { b ->
            abs(a.axis.dot(b.axis)) > 0.90 && a.distance(b.mid) > d*0.23
        }.map { b -> a to b }
    }
    val ranked = mutableListOf<Pair<Double,List<Point>>>()
    for ((i, first) in pairs.withIndex()) {
        context.ensureActive()
        for (j in i+1 until pairs.size) {
            val other = pairs[j]
            if (abs(first.first.axis.dot(other.first.axis)) > 0.55) continue
            val sides = listOf(first.first, other.first, first.second, other.second)
            val q = intersectSides(sides.map { it.a to it.b }) ?: continue
            if (q.any { it.x < 3 || it.x > w-4 || it.y < 3 || it.y > h-4 } || !convex(q)) continue
            if (q.indices.any { k ->
                val v = q.cycle(k+1)-q[k]
                val t = (sides[k].mid-q[k]).dot(v)
                v.length() < d*0.2 || t < 0 || t > v.dot(v)
            }) continue
            val signedArea = q.indices.sumOf { k ->
                val b = q.cycle(k+1)
                q[k].x*b.y-q[k].y*b.x
            }/(2.0*w*h)
            val area = abs(signedArea)
            val winding = if (signedArea > 0) 1 else -1
            if (area !in 0.15..0.96) continue
            val votes = q.indices.map { support(q[it],q.cycle(it+1),winding) }
            if (votes.any { it > 0 } && votes.any { it < 0 }) continue
            val weights = votes.map { abs(it) }
            if (weights.min() < 0.375 || weights.average() < 0.66) continue
            ranked.add((weights.average()+0.25*area) to order(q))
        }
    }
    val best = ranked.maxByOrNull { it.first } ?: return emptyList()
    if (ranked.any { (score,q) -> score > best.first-0.045 &&
            q.indices.any { (q[it]-best.second[it]).length() > d*0.10 } }) return emptyList()
    best.second.map { Point((it.x+0.5)*gray.cols()/w-0.5,(it.y+0.5)*gray.rows()/h-0.5) }
}
