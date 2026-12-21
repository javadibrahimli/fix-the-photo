package com.fixthephoto.mobile.data.scan

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

internal data class Warp(val transform: Mat, val size: Size)

internal fun Mats.perspective(corners: List<Point>, maxSide: Int, a4: Boolean = false): Warp {
    val q = order(corners)
    val sides = q.indices.map { (q[it] - q.cycle(it + 1)).length() }
    var w = max(sides[0], sides[2])
    var h = max(sides[1], sides[3])
    if (a4 && max(w, h) / min(w, h) in 1.15..1.75) {
        if (w >= h) h = w / kotlin.math.sqrt(2.0) else w = h / kotlin.math.sqrt(2.0)
    }
    val scale = min(1.0, maxSide / max(w, h))
    val width = max(2, (w * scale).roundToInt()).toDouble()
    val height = max(2, (h * scale).roundToInt()).toDouble()
    val target = listOf(Point(0.0, 0.0), Point(width - 1, 0.0), Point(width - 1, height - 1), Point(0.0, height - 1))
    return Warp(own(Imgproc.getPerspectiveTransform(floatPoints(q), floatPoints(target))), Size(width, height))
}
