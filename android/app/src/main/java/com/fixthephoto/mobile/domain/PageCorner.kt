package com.fixthephoto.mobile.domain

data class PageCorner(val x: Double, val y: Double)

fun validPageCorners(corners: List<PageCorner>): Boolean {
    if (corners.size != 4 || corners.any { it.x !in 0.0..1.0 || it.y !in 0.0..1.0 }) return false
    var area = 0.0
    for (i in corners.indices) {
        val a = corners[i]
        val b = corners[(i + 1) % 4]
        val c = corners[(i + 2) % 4]
        val turn = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
        if (turn < 0.002) return false
        area += a.x * b.y - a.y * b.x
    }
    return area >= 0.06
}
