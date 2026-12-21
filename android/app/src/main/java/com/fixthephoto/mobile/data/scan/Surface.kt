package com.fixthephoto.mobile.data.scan

import kotlin.math.*
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.coroutines.CoroutineContext
import kotlinx.coroutines.ensureActive

internal fun Mats.laws(gray: Mat, otsu: Double, preview: (String, Mat)->Unit): Pair<List<Mat>, BooleanArray> {
    val window = max(5,(.02*gray.sizeShort()).roundToInt()) or 1
    val e = doubles(1,5,-1.0,-2.0,0.0,2.0,1.0)
    val s = doubles(1,5,-1.0,0.0,2.0,0.0,-1.0)
    val r = doubles(1,5,1.0,-4.0,6.0,-4.0,1.0)
    val energy = own(Mat.zeros(gray.size(),CvType.CV_32F))
    val response = mat()
    for ((column,row) in listOf(e to e,s to s,r to r,e to s,s to e)) {
        Imgproc.sepFilter2D(gray,response,CvType.CV_32F,row,column)
        Core.absdiff(response,Scalar.all(0.0),response)
        Core.add(energy,response,energy)
    }
    Imgproc.blur(energy,energy,Size(window.toDouble(),window.toDouble()))
    energy.convertTo(energy,-1,.2,1.0)
    Core.log(energy,energy)
    val range = Core.minMaxLoc(energy)
    val values = energy.floats()
    val delta = max(1e-6,range.maxVal-range.minVal)
    val scaled = own(Mat(gray.size(),CvType.CV_8U))
    scaled.put(0,0,ByteArray(values.size) { ((values[it]-range.minVal)*255/delta).toInt().coerceIn(0,255).toByte() })
    preview("laws",scaled)
    val level = range.minVal+Imgproc.threshold(scaled,mat(),0.0,255.0,Imgproc.THRESH_OTSU)*delta/255
    val grow = own(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE,Size(window+7.0,window+7.0)))
    val p = gray.bytes()
    val smooth = BooleanArray(p.size) { values[it]<level && p[it].unsigned()>max(65.0,.7*otsu) }
    return listOf(.7,.9).flatMap { factor ->
        listOf(-.6,-.3,0.0,.3).map { shift ->
            mask(gray.rows(),gray.cols()) { values[it]<level+shift && p[it].unsigned()>max(65.0,otsu*factor) }
                .also { Imgproc.dilate(it,it,grow) }
        }
    } to smooth
}

internal fun intersectSides(lines: List<Pair<Point,Point>>): List<Point>? = lines.indices.map { i ->
    val (a,b) = lines.cycle(i-1)
    val (c,d) = lines[i]
    val n = Point(c.y-d.y,d.x-c.x)
    val denom = (b-a).dot(n)
    if (abs(denom)<1e-9) return null
    a+(b-a)*((c-a).dot(n)/denom)
}

// Only remove a strip if its Lab colours agree with the exterior and it contains very little ink.
internal fun Mats.trimSpill(q: List<Point>, image: Mat, paper: BooleanArray, distance: FloatArray,
                            job: CoroutineContext): List<Point> {
    val w = image.cols()
    val h = image.rows()
    val d = min(w,h)
    val band = max(4.0,.015*d)
    val lab by lazy { mat().also { Imgproc.cvtColor(image,it,Imgproc.COLOR_BGR2Lab) }.bytes() }
    val ink by lazy { TextGeometry.run { this@trimSpill.textEvidence(image,1000).mask.bytes() } }
    val lines = q.indices.map { q[it] to q.cycle(it+1) }.toMutableList()
    var moved = false
    for (i in q.indices) {
        val (a,b) = lines[i]
        if (max(a.x,b.x)<4 || max(a.y,b.y)<4 || min(a.x,b.x)>w-5 || min(a.y,b.y)>h-5) continue
        val v = b-a
        val n = Point(-v.y,v.x)*(1/v.length())
        val sign = if (n.dot(center(q)-a)>0) 1 else -1
        val nx = sign*n.x
        val ny = sign*n.y
        fun index(t: Double, shift: Double): Int {
            val x = (a.x+t*v.x+nx*shift).roundToInt()
            val y = (a.y+t*v.y+ny*shift).roundToInt()
            return if (x in 0 until w && y in 0 until h) y*w+x else -1
        }
        fun crosses(t: Double, shift: Double): Boolean {
            val inside = index(t,shift+band)
            val outside = index(t,shift-band)
            return inside>=0 && outside>=0 && paper[inside] && !paper[outside]
        }
        val ts = DoubleArray(80) { .05+.9*it/79 }
        if (ts.count { crosses(it,0.0) } >= .5*max(1,ts.count { index(it,-band)>=0 })) continue
        var best = 0.0
        var rate = 0.0
        var shifts = DoubleArray(80)
        for (x in 0..74) {
            job.ensureActive()
            for (y in 0..74) {
                if (max(x,y)<5) continue
                var support = 0
                for (t in ts) {
                    val k = index(t,(x+(y-x)*t)*.006*d)
                    if (k>=0 && distance[k]<max(2.0,.005*d)) support++
                }
                if (support<56) continue
                val offsets = DoubleArray(80) { (x+(y-x)*ts[it])*.006*d }
                val ratio = ts.indices.count { crosses(ts[it],offsets[it]) }.toDouble() /
                    max(1,ts.indices.count { index(ts[it],offsets[it]-band)>=0 })
                if (support*ratio>best) { best=support*ratio; rate=ratio; shifts=offsets }
            }
        }
        val wide = ts.indices.filter { shifts[it]>2*band }
        if (rate<.6 || wide.size<20) continue
        val bg = mutableListOf<Int>()
        val doc = mutableListOf<Int>()
        for (j in ts.indices) for (k in 2..6) {
            val u = index(ts[j],-k*.5*band)
            val z = index(ts[j],shifts[j]+k*.5*band)
            if (u>=0) bg.add(u)
            if (z>=0 && crosses(ts[j],shifts[j])) doc.add(z)
        }
        if (bg.size<30 || doc.size<30) continue
        val colors = lab
        fun nearest(pos: Int, pool: List<Int>) = pool.minOf { p ->
            var sum=0
            for (c in 0..2) {
                val diff = colors[pos*3+c].unsigned()-colors[p*3+c].unsigned()
                sum+=diff*diff
            }
            sum
        }
        fun exterior(k: Int) = nearest(k,bg)<nearest(k,doc)
        val strip = wide.flatMap { j -> (0..9).map { index(ts[j],it*(shifts[j]-band)/9) } }.filter { it>=0 }
        if (strip.isEmpty() || strip.count(::exterior)<.8*strip.size) continue
        val columns = wide.count { j ->
            val edge = (1..5).map { index(ts[j],shifts[j]-it*.5*band) }.filter { it>=0 }
            edge.count(::exterior)<.5*edge.size
        }
        if (columns>.1*wide.size || strip.count { ink[it].unsigned()>0 }>.08*strip.size) continue
        fun end(j:Int) = a+v*ts[j]+Point(nx,ny)*shifts[j]
        lines[i]=end(0) to end(79)
        moved=true
    }
    if (!moved) return q
    val out = intersectSides(lines) ?: return q
    return if (out.all { it.x in -2.0..w+1.0 && it.y in -2.0..h+1.0 } &&
        Imgproc.isContourConvex(points(out)) && Imgproc.contourArea(floatPoints(out))>=.15*w*h) out else q
}
