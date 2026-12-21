package com.fixthephoto.mobile.data.scan

import kotlin.coroutines.CoroutineContext
import kotlin.math.*
import kotlinx.coroutines.ensureActive
import org.opencv.core.*
import org.opencv.imgproc.Imgproc

private data class Rim(val dark: Boolean,val out: Point,val reach: Double)

internal fun screenWindow(gray: Mat, edges: Mat, job: CoroutineContext): List<Point> = Mats().use { m ->
    val w=gray.cols()
    val h=gray.rows()
    val d=min(w,h)
    val k=max(9,(.02*max(w,h)).toInt() or 1)
    val bg=m.mat()
    Imgproc.morphologyEx(gray,bg,Imgproc.MORPH_CLOSE,m.kernel(k,k))
    val pixels=bg.bytes()
    val edge=edges.bytes()
    val hist=IntArray(256)
    for (v in pixels) hist[v.unsigned()]++
    fun quantile(f:Double):Int {
        var n=0
        return hist.indices.first { n+=hist[it]; n>=f*pixels.size }
    }
    fun inside(p:Point)=p.x.roundToInt() in 0 until w && p.y.roundToInt() in 0 until h
    fun index(p:Point)=p.y.roundToInt().coerceIn(0,h-1)*w+p.x.roundToInt().coerceIn(0,w-1)
    fun rim(a:Point,b:Point,toward:Point):Rim? {
        val v=b-a
        var n=Point(-v.y,v.x)*(1/max(v.length(),1e-6))
        if (n.dot(toward-a)<0) n=n*(-1.0)
        val offset=n*max(4.0,.015*d)
        val line=List(80) { a+v*(.08+.84*it/79) }
        val valid=line.filter { inside(it-offset) }
        if (valid.size<48) return null
        val light=median(valid.map { pixels[index(it+offset)].unsigned().toDouble() })
        val dark=median(valid.map { pixels[index(it-offset)].unsigned().toDouble() })
        val far=line.flatMap { p -> listOf(.02,.03,.04).map { p-n*(d*it) } }.filter(::inside)
        val out=n*(-1.0)
        fun limit(p:Double,v:Double,dim:Int)=when {
            v>0 -> (dim-1-p)/v
            v<0 -> -p/v
            else -> Double.POSITIVE_INFINITY
        }
        val reach=line.maxOf { min(limit(it.x,out.x,w),limit(it.y,out.y,h)) } / (if(abs(out.x)>abs(out.y)) w else h)
        return Rim(dark<=.55*light && light-dark>=60 && far.count { edge[index(it)].unsigned()>0 }<=.04*far.size,out,reach)
    }
    val lo=quantile(.1)
    val hi=quantile(.9)
    val candidates=mutableListOf<Pair<Double,List<Point>>>()
    for (level in 1..5) for (size in listOf(7,max(9,(.03*d).toInt() or 1),max(9,(.07*d).toInt() or 1))) {
        job.ensureActive()
        Mats().use { scope ->
            val mask=scope.mat()
            Imgproc.threshold(bg,mask,lo+(hi-lo)*level/6.0,255.0,Imgproc.THRESH_BINARY)
            Imgproc.morphologyEx(mask,mask,Imgproc.MORPH_OPEN,scope.kernel(size,size))
            for (c in scope.contours(mask,Imgproc.RETR_EXTERNAL)) {
                val area=Imgproc.contourArea(c)
                if (area/(w*h) !in .02.. .90) continue
                val hull=scope.floatPoints(scope.hull(c))
                val approx=scope.floatPoints(emptyList())
                val proposals=mutableListOf<Pair<List<Point>,Boolean>>()
                for (factor in listOf(.01,.02,.035,.05)) {
                    Imgproc.approxPolyDP(hull,approx,factor*Imgproc.arcLength(hull,true),true)
                    if (approx.total()==4L) { proposals.add(order(approx.toList()) to false); break }
                }
                if (area>=.15*w*h) {
                    Imgproc.approxPolyDP(scope.floatPoints(c.toList()),approx,max(3.0,.008*d),true)
                    val poly=approx.toList()
                    val sides=poly.indices.map { poly[it] to poly.cycle(it+1) }.filter { (a,b) ->
                        val v=b-a
                        if (v.length()<.25*d) false else {
                            val mid=(a+b)*.5
                            val shift=Point(-v.y,v.x)*(2/v.length())
                            rim(a,b,if(Imgproc.pointPolygonTest(approx,mid+shift,false)<0) mid-shift else mid+shift)?.dark==true
                        }
                    }
                    for (i in sides.indices) for (j in i+1 until sides.size) {
                        val (a,b)=sides[i]
                        val (u,v)=sides[j]
                        val l=(b-a).length()
                        val r=(v-u).length()
                        if ((b-a).dot(v-u)<=-.95*l*r && min(l,r)>=.5*max(l,r))
                            proposals.add(order(listOf(a,b,u,v)) to true)
                    }
                }
                for ((start,paired) in proposals) {
                    var q=scope.fitScreen(start,c.toList(),d)
                    if (!convex(q)) continue
                    fun rims()=q.indices.map { rim(q[it],q.cycle(it+1),center(q)) }
                    var sides=rims()
                    val caps=sides.indices.filter { sides[it]?.dark==false }
                    if (caps.isNotEmpty()) {
                        if (!paired || caps.size>2 || (caps.size==2 && (caps.last()-caps.first())%2!=0) ||
                            caps.any { sides[it]!!.reach>.25 }) continue
                        val lines=q.indices.map {
                            if (it !in caps) q[it] to q.cycle(it+1) else {
                                val o=sides[it]!!.out
                                if (abs(o.y)>=abs(o.x)) {
                                    val y=if(o.y<0) 0.0 else h-1.0
                                    Point(0.0,y) to Point(1.0,y)
                                } else {
                                    val x=if(o.x<0) 0.0 else w-1.0
                                    Point(x,0.0) to Point(x,1.0)
                                }
                            }
                        }
                        q=intersectSides(lines) ?: continue
                        if (q.any { it.x !in -2.0..w+1.0 || it.y !in -2.0..h+1.0 }) continue
                        q=q.map { Point(it.x.coerceIn(0.0,w-1.0),it.y.coerceIn(0.0,h-1.0)) }
                        if (!convex(q) || q.indices.any {
                            val a=q.cycle(it-1)-q[it]; val b=q.cycle(it+1)-q[it]
                            abs(a.dot(b))>cos(Math.toRadians(70.0))*a.length()*b.length()
                        }) continue
                        sides=rims()
                    }
                    val real=sides.filterNotNull()
                    val qa=Imgproc.contourArea(scope.floatPoints(q))
                    if (real.size<2 || real.any { !it.dark } || qa>.9*w*h || (real.size<4 && qa<.15*w*h)) continue
                    val fill=if(!paired) area/max(1.0,qa) else Mats().use { tmp ->
                        val region=tmp.own(Mat.zeros(mask.size(),CvType.CV_8U))
                        Imgproc.fillConvexPoly(region,tmp.points(q),Scalar.all(255.0))
                        Core.mean(mask,region).`val`[0]/255
                    }
                    if (fill in .93..1.07) candidates.add(qa to q)
                }
            }
        }
    }
    val best=candidates.maxByOrNull { it.first } ?: return emptyList()
    val border=m.floatPoints(best.second)
    if (candidates.any { it.first>=.5*best.first && Imgproc.pointPolygonTest(border,center(it.second),false)<0 }) emptyList()
    else best.second
}

private fun Mats.fitScreen(q:List<Point>,outline:List<Point>,d:Int):List<Point> {
    val lines=q.indices.map { i ->
        val a=q[i]
        val v=q.cycle(i+1)-a
        var p=a
        var u=v
        for (band in listOf(.03,.01)) {
            val near=outline.filter {
                val t=(it-a).dot(v)/max(1e-6,v.dot(v))
                t in .1.. .9 && abs((it.x-p.x)*u.y-(it.y-p.y)*u.x)<band*d*u.length()
            }
            if (near.size<20) return q
            val line=mat()
            Imgproc.fitLine(floatPoints(near),line,Imgproc.DIST_HUBER,0.0,.01,.01)
            val f=line.floats()
            p=Point(f[2].toDouble(),f[3].toDouble())
            u=Point(f[0].toDouble(),f[1].toDouble())
        }
        p to p+u
    }
    val out=intersectSides(lines) ?: return q
    return if (convex(out) && out.indices.all { (out[it]-q[it]).length()<=.05*d }) out else q
}
