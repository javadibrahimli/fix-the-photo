package com.fixthephoto.mobile.data.scan
import com.fixthephoto.mobile.domain.*
import kotlinx.coroutines.runBlocking
import org.opencv.core.*
import org.opencv.imgcodecs.Imgcodecs
import java.io.File
import kotlin.coroutines.CoroutineContext

// JVM harness only. Fail if any test accidentally calls the neural detector.
internal class NeuralPage {
    fun detect(input: Mat, context: CoroutineContext): List<Point>? = error("AI disabled")
}

fun main(args: Array<String>) = runBlocking {
    nu.pattern.OpenCV.loadLocally()
    Core.setNumThreads(2)
    val detector = PageDetector(null)
    val files = File(args[0]).readLines()
    println("id,ms,found,trace,corners")
    for ((i, path) in (files.take(4) + files).withIndex()) {
        val src = Imgcodecs.imread(path)
        require(!src.empty()) { path }
        try {
            val trace = mutableListOf<String>()
            val start = System.nanoTime()
            val page = detector.detect(src, coroutineContext, false, PageMode.valueOf(args[1]),
                { stage, act -> act().also { trace.add(stage.name + ":" + it.decision) } }, false) { _,_ -> }
            val elapsed = (System.nanoTime()-start)/1e6
            if(i>=4) println(listOf(File(path).nameWithoutExtension,elapsed,page.verified,
                trace.joinToString("|"),page.corners.joinToString(" "){"${it.x} ${it.y}"}).joinToString(","))
        } finally { src.release() }
    }
}
